"""Planes: a shot of rigid paintings sliding at different speeds (a multiplane move). See DESIGN.md, section 4.3.

Every track is a painting whose content holds for the whole shot in its own coordinates: one premultiplied colour
and one transmission image each, its plate. A frame is the over composite of the plates moved by the tracks'
matrices. The plates are fitted to the frames by Adam on a robust loss (analysis by synthesis), coarse to fine,
starting from robust medians over time in each track's coordinates.
"""

import math
import random
from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import Tensor

from . import evaluate, geometry, plates
from . import tracks as tracks_
from .io import to_float
from .model import Layer, Track

# Per level: shrink factor, Adam steps, frames per step, tile side (0: whole frames), Adam rate on the logits.
SCHEDULE = ((4, 300, 16, 0, 0.05), (2, 150, 8, 0, 0.02), (1, 150, 12, 384, 0.01))
MIN_ROWS = 64       # a level with fewer rows is skipped: too coarse to hold the planes
SOFT = 1 / 255      # Charbonnier corner: quadratic below (fits grain), like L1 above (snow does not bend the plates)
PULL = 0.1 / 255    # pull to transparent per depth step, per pixel: more thins faint edges, less leaves flat paint in front
FAINT = 0.05        # the pull grows (log) as opacity falls below this, so a haze that only absorbs grain clears
SNAP = 1 / 64       # a transmission this close to 0 or 1 becomes exactly that: fewer faint values, cleaner layers
LOGIT = 7.0         # logits stay within this, so a saturated value can still move
LABEL = 2           # init: shrink at which motions are judged; finer sees fainter texture, costs time
ROUNDS = 2          # init: label rounds, each taking the modes from the frames the last one left clear
POOL = 5            # init: motion errors are pooled (median) over this square: faint texture outweighs grain
TIE = 0.25 / 255    # init: within this of the best fit the backmost track wins; small, as the fit clears but hardly fills
LOST = 24 / 255     # init: a pixel no track fits within this (snow) counts for none
KNOWN = 0.25        # init: a plate pixel's mode counts when this share of the frames showing it is clear in front
CANDIDATES = 16     # init: frames tried as a plate point's mode; more finds rarer content, costs time
AGREE = 4 / 255     # init: samples within this agree on a plate point's content
COLUMNS = 256       # init: plate columns per mode pass, bounding its memory
CONTRAST = 12 / 255  # order votes: two overlapping plates count only where their colours differ by more than this
KEPT = 0.5          # order votes: a plate point counts where this share of the frames showing it follow it
DECIDED = 3.0       # order votes: a plate is in front when its votes outnumber the other's this many times
GRAIN = 0.5         # layers: a residual whose 3 x 3 mean is under this share of the noise threshold is grain
REGION = 9          # layers: an undecided pixel takes the vote of this square around it on keeping source timing
EMPTY = 0.02        # layers: where this vote has no evidence either way, the pixel moves with its plates


class Planes(NamedTuple):
    """The plates of a multiplane shot.

    `order` lists the moving tracks' indices back to front; a track that never moves is left out and keeps a blank
    1 x 1 plate. `colour[g]` (3, Hp, Wp) is track g's premultiplied colour and
    `transmission[g]` (1, Hp, Wp) its transmission, the same for every channel, both on a grid in track
    coordinates: plate pixel `(i, j)` sits at track coordinates `(j + origin[g][0], i + origin[g][1])`, as in
    `cadence.plates.Plate`. The back plate is opaque (transmission 0) and 0 <= colour <= 1 - transmission.
    """
    order: list[int]
    colour: list[Tensor]
    transmission: list[Tensor]
    origin: list[tuple[float, float]]


def _scaled(track: Track, f: int) -> Track:
    s = 1 / f
    d = torch.tensor([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]], dtype=torch.float64)
    h, w = track.size
    return Track(d @ track.matrices.cpu() @ torch.linalg.inv(d), track.model, (h // f, w // f), track.support)


def _images(frames: Tensor, ns: list[int], f: int, corner: tuple[int, int] = (0, 0), size=None) -> Tensor:
    h, w = size or (frames.shape[-2] // f, frames.shape[-1] // f)
    y, x = corner[0] * f, corner[1] * f
    x_ = torch.stack([frames[n, :, y:y + h * f, x:x + w * f] for n in ns])
    x_ = x_ if x_.is_floating_point() else to_float(x_)
    return F.avg_pool2d(x_, f) if f > 1 else x_


def _taps(frac: Tensor) -> Tensor:
    offsets = torch.arange(1 - geometry.LOBES, geometry.LOBES + 1, device=frac.device, dtype=frac.dtype)
    x = frac[:, None] - offsets
    w = torch.sinc(x) * torch.sinc(x / geometry.LOBES)
    w = w / w.sum(1, keepdim=True)
    exact = (offsets == 0).to(w.dtype).expand_as(w)
    return torch.where((frac < 1e-7)[:, None], exact, w).float()


def _crop(x: Tensor, x0: int, y0: int, w: int, h: int) -> Tensor:
    hp, wp = x.shape[-2:]
    a0, a1 = min(max(x0, 0), wp - 1), max(min(x0 + w, wp), 1)
    b0, b1 = min(max(y0, 0), hp - 1), max(min(y0 + h, hp), 1)
    a1, b1 = max(a1, a0 + 1), max(b1, b0 + 1)
    out = x[..., b0:b1, a0:a1]
    pad = (a0 - x0, x0 + w - a1, b0 - y0, y0 + h - b1)
    return F.pad(out[None], pad, mode='replicate')[0] if any(pad) else out


def _reads(origin: tuple[float, float], matrix: Tensor, corner: tuple[int, int]) -> Tensor:
    return plates.off(origin, matrix) @ geometry.translation(corner[1], corner[0], device=matrix.device)


def _moved(x: Tensor, fn: Callable[[Tensor], Tensor], origin: tuple[float, float], matrices: list[Tensor],
           corners: list[tuple[int, int]], size: tuple[int, int]) -> Tensor:
    """Plate `x` (C, Hp, Wp) through `fn` (on crops of shape (B, C, h, w)), as screens of `size` show it: (B, C', H, W).

    Screen `b` is the tile at `corners[b]` (row, column) of a frame where the track is at `matrices[b]`. The
    kernel is `geometry.warp`'s 4 lobe Lanczos; only the plate pixels a screen reads are taken through `fn`.
    """
    h, w = size
    k = 2 * geometry.LOBES
    reads = [_reads(origin, m.cpu(), c) for m, c in zip(matrices, corners)]
    if all(geometry.is_translation(r) for r in reads):
        at = torch.stack([(r / r[2, 2])[:2, 2] for r in reads])
        base = torch.floor(at + 1e-7)
        frac = (at - base).clamp(min=0)
        crops = [_crop(x, int(bx) + 1 - geometry.LOBES, int(by) + 1 - geometry.LOBES, w + k - 1, h + k - 1)
                 for bx, by in base.tolist()]
        s = fn(torch.stack(crops))
        b, c = s.shape[:2]
        s = s.reshape(1, b * c, h + k - 1, w + k - 1)
        taps = _taps(frac.reshape(-1)).to(x.device).view(b, 2, 1, k).repeat_interleave(c, 0)
        s = F.conv2d(s, taps[:, 0].view(b * c, 1, 1, k), groups=b * c)
        s = F.conv2d(s, taps[:, 1].view(b * c, 1, k, 1), groups=b * c)
        return s.view(b, c, h, w)
    out = []
    corners_xy = torch.tensor([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=torch.float64)
    for r in reads:
        p = geometry.apply(r, corners_xy)
        x0, y0 = math.floor(float(p[:, 0].min())) - k, math.floor(float(p[:, 1].min())) - k
        x1, y1 = math.ceil(float(p[:, 0].max())) + k, math.ceil(float(p[:, 1].max())) + k
        crop = fn(_crop(x, x0, y0, x1 - x0, y1 - y0)[None])[0]
        out.append(geometry.warp(crop, geometry.translation(-x0, -y0) @ r, size)[0])
    return torch.stack(out)


def _values(back: bool) -> Callable[[Tensor], Tensor]:
    def fn(z: Tensor) -> Tensor:
        a = torch.ones_like(z[:, 3:]) if back else torch.sigmoid(z[:, 3:])
        return torch.cat([a * torch.sigmoid(z[:, :3]), 1 - a], 1)
    return fn


def _unchanged(z: Tensor) -> Tensor:
    return z


def _render(zs: dict[int, Tensor], order: list[int], origins: dict, tracks: list[Track], ns: list[int],
            corners: list[tuple[int, int]], size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """The composite (B, 3, H, W) of the plates in `order`, and the pull toward transparent (B, 1, H, W): over the
    plates in front, depth times log(1 + opacity / FAINT)."""
    image, pull = None, 0
    for depth, g in enumerate(order):
        moved = _moved(zs[g], _values(depth == 0), origins[g], [tracks[g].matrices[n] for n in ns], corners, size)
        p, t = moved[:, :3], moved[:, 3:]
        t = t + (t.clamp(0, 1) - t).detach()
        image = p if image is None else p + t * image
        pull = pull + depth * torch.log1p((1 - t) / FAINT)
    return image, pull


def _loss(image: Tensor, truth: Tensor) -> Tensor:
    return (torch.sqrt((image - truth) ** 2 + SOFT * SOFT) - SOFT).mean()


def _guess(tracks: list[Track]) -> list[int]:
    """Tracks slowest first along the main motion."""
    h, w = tracks[0].size
    centre = torch.tensor([[(w - 1) / 2, (h - 1) / 2]], dtype=torch.float64, device=tracks[0].matrices.device)

    def velocity(t: Track) -> Tensor:
        steps = t.matrices[1:] @ torch.linalg.inv(t.matrices[:-1])
        return torch.stack([geometry.apply(m, centre)[0] - centre[0] for m in steps]).mean(0)

    v = [velocity(t) for t in tracks]
    main = v[max(range(len(tracks)), key=lambda g: tracks[g].support)]
    main = main / main.norm().clamp(min=1e-9)
    return sorted(range(len(tracks)), key=lambda g: float(v[g] @ main))


def _fill(colour: Tensor, known: Tensor) -> Tensor:
    if known.all() or not known.any():
        return colour.nan_to_num(0.0)
    index = ndimage.distance_transform_edt(~known.cpu().numpy(), return_distances=False, return_indices=True)
    iy, ix = (torch.from_numpy(np.ascontiguousarray(i)).to(colour.device) for i in index)
    return colour.nan_to_num(0.0)[:, iy, ix]


def _mode(stack: Tensor) -> Tensor:
    """Per pixel of a stack (N, 3, h, w), NaN where a frame has no sample, the median of the samples within AGREE of
    the sample most others agree with (the content a plate point keeps showing, even when something sliding over it
    covers it in most frames). Candidates are CANDIDATES frames spread over the stack."""
    count = torch.zeros(stack.shape[-2:], device=stack.device)
    best = torch.full(stack.shape[1:], torch.nan, device=stack.device)
    for c in torch.linspace(0, len(stack) - 1, min(len(stack), CANDIDATES)).round().long().unique().tolist():
        agree = ((stack - stack[c]).abs().amax(1) <= AGREE).sum(0)
        best = torch.where(agree > count, stack[c], best)
        count = torch.maximum(count, agree)
    close = ((stack - best).abs().amax(1) <= AGREE)[:, None]
    value = torch.where(close, stack, torch.nan).nanmedian(0).values
    return torch.where(value.isnan(), stack.nanmedian(0).values, value)


def _median(images: Tensor, masks: Tensor | None, track: Track, ns: list[int], origin, shape) -> Tensor:
    """The robust median (`_mode`) over the frames of what they show at each plate pixel where `masks` allow. A
    pixel is known where at least KNOWN of the frames that show it allow it; elsewhere it repeats the nearest known
    pixel. The result is (4, Hp, Wp): the colour, then 1 where known and 0 elsewhere."""
    hp, wp = shape
    out = torch.full((3, hp, wp), torch.nan, device=images.device)
    for c0 in range(0, wp, COLUMNS):
        cols = min(COLUMNS, wp - c0)
        window = (origin[0] + c0, origin[1])
        stack, shows = [], torch.zeros((hp, cols), device=images.device)
        corners = torch.tensor([[0, 0], [cols - 1, 0], [0, hp - 1], [cols - 1, hp - 1]], dtype=torch.float64)
        for i, n in enumerate(ns):
            m = plates.onto(window, track.matrices[n].cpu())
            x, y = geometry.apply(m, corners).unbind(1)
            if x.max() < -1 or y.max() < -1 or x.min() > images.shape[-1] or y.min() > images.shape[-2]:
                continue
            moved, inside = geometry.warp(images[i].float(), m, (hp, cols))
            shows += inside
            if masks is not None:
                use, _ = geometry.sample(masks[i][None].float(), m, (hp, cols), 'nearest')
                inside = inside & (use[0] > 0.5)
            if inside.any():
                stack.append(torch.where(inside[None], moved, torch.nan))
        if stack:
            stack = torch.stack(stack)
            known = (~stack[:, 0].isnan()).sum(0) >= (KNOWN * shows).clamp(min=1)
            out[:, :, c0:c0 + cols] = torch.where(known, _mode(stack), torch.nan)
    known = ~out[0].isnan()
    return torch.cat([_fill(out, known), known[None].float()])


def _splat(masks: Tensor, track: Track, ns: list[int], origin, shape) -> Tensor:
    total = torch.zeros(shape, device=masks.device)
    for i, n in enumerate(ns):
        m = plates.onto(origin, track.matrices[n])
        moved, inside = geometry.sample(masks[i][None].float(), m, shape)
        total += torch.where(inside, moved[0], 0.0)
    return total


def _logit(x: Tensor) -> Tensor:
    return torch.logit(x.clamp(0, 1), eps=1e-6).clamp(-LOGIT, LOGIT)


def _pooled(e: Tensor) -> Tensor:
    """The median of (H, W) over the POOL x POOL around each pixel, so a thin stroke does not spread into faint texture."""
    h, w = e.shape
    x = F.pad(e[None, None], (POOL // 2,) * 4, mode='replicate')
    return F.unfold(x, POOL).median(1).values.view(h, w)


def _labels(images: Tensor, tracks: list[Track], order: list[int], ns: list[int]) -> tuple[Tensor, dict]:
    """Per used frame and pixel, the track (int8) the pixel follows, the backmost in `order` within TIE of the best,
    -1 where none does within LOST (snow, a redraw); and per track the last modes (`_median`, 4 channels).

    How badly a pixel follows a track is its distance to the mode (`_mode`) over time of the frames in the track's
    coordinates, the median over POOL x POOL. The modes are taken ROUNDS times, each after the first from the frames
    whose pixel the previous labels put on the track or behind it.
    """
    size = tuple(images.shape[-2:])
    grids = [plates.extent(t) for t in tracks]
    labels = None
    for _ in range(ROUNDS):
        stats = {}
        for r, g in enumerate(order):
            masks = None if labels is None else (labels >= 0) & (labels <= r)
            stats[g] = _median(images, masks, tracks[g], ns, *grids[g])
        out = torch.empty((len(ns), *size), dtype=torch.int8, device=images.device)
        for i, n in enumerate(ns):
            errors = []
            for g in order:
                moved = _moved(stats[g], _unchanged, grids[g][0], [tracks[g].matrices[n]], [(0, 0)], size)[0]
                e = torch.where(moved[3] > 0.5, (moved[:3] - images[i].float()).abs().amax(0), 1.0)
                errors.append(_pooled(e))
            errors = torch.stack(errors)
            best = errors.amin(0)
            label = torch.full(size, -1, dtype=torch.int8, device=images.device)
            for r in reversed(range(len(order))):
                label = torch.where(errors[r] <= best + TIE, r, label)
            out[i] = torch.where(best <= LOST, label, -1)
        labels = out
    return torch.tensor(order + [-1], dtype=torch.int8, device=labels.device)[labels.long()], stats


@torch.no_grad()
def _votes(labels: Tensor, stats: dict, tracks: list[Track], ns: list[int]) -> Tensor:
    """votes[g, h]: pixels that follow g where h's mode differs by more than CONTRAST and more than KEPT of the
    frames showing that point of h's plate follow h. A plate point the frames do not keep showing is no evidence: it
    shows what lies behind it, or nothing. `labels` and `stats` come from `_labels` on the grid of `tracks`. Labels
    hardly depend on the order they were taken in, so neither do the votes, unlike plates fitted in a wrong order."""
    count = len(tracks)
    votes = torch.zeros(count, count, device=labels.device)
    size = tuple(labels.shape[-2:])
    grids = [plates.extent(t) for t in tracks]
    every = torch.ones_like(labels, dtype=torch.bool)
    followed = [_splat(labels == g, tracks[g], ns, *grids[g]) / _splat(every, tracks[g], ns, *grids[g]).clamp(min=1)
                for g in range(count)]
    for i, n in enumerate(ns):
        seen = [_moved(torch.cat([stats[g][:3], followed[g][None]]), _unchanged, grids[g][0], [tracks[g].matrices[n]],
                       [(0, 0)], size)[0] for g in range(count)]
        for g in range(count):
            for h in range(count):
                if g != h:
                    differ = (seen[g][:3] - seen[h][:3]).abs().amax(0) > CONTRAST
                    votes[g, h] += float(((labels[i] == g) & differ & (seen[h][3] > KEPT)).sum())
    return votes


def _init(images: Tensor, labels: Tensor, tracks: list[Track], order: list[int], ns: list[int], origins: dict,
          shapes: dict) -> dict:
    """Logits (4, Hp, Wp) per track from robust medians over time (`_mode`): colour from the frames whose pixel
    follows the track or one behind it, opacity from how often a pixel follows the track rather than one behind it.
    `labels` (tracks from `_labels`, at a shrink that divides that of `images`) give each pixel's track."""
    pool = labels.shape[-1] // images.shape[-1]
    share = lambda mask: F.avg_pool2d(mask[:, None].float(), pool)[:, 0]
    rank = torch.full((len(order) + 1,), -1, dtype=torch.int8, device=labels.device)
    rank[order] = torch.arange(len(order), dtype=torch.int8, device=labels.device)
    labels = rank[labels.long()]
    zs = {}
    for r, g in enumerate(order):
        behind = share((labels >= 0) & (labels <= r))
        colour = _median(images, behind > 0.5, tracks[g], ns, origins[g], shapes[g])[:3]
        if r == 0:
            a = torch.ones_like(colour[:1])
        else:
            shown = _splat(share(labels == r), tracks[g], ns, origins[g], shapes[g])
            a = (shown / (_splat(behind, tracks[g], ns, origins[g], shapes[g]) + 1))[None]
        zs[g] = torch.cat([_logit(colour), _logit(a)])
    return zs


def _upsampled(zs: dict, coarse: dict, fine: dict, shapes: dict, ratio: int) -> dict:
    out = {}
    for g, z in zs.items():
        e = torch.tensor([[1 / ratio, 0, (1 / ratio - 1) / 2], [0, 1 / ratio, (1 / ratio - 1) / 2], [0, 0, 1]],
                         dtype=torch.float64)
        m = geometry.translation(-coarse[g][0], -coarse[g][1]) @ e @ geometry.translation(*fine[g])
        v, _ = geometry.sample(torch.sigmoid(z), m, shapes[g])
        out[g] = _logit(v)
    return out


def _rate(rate: float, step: int, steps: int) -> float:
    return rate * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))


def _fit(frames: Tensor, tracks: list[Track], order: list[int], use: list[int], zs: dict, origins: dict, f: int,
         steps: int, batch: int, tile: int, rate: float, seed: int = 0) -> dict:
    size = tracks[0].size
    zs = {g: z.clone().requires_grad_(True) for g, z in zs.items()}
    optimiser = torch.optim.Adam(list(zs.values()), lr=rate)
    pick = random.Random(seed)
    queue: list[int] = []
    for step in range(steps):
        for group in optimiser.param_groups:
            group['lr'] = _rate(rate, step, steps)
        if len(queue) < batch:
            queue += pick.sample(use, len(use))
        ns, queue = queue[:batch], queue[batch:]
        if tile:
            th, tw = min(tile, size[0]), min(tile, size[1])
            corners = [(min(max(pick.randint(1 - th, size[0] - 1), 0), size[0] - th),
                        min(max(pick.randint(1 - tw, size[1] - 1), 0), size[1] - tw)) for _ in ns]
            truth = torch.cat([_images(frames, [n], f, c, (th, tw)) for n, c in zip(ns, corners)])
        else:
            th, tw = size
            corners = [(0, 0)] * len(ns)
            truth = _images(frames, ns, f)
        image, pull = _render(zs, order, origins, tracks, ns, corners, (th, tw))
        loss = _loss(image, truth) + PULL * pull.mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            for z in zs.values():
                z.clamp_(-LOGIT, LOGIT)
    return {g: z.detach() for g, z in zs.items()}


@torch.no_grad()
def _score(frames: Tensor, tracks: list[Track], order: list[int], use: list[int], zs: dict, origins: dict,
           f: int) -> float:
    total = 0.0
    for i in range(0, len(use), 8):
        ns = use[i:i + 8]
        image, _ = _render(zs, order, origins, tracks, ns, [(0, 0)] * len(ns), tracks[0].size)
        total += float(_loss(image, _images(frames, ns, f))) * len(ns)
    return total / len(use)


def _ordered(votes: Tensor, guess: list[int]) -> list[int]:
    """A depth order in which every plane the votes put in front of another is in front of it, else the guess's."""
    above = {g: {h for h in guess if votes[h, g] > DECIDED * votes[g, h] and votes[h, g] > 0} for g in guess}
    out, left = [], list(guess)
    while left:
        free = [g for g in left if not any(h in left for h in _behind(g, above))]
        if not free:
            return guess
        out.append(free[0])
        left.remove(free[0])
    return out


def _behind(g: int, above: dict) -> list[int]:
    return [h for h in above if g in above[h]]


def solve(frames: Tensor, tracks: list[Track], use: list[int] | None = None,
          order: list[int] | None = None) -> Planes:
    """Fit one plate per moving track to the frames, every track a rigid painting, all composited in one depth order.

    `frames` (N, 3, H, W), `uint16` or float, on the GPU. Only the frames in `use` (default all) are read; the
    others are held out. A track that never moves gets no painting and stays out of `order`: it carries what no
    plate explains (`layers`). The depth order, unless given as `order` (track indices back to front), starts from
    the tracks' speeds (faster along the main motion is nearer) and is then read from which of two overlapping
    plates the frames keep showing, kept only when it fits better than the guess. The fit minimises a robust
    (Charbonnier) difference between the frames and the composite plus a small pull of the front plates toward
    transparent that grows with depth, so content the frames cannot place settles on the backmost plate that
    explains it.
    """
    moving = [g for g, t in enumerate(tracks) if len(tracks_.runs(t)) > 1]
    if len(moving) < len(tracks):
        p = solve(frames, [tracks[g] for g in moving], use, order and [moving.index(g) for g in order if g in moving])
        k = {g: moving.index(g) for g in moving}
        blank = (torch.zeros(3, 1, 1, device=frames.device), torch.ones(1, 1, 1, device=frames.device), (0.0, 0.0))
        parts = [(p.colour[k[g]], p.transmission[k[g]], p.origin[k[g]]) if g in k else blank for g in range(len(tracks))]
        return Planes([moving[g] for g in p.order], *map(list, zip(*parts)))
    use = sorted(range(len(frames)) if use is None else use)
    kept = [s for s in SCHEDULE if frames.shape[-2] // s[0] >= MIN_ROWS] or [SCHEDULE[-1]]
    schedule = [(kept[0][0], *SCHEDULE[0][1:3], kept[0][3], SCHEDULE[0][4])] + kept[1:]
    (first, steps, batch, tile, rate), label = schedule[0], min(LABEL, schedule[0][0])
    levels = {f: [_scaled(t, f) for t in tracks] for f, *_ in schedule}
    grids = {f: [plates.extent(t) for t in levels[f]] for f in levels}
    origins = {f: {g: grids[f][g][0] for g in range(len(tracks))} for f in levels}
    shapes = {f: {g: grids[f][g][1] for g in range(len(tracks))} for f in levels}
    images = torch.cat([_images(frames, use[i:i + 16], first) for i in range(0, len(use), 16)])
    fine = torch.cat([_images(frames, use[i:i + 16], label).half() for i in range(0, len(use), 16)])
    scaled = [_scaled(t, label) for t in tracks]
    guess = order or _guess(tracks)
    labels, stats = _labels(fine, scaled, guess, use)
    del fine
    if order is None:
        order = _ordered(_votes(labels, stats, scaled, use), guess)
    del stats

    def coarse(o: list[int]) -> tuple[dict, float]:
        zs = _init(images, labels, levels[first], o, use, origins[first], shapes[first])
        zs = _fit(frames, levels[first], o, use, zs, origins[first], first, steps, batch, tile, rate)
        return zs, _score(frames, levels[first], o, use, zs, origins[first], first)

    zs, score = coarse(order)
    if order != guess:
        other, other_score = coarse(guess)
        if other_score < score:
            zs, order = other, guess
    del images, labels
    previous = first
    for f, steps, batch, tile, rate in schedule[1:]:
        zs = _upsampled(zs, origins[previous], origins[f], shapes[f], previous // f)
        zs = _fit(frames, levels[f], order, use, zs, origins[f], f, steps, batch, tile, rate)
        previous = f
    colour, transmission = [], []
    for g in range(len(tracks)):
        a = torch.ones_like(zs[g][3:]) if g == order[0] else torch.sigmoid(zs[g][3:])
        a = torch.where(a > 1 - SNAP, 1.0, torch.where(a < SNAP, 0.0, a))
        colour.append(a * torch.sigmoid(zs[g][:3]))
        transmission.append(1 - a)
    return Planes(order, colour, transmission, [origins[previous][g] for g in range(len(tracks))])


def _shown(planes: Planes, tracks: list[Track], matrices: list[Tensor], size: tuple[int, int]) -> list[tuple]:
    out = []
    for g in planes.order:
        v = _moved(torch.cat([planes.colour[g], planes.transmission[g]]), _unchanged, planes.origin[g],
                   [matrices[g]], [(0, 0)], size)[0]
        t = v[3:].clamp(0, 1)
        out.append((g, torch.minimum(v[:3].clamp(min=0), 1 - t), t))
    return out


@torch.no_grad()
def view(planes: Planes, tracks: list[Track], matrices: list[Tensor], size: tuple[int, int]) -> Tensor:
    """The composite (3, H, W) of a screen of `size` when each track `g` is at `matrices[g]`."""
    image = None
    for _, p, t in _shown(planes, tracks, matrices, size):
        image = p if image is None else p + t * image
    return image


def _ramp(x: Tensor, lo: float, hi: float) -> Tensor:
    x = ((x - lo) / (hi - lo)).clamp(0, 1)
    return x * x * (3 - 2 * x)


def _left(frames: Tensor, image: Tensor, n: int, track: Track | None, tau: float) -> Tensor:
    """(H, W) in [0, 1]: 0 where frame `n` (`image`) holds in a neighbouring frame read where `track` (None: the
    identity) carries it, the interval test within `tau`; 1 where it misses both by twice that."""
    e = torch.ones_like(image[0])
    for o in (n - 1, n + 1):
        if 0 <= o < len(frames):
            other = frames[o] if frames.is_floating_point() else to_float(frames[o])
            step = torch.eye(3, dtype=torch.float64) if track is None else track.matrices[o] @ torch.linalg.inv(track.matrices[n])
            r, valid = geometry.interval_residual(image, other, step)
            e = torch.minimum(e, torch.where(valid, r, 1.0))
    return _ramp(e, tau, 2 * tau)


def _stays(frames: Tensor, image: Tensor, n: int, residual: Tensor, parts: list, shares: list[Tensor],
           tracks: list[Track], tau: float) -> Tensor:
    """(1, H, W) in [0, 1]: how much of frame `n` keeps source timing. Evidence that a pixel's residual, past
    grain, belongs to no plate is a share (as the layers share the residual) of the plates the pixel does not follow;
    evidence that it moves is a share of those it follows where it does not hold still. Each pixel takes the vote of
    the REGION x REGION around it, so an undecided pixel takes its region's."""
    structure = _ramp(F.avg_pool2d(residual[None], 3, 1, 1, count_include_pad=False)[0].abs().amax(0), GRAIN * tau, tau)
    moved = _left(frames, image, n, None, tau)
    off, on = 0.0, 0.0
    for (g, _, _), share in zip(parts, shares):
        left = _left(frames, image, n, tracks[g], tau)
        off, on = off + share * left * structure, on + share * (1 - left) * moved
    box = lambda x: F.avg_pool2d(x[None], REGION, 1, REGION // 2, count_include_pad=False)[0]
    sure = (off + on).clamp(max=1)
    return sure * off / (off + on + EMPTY) + (1 - sure) * box(off) / (box(off) + box(on) + EMPTY)


def layers(frames: Tensor, tracks: list[Track], planes: Planes) -> Callable[[int], list[Layer]]:
    """Frame n's layers, one per track, on the frame's pixel grid: the plates back to front in `planes.order`, then
    the first track that never moves, if `tracks` has one.

    Each plate's layer is the plate moved to the frame plus its share of the frame's residual (the frame minus the
    plates' composite: snow, grain, anything the plates do not hold), so the layers recompose the frame exactly.
    The share follows how much of each plate the pixel shows: a pixel that shows one plate alone carries the source
    pixel itself and moves with that plate, and a plate hidden at a pixel takes none of it. With a still track,
    what no plate explains keeps source timing: where the residual is more than grain (over the shot's noise
    threshold, `evaluate.noise`) and the frame does not follow, to a neighbouring frame, the plates that would
    carry it, the still layer shows the source frame as it is (transmission 0) and the plates carry none of that
    residual, smoothly in between. Grain on content that follows its plate moves with it.
    """
    size = tuple(frames.shape[-2:])
    cache: dict[int, list[Layer]] = {}
    still = [g for g, t in enumerate(tracks) if len(tracks_.runs(t)) <= 1][:1]
    tau = evaluate.noise(frames, [tracks[g] for g in planes.order]) if still else 0.0

    @torch.no_grad()
    def at(n: int) -> list[Layer]:
        if n in cache:
            return cache[n]
        image = frames[n] if frames.is_floating_point() else to_float(frames[n])
        parts = _shown(planes, tracks, [t.matrices[n] for t in tracks], size)
        composite, front, weights = None, torch.ones_like(image[:1]), []
        for _, p, t in parts:
            composite = p if composite is None else p + t * composite
        for _, p, t in reversed(parts):
            weights.append(((1 - t) * front, front))
            front = front * t
        weights = weights[::-1]
        weights[0] = (weights[0][1], weights[0][1])
        norm = sum(v * f * f for v, f in weights)
        residual = image - composite
        stays = _stays(frames, image, n, residual, parts, [v * f * f / norm for v, f in weights], tracks, tau) if still else 0.0
        out = [Layer(g, p + v * f * (1 - stays) * residual / norm, (torch.zeros_like(t) if k == 0 else t).expand(3, -1, -1))
               for k, ((g, p, t), (v, f)) in enumerate(zip(parts, weights))]
        out += [Layer(g, image - (1 - stays) * (composite + (1 - stays) * residual), (1 - stays).expand(3, -1, -1))
                for g in still]
        while len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[n] = out
        return out

    return at
