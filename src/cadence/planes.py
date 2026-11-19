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
LOGIT = 7.0         # logits start within this, so a saturated value can still move
LABEL = 2           # init: shrink at which motions are judged; finer sees fainter texture, costs time
ROUNDS = 2          # init: label rounds, each taking the modes from the frames the last one left clear
POOL = 5            # init: motion errors are pooled (median) over this square: faint texture outweighs grain
TIE = 0.25 / 255    # init: within this of the best fit the backmost track wins; small, as the fit clears but hardly fills
LOST = 24 / 255     # init: a pixel no track fits within this (snow) counts for none
CANDIDATES = 16     # init: frames tried as a plate point's mode; more finds rarer content, costs time
AGREE = 4 / 255     # init: samples within this agree on a plate point's content
COLUMNS = 256       # init: plate columns per mode pass, bounding its memory
KEPT = 0.25         # order votes: a plate point counts where this share of the frames showing it follow it; a back
                    # plane is covered most of the time, so a half leaves it without a single vote against a speck
GRAIN = 0.5         # layers: a residual whose 3 x 3 mean is under this share of the noise threshold is grain
BLUR = 15           # layers: the light of a held piece is its residual's mean over this square
LIT = 0.5           # layers: a held piece whose light carries this share of its residual's energy is light, not a particle


class Planes(NamedTuple):
    """The plates of a multiplane shot.

    `order` lists the moving tracks' indices back to front; a track that never moves is left out and keeps a blank
    1 x 1 plate. `colour[g]` (3, Hp, Wp) is track g's premultiplied colour and
    `transmission[g]` (1, Hp, Wp) its transmission, the same for every channel, both on a grid in track
    coordinates: plate pixel `(i, j)` sits at track coordinates `(j + origin[g][0], i + origin[g][1])`, as in
    `cadence.plates.Plate`. The back plate is opaque (transmission 0) and 0 <= colour <= 1 - transmission.
    `spans[g]` are the frames that show track g's painting (`_spans`; None: every frame).
    """
    order: list[int]
    colour: list[Tensor]
    transmission: list[Tensor]
    origin: list[tuple[float, float]]
    spans: list[range] | None = None


def _scaled(track: Track, f: int) -> Track:
    s = 1 / f
    d = torch.tensor([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]], dtype=torch.float64)
    h, w = track.size
    return Track(d @ track.matrices.cpu() @ torch.linalg.inv(d), track.model, (h // f, w // f), track.support)


def _span(track: Track) -> range:
    """The frames the track moves through: all but those past the first frame of a rest (a hold over `tracks.REST`
    frames) at either end of the shot."""
    held, rest = tracks_.runs(track), lambda r: r[1] - r[0] >= tracks_.REST
    first = held[0][1] if len(held) > 1 and rest(held[0]) else 0
    return range(first, (held[-1][0] if len(held) > 1 and rest(held[-1]) else len(track.matrices) - 1) + 1)


def _spans(labels: Tensor, tracks: list[Track], use: list[int]) -> list[range]:
    """Per track, the frames that show its painting: all, but past a rest at either end of the shot (`_span`) the
    painting has left when the nearest frame of the rest shows under half as many of its pixels (`labels`, from
    `_labels` on frames `use`) as the nearest frame it moves through. Such a rest is how the tracker ends a track whose
    region leaves the frame (long-pan's trunk: at rest its plate kept 20 px on screen for 141 frames, which outvoted
    the 22 that show its soft rim); a painting that stops in view keeps it."""
    out = []
    for g, track in enumerate(tracks):
        span, seen = _span(track), {n: int((labels[i] == g).sum()) for i, n in enumerate(use)}
        moving, ends = [n for n in use if n in span], [0, len(track.matrices)]
        for end, rest, inner in ((0, [n for n in use if n < span[0]][-1:], moving[:1]),
                                 (1, [n for n in use if n > span[-1]][:1], moving[-1:])):
            if rest and inner and 2 * seen[rest[0]] < seen[inner[0]]:
                ends[end] = span[0] if end == 0 else span[-1] + 1
        out.append(range(*ends))
    return out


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
    return (w / w.sum(1, keepdim=True)).float()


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


def _render(zs: dict[int, Tensor], order: list[int], origins: dict, tracks: list[Track], ns: list[int],
            corners: list[tuple[int, int]], size: tuple[int, int], spans: list[range]) -> tuple[Tensor, Tensor]:
    """The composite (B, 3, H, W) of the plates in `order`, each in the frames of its span, and the pull toward
    transparent (B, 1, H, W): over the plates in front, depth times log(1 + opacity / FAINT)."""
    image, pull = None, 0
    for depth, g in enumerate(order):
        moved = _moved(zs[g], _values(depth == 0), origins[g], [tracks[g].matrices[n] for n in ns], corners, size)
        on = torch.tensor([float(depth == 0 or n in spans[g]) for n in ns], device=moved.device)[:, None, None, None]
        p, t = moved[:, :3] * on, 1 - (1 - moved[:, 3:]) * on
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
    """The robust median (`_mode`) over the frames the track moves through (`_span`) of what they show at each plate
    pixel where `masks` allow. A pixel no frame allows repeats the nearest one some frame does. The result is
    (4, Hp, Wp): the colour, then 1 where known and 0 elsewhere."""
    hp, wp = shape
    out, span = torch.full((3, hp, wp), torch.nan, device=images.device), _span(track)
    for c0 in range(0, wp, COLUMNS):
        cols = min(COLUMNS, wp - c0)
        window = (origin[0] + c0, origin[1])
        stack = []
        corners = torch.tensor([[0, 0], [cols - 1, 0], [0, hp - 1], [cols - 1, hp - 1]], dtype=torch.float64)
        for i, n in enumerate(ns):
            m = plates.onto(window, track.matrices[n].cpu())
            x, y = geometry.apply(m, corners).unbind(1)
            if n not in span or x.max() < -1 or y.max() < -1 or x.min() > images.shape[-1] or \
                    y.min() > images.shape[-2]:
                continue
            moved, inside = geometry.warp(images[i].float(), m, (hp, cols))
            if masks is not None:
                use, _ = geometry.sample(masks[i][None].float(), m, (hp, cols), 'nearest')
                inside = inside & (use[0] > 0.5)
            if inside.any():
                stack.append(torch.where(inside[None], moved, torch.nan))
        if stack:
            out[:, :, c0:c0 + cols] = _mode(torch.stack(stack))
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


def _labels(images: Tensor, tracks: list[Track], order: list[int], ns: list[int]) -> Tensor:
    """Per used frame and pixel, the track (int8) the pixel follows, the backmost in `order` within TIE of the best,
    -1 where none does within LOST (snow, a redraw).

    How badly a pixel follows a track is its distance to the mode (`_mode`) over time of the frames in the track's
    coordinates, the median over POOL x POOL. The modes are taken ROUNDS times, each after the first from the frames
    whose pixel the previous labels put on the track or behind it.
    """
    size = tuple(images.shape[-2:])
    grids = [plates.extent(t) for t in tracks]
    labels = None
    for _ in range(ROUNDS):
        stats = {g: _median(images, None if labels is None else (labels >= 0) & (labels <= r), tracks[g], ns, *grids[g])
                 for r, g in enumerate(order)}
        out = torch.empty((len(ns), *size), dtype=torch.int8, device=images.device)
        for i, n in enumerate(ns):
            errors = []
            for g in order:
                moved = _moved(stats[g], lambda z: z, grids[g][0], [tracks[g].matrices[n]], [(0, 0)], size)[0]
                errors.append(_pooled(torch.where(moved[3] > 0.5, (moved[:3] - images[i].float()).abs().amax(0), 1.0)))
            errors = torch.stack(errors)
            best = errors.amin(0)
            label = torch.full(size, -1, dtype=torch.int8, device=images.device)
            for r in reversed(range(len(order))):
                label = torch.where(errors[r] <= best + TIE, r, label)
            out[i] = torch.where(best <= LOST, label, -1)
        labels = out
    return torch.tensor(order + [-1], dtype=torch.int8, device=labels.device)[labels.long()]


@torch.no_grad()
def _votes(labels: Tensor, tracks: list[Track], ns: list[int]) -> Tensor:
    """votes[g, h]: pixels that follow g where more than KEPT of the frames showing that point of h's plate follow h.
    A plate point the frames do not keep showing is no evidence: it shows what lies behind it, or nothing. `labels`
    come from `_labels` on the grid of `tracks`. Labels hardly depend on the order they were taken in, so neither do
    the votes, unlike plates fitted in a wrong order."""
    count = len(tracks)
    votes = torch.zeros(count, count, device=labels.device)
    size = tuple(labels.shape[-2:])
    grids = [plates.extent(t) for t in tracks]
    every = torch.ones_like(labels, dtype=torch.bool)
    followed = [_splat(labels == g, tracks[g], ns, *grids[g]) / _splat(every, tracks[g], ns, *grids[g]).clamp(min=1)
                for g in range(count)]
    for i, n in enumerate(ns):
        seen = [_moved(followed[g][None], lambda z: z, grids[g][0], [tracks[g].matrices[n]], [(0, 0)], size)[0]
                for g in range(count)]
        for g in range(count):
            for h in range(count):
                if g != h:
                    votes[g, h] += float(((labels[i] == g) & (seen[h][0] > KEPT)).sum())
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
         spans: list[range], steps: int, batch: int, tile: int, rate: float, seed: int = 0) -> dict:
    size = tracks[0].size
    zs = {g: z.clone().requires_grad_(True) for g, z in zs.items()}
    optimiser = torch.optim.Adam(list(zs.values()), lr=rate, eps=1e-15)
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
        image, pull = _render(zs, order, origins, tracks, ns, corners, (th, tw), spans)
        loss = _loss(image, truth) + PULL * pull.mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    return {g: z.detach() for g, z in zs.items()}


@torch.no_grad()
def _score(frames: Tensor, tracks: list[Track], order: list[int], use: list[int], zs: dict, origins: dict,
           f: int, spans: list[range]) -> float:
    total = 0.0
    for i in range(0, len(use), 8):
        ns = use[i:i + 8]
        image, _ = _render(zs, order, origins, tracks, ns, [(0, 0)] * len(ns), tracks[0].size, spans)
        total += float(_loss(image, _images(frames, ns, f))) * len(ns)
    return total / len(use)


def _ordered(votes: Tensor, guess: list[int]) -> list[int]:
    """A depth order that keeps each verdict of the votes, the clearest first, unless it contradicts clearer ones; the
    guess's order where they say nothing."""
    above = {g: set() for g in guess}
    for _, g, h in sorted(((float(votes[g, h] - votes[h, g]), g, h) for g in guess for h in guess
                           if votes[g, h] > votes[h, g]), reverse=True):
        ahead, stack = set(), [g]
        while stack:
            for k in above[stack.pop()] - ahead:
                ahead.add(k)
                stack.append(k)
        if h not in ahead:
            above[h].add(g)
    out, left = [], list(guess)
    while left:
        out.append(next(g for g in left if not any(g in above[h] for h in left)))
        left.remove(out[-1])
    return out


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
        blank = (torch.zeros(3, 1, 1, device=frames.device), torch.ones(1, 1, 1, device=frames.device), (0.0, 0.0),
                 range(len(frames)))
        parts = [tuple(x[moving.index(g)] for x in p[1:]) if g in moving else blank for g in range(len(tracks))]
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
    labels = _labels(fine, scaled, guess, use)
    del fine
    spans = _spans(labels, scaled, use)
    if order is None:
        order = _ordered(_votes(labels, scaled, use), guess)

    def coarse(o: list[int]) -> tuple[dict, float]:
        zs = _init(images, labels, levels[first], o, use, origins[first], shapes[first])
        zs = _fit(frames, levels[first], o, use, zs, origins[first], first, spans, steps, batch, tile, rate)
        return zs, _score(frames, levels[first], o, use, zs, origins[first], first, spans)

    zs, score = coarse(order)
    if order != guess:
        other, other_score = coarse(guess)
        if other_score < score:
            zs, order = other, guess
    del images, labels
    previous = first
    for f, steps, batch, tile, rate in schedule[1:]:
        zs = _upsampled(zs, origins[previous], origins[f], shapes[f], previous // f)
        zs = _fit(frames, levels[f], order, use, zs, origins[f], f, spans, steps, batch, tile, rate)
        previous = f
    colour, transmission = [], []
    for g in range(len(tracks)):
        a = torch.ones_like(zs[g][3:]) if g == order[0] else torch.sigmoid(zs[g][3:])
        a = torch.where(a > 1 - SNAP, 1.0, torch.where(a < SNAP, 0.0, a))
        colour.append(a * torch.sigmoid(zs[g][:3]))
        transmission.append(1 - a)
    return Planes(order, colour, transmission, [origins[previous][g] for g in range(len(tracks))], spans)


def _shown(planes: Planes, tracks: list[Track], matrices: list[Tensor], size: tuple[int, int]) -> list[tuple]:
    out = []
    for g in planes.order:
        v = _moved(torch.cat([planes.colour[g], planes.transmission[g]]), lambda z: z, planes.origin[g],
                   [matrices[g]], [(0, 0)], size)[0]
        t = v[3:].clamp(0, 1)
        out.append((g, torch.minimum(v[:3].clamp(min=0), 1 - t), t))
    return out


def _over(parts: list[tuple]) -> Tensor:
    image = None
    for _, p, t in parts:
        image = p if image is None else p + t * image
    return image


@torch.no_grad()
def view(planes: Planes, tracks: list[Track], matrices: list[Tensor], size: tuple[int, int]) -> Tensor:
    """The composite (3, H, W) of a screen of `size` when each track `g` is at `matrices[g]`."""
    return _over(_shown(planes, tracks, matrices, size))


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


def _stays(frames: Tensor, image: Tensor, n: int, residual: Tensor, lefts: list[Tensor], shares: list[Tensor],
           tau: float) -> Tensor:
    """(1, H, W) in [0, 1]: how much of frame `n` keeps source timing, from `_left` and the residual's share of each
    plate. Evidence that a pixel is on no plate is a share of the plates it does not follow, that it moves one of
    those it follows and does not hold still on; both only where its whole 3 x 3 is past grain, so the paint around a
    speck does not outvote it."""
    pool = lambda x: F.max_pool2d(x[None], 3, 1, 1)[0]
    structure = _ramp(F.avg_pool2d(residual[None], 3, 1, 1, count_include_pad=False)[0].abs().amax(0), GRAIN * tau, tau)
    core, moved, off, on = -pool(-structure), _left(frames, image, n, None, tau), 0.0, 0.0
    for left, share in zip(lefts, shares):
        off, on = off + share * left * core, on + share * (1 - left) * moved * core
    pieces, count = ndimage.label((structure > 0.5).cpu().numpy(), np.ones((3, 3)))
    pieces = torch.from_numpy(pieces).to(image.device).long()
    total = lambda x: torch.zeros(count + 1, device=x.device).index_add_(0, pieces.flatten(), x.flatten())
    kept = ((total(off) > total(on)) & (torch.arange(count + 1, device=image.device) > 0))[pieces]
    whole = torch.from_numpy(ndimage.binary_fill_holes(kept.cpu().numpy())).to(image.device).float()
    return torch.where(kept, -pool(-pool(_ramp(residual.abs().amax(0), GRAIN * tau, tau))), whole)[None]


def _light(residual: Tensor, stays: Tensor) -> tuple[Tensor, Tensor]:
    """The held pieces of `stays` that are light, a soft field rather than a particle (their residual's mean over
    BLUR x BLUR carries LIT of its energy), as a mask (1, H, W), and that soft field over them (3, H, W)."""
    held = stays > 0
    pieces, count = ndimage.label(held[0].cpu().numpy(), np.ones((3, 3)))
    pieces = torch.from_numpy(pieces).to(residual.device).long().flatten()
    soft = lambda x: F.avg_pool2d(x[None], BLUR, 1, BLUR // 2, count_include_pad=False)[0]
    total = lambda x: torch.zeros(count + 1, device=x.device).index_add_(0, pieces, x.flatten())
    lit = total((soft(residual * held) ** 2).sum(0)) > LIT * total((residual ** 2).sum(0))
    mask = (lit & (torch.arange(count + 1, device=lit.device) > 0))[pieces].view_as(stays).float()
    return mask, soft(residual * mask)


def _hold(tracks: list[Track], n: int) -> tuple[int, int]:
    same = lambda m: all(torch.equal(t.matrices[m], t.matrices[n]) for t in tracks)
    lo, hi = n, n
    while lo > 0 and same(lo - 1):
        lo -= 1
    while hi < len(tracks[0].matrices) - 1 and same(hi + 1):
        hi += 1
    return lo, hi


def layers(frames: Tensor, tracks: list[Track], planes: Planes) -> Callable[[int], list[Layer]]:
    """Frame n's layers, one per track, on the frame's pixel grid: the plates back to front in `planes.order`, then
    the first track that never moves, if `tracks` has one.

    Each plate's layer is the plate moved to the frame plus its share of the frame's residual (the frame minus the
    plates' composite: snow, grain, anything the plates do not hold), so the layers recompose the frame exactly.
    The share follows how much of each plate the pixel shows: a pixel that shows one plate alone carries the source
    pixel itself and moves with that plate. Where frame n does not show a plate (behind plates in front, or under
    the still layer), its layer takes, in place of the plate, the frame just before or just after frame n's hold
    where that frame surely shows the plate alone (opaque, nothing in front, the frame following the plate to a
    neighbour, so never a particle), the earlier first, moved along its track. With a still track, what
    no plate explains keeps source timing, a particle kept whole: a connected piece of residual past grain (the
    shot's noise threshold, `evaluate.noise`) that rather does not follow, to a neighbouring frame, the plates that
    would carry it than does, is shown by the still layer, holes too, through its own soft shape (the residual per
    pixel, closed over 3 x 3), and its plates carry none of it; every other piece moves with its plates, grain too.
    """
    size, count = tuple(frames.shape[-2:]), len(frames)
    cache: dict[int, list[Layer]] = {}
    given: dict[int, tuple] = {}
    still = [g for g, t in enumerate(tracks) if len(tracks_.runs(t)) <= 1][:1]
    tau = evaluate.noise(frames, [tracks[g] for g in planes.order])
    frame = lambda n: frames[n] if frames.is_floating_point() else to_float(frames[n])
    spans = planes.spans or [range(count)] * len(tracks)

    def split(n: int) -> tuple:
        image = frame(n)
        parts = [(g, p, t) if n in spans[g] or g == planes.order[0] else (g, 0 * p, torch.ones_like(t))
                 for g, p, t in _shown(planes, tracks, [t.matrices[n] for t in tracks], size)]
        front, weights = torch.ones_like(image[:1]), []
        for _, p, t in reversed(parts):
            weights.append(((1 - t) * front, front))
            front = front * t
        weights = [(weights[-1][1],) * 2] + weights[-2::-1]
        return image, parts, weights, sum(v * f * f for v, f in weights)

    def gives(n: int) -> tuple:
        if n not in given:
            image, parts, weights, norm = split(n)
            residual = image - _over(parts)
            lefts = [_left(frames, image, n, tracks[g], tau) for g, _, _ in parts]
            stays = _stays(frames, image, n, residual, lefts, [v * f * f / norm for v, f in weights], tau) if still else 0.0
            for moving in evaluate.follows(frames, tracks, n, tau).values() if still else ():
                stays = stays * ~moving
            while len(given) >= 16:
                given.pop(next(iter(given)))
            given[n] = stays, [(v * (1 - left) > 1 - SNAP) & (stays == 0) for (v, _), left in zip(weights, lefts)]
        return given[n]

    @torch.no_grad()
    def at(n: int) -> list[Layer]:
        if n in cache:
            cache[n] = cache.pop(n)
            return cache[n]
        image, parts, weights, norm = split(n)
        stays, (lo, hi) = gives(n)[0], _hold(tracks, n)
        bases = []
        for k, ((g, p, t), (_, f)) in enumerate(zip(parts, weights)):
            need = f * (1 - stays) < 1 - SNAP
            for m in (lo - 1, hi + 1):
                if 0 <= m < count and need.any():
                    a = tracks[g].matrices[m] @ torch.linalg.inv(tracks[g].matrices[n])
                    shown, inside = geometry.sample(gives(m)[1][k].float(), a, mode='nearest')
                    take = need & inside & (shown > 0.5)
                    if take.any():
                        p, need = torch.where(take, geometry.warp(frame(m), a)[0], p), need & ~take
            bases.append((g, p, t))
        composite = _over(bases)
        residual = image - composite
        if still:
            lit, light = _light(residual, stays)
            stays, residual = stays * (1 - lit), residual - light
        out = [Layer(g, p + v * f * (1 - stays) * residual / norm, (torch.zeros_like(t) if k == 0 else t).expand(3, -1, -1))
               for k, ((g, p, t), (v, f)) in enumerate(zip(bases, weights))]
        out += [Layer(g, image - (1 - stays) * (composite + (1 - stays) * residual), (1 - stays).expand(3, -1, -1))
                for g in still]
        while len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[n] = out
        return out

    return at
