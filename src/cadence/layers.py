"""Layers: a source frame split by track, only where tracks move differently. See DESIGN.md, section 4.2."""

from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import Tensor

from . import geometry, plates
from . import tracks as tracks_
from .io import to_float
from .model import Layer, Track

CELL = 40
ZONE = 12
SPECK = 60
HOLE = 40
PLATE = 2.0
NEAR = 6
OUTSIDE = 3
INSIDE = 2
PRIOR = 4.0
REACH = 3
WINDOW = 0.25
KEEP = 4
SWAP = 1.5
FRONT = 0.001


class Evidence(NamedTuple):
    """What a frame's neighbours prove about each pixel (bool, H x W).

    `front`: it held still on screen with a neighbour while the backdrop moved. `back`: it moved with the
    backdrop to every neighbour; `once`: to at least one (a redrawn part can travel like the backdrop for one
    pair). `either`: no neighbour can tell the two readings apart (flat paint). `lost`: a neighbour can tell them
    apart but neither explains the pixel, and no neighbour explains it (a redraw, or its place there is covered).
    """
    front: Tensor
    back: Tensor
    once: Tensor
    either: Tensor
    lost: Tensor


def dilate(mask: Tensor, r: int) -> Tensor:
    """The mask grown by `r` pixels (a square)."""
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def lighting(diff: Tensor, ok: Tensor) -> Tensor:
    """The low frequency part of `diff` (3, H, W), read only from the pixels `ok`, as a grid of `CELL` px cells
    (`field` gives it at full size).

    Medians over the cells, median filtered over 3 x 3 cells, so a figure that covers a cell cannot bend it.
    Cells with too few pixels take the frame's median.
    """
    h, w = diff.shape[-2:]
    hc, wc = h // CELL, w // CELL
    d = torch.where(ok[None], diff, torch.nan)[:, :hc * CELL, :wc * CELL]
    cells = d.reshape(3, hc, CELL, wc, CELL).permute(0, 1, 3, 2, 4).reshape(3, hc, wc, -1)
    med = cells.nanmedian(-1).values
    filled = (~cells[0].isnan()).float().mean(-1)
    med = torch.where((filled > 0.2)[None], med, torch.nan)
    whole = med.flatten(1).nanmedian(1).values.nan_to_num(0.0)
    med = torch.where(med.isnan(), whole[:, None, None], med)
    around = F.pad(med[None], (1, 1, 1, 1), mode='replicate').unfold(2, 3, 1).unfold(3, 3, 1)
    return around.reshape(3, hc, wc, 9).median(-1).values


def field(cells: Tensor, size: tuple[int, int]) -> Tensor:
    """A lighting grid (3, h, w) at full size (3, H, W)."""
    return F.interpolate(cells[None].float(), size, mode='bilinear', align_corners=False)[0]


def noise(frames: Tensor, track: Track, pairs: int = 8) -> float:
    """The shot's match threshold for the interval test, within 3 to 8 codes.

    3.6 times the 30th percentile of what pairs differ by under `track` (largest channel), which on film grain
    sits near the 99.5th percentile of the interval residual of pixels that do match. Up to two thirds of the
    frame may follow something else without moving it.
    """
    low = []
    for n in torch.linspace(0, len(frames) - 2, pairs).long().tolist():
        step = track.matrices[n + 1] @ torch.linalg.inv(track.matrices[n])
        moved, inside = geometry.warp(to_float(frames[n + 1]), step)
        d = (moved - to_float(frames[n])).abs().amax(0)[inside][::7]
        low.append(float(d.kthvalue(int(0.3 * len(d)) + 1).values))
    return float(np.clip(3.6 * float(np.median(low)), 3 / 255, 8 / 255))


def _step(track: Track, n: int, m: int) -> Tensor:
    """Where a pixel of frame `n` sits in frame `m` when it follows `track`."""
    return track.matrices[m] @ torch.linalg.inv(track.matrices[n])


def _range(c: Tensor, m: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor, Tensor]:
    """What `c` (bilinear) shows where `m` reads each pixel, and its low and high value over the positions within
    `WINDOW` px of there."""
    lo = hi = None
    for dy in (-WINDOW, 0.0, WINDOW):
        for dx in (-WINDOW, 0.0, WINDOW):
            s, _ = geometry.sample(c, geometry.translation(dx, dy, m.device) @ m, size)
            lo, hi = (s, s) if lo is None else (torch.minimum(lo, s), torch.maximum(hi, s))
            if dx == dy == 0.0:
                at = s
    return at, lo, hi


def _pair(a: Tensor, c: Tensor, back: Tensor, front: Tensor, thr: float) -> tuple[Tensor, ...]:
    """Frame `a` read in its neighbour `c` under the backdrop's step `back` and the front's step `front`: how far `a`
    (the lighting change removed) falls outside each reading's range, how far apart the two readings are, where both
    lie inside `c`, and where `c` shows `a` unchanged in the front's coordinates (3 x 3 interval test)."""
    size = tuple(a.shape[-2:])
    behind, inside_b = geometry.warp(c, back)
    ahead, inside_f = geometry.warp(c, front)
    rough_b, _ = geometry.interval_residual(a, c, back)
    rough_f, _ = geometry.interval_residual(a, c, front)
    nearer = torch.where((rough_f < rough_b)[None], ahead, behind)
    inside = inside_b & inside_f
    lit = a + field(lighting(nearer - a, (torch.minimum(rough_b, rough_f) < 4 * thr) & inside), size)
    at_b, lo_b, hi_b = _range(c, back, size)
    at_f, lo_f, hi_f = _range(c, front, size)
    rb = (F.relu(lo_b - lit) + F.relu(lit - hi_b)).amax(0)
    rf = (F.relu(lo_f - lit) + F.relu(lit - hi_f)).amax(0)
    apart = (at_f - at_b).abs().amax(0)
    return rb, rf, apart, inside, (rough_f < thr) & inside_f


def evidence(frames: Tensor, back: Track, n: int, thr: float, front: Track | None = None) -> Evidence:
    """What frames `n - 1` and `n + 1` prove about frame `n`'s pixels, the lighting change between them removed.

    `front` is the track of what stands in front (the identity when None). A neighbour only counts where following
    the front and following the backdrop predict values over two thresholds apart; elsewhere grain alone would pick
    a side. A reading passes where the pixel lies within the threshold of what the neighbour shows within `WINDOW`
    px of the read position, so on texture the wrong reading rarely passes by chance.
    """
    return _evidence(frames, back, n, thr, front)[0]


def _evidence(frames: Tensor, back: Track, n: int, thr: float,
              front: Track | None) -> tuple[Evidence, dict[int, Tensor]]:
    """`evidence`, and for each neighbour `m` the pixels it shows unchanged in the front's coordinates."""
    a = to_float(frames[n])
    h, w = a.shape[-2:]
    eye = torch.eye(3, dtype=torch.float64, device=a.device)
    ahead = torch.zeros(h, w, dtype=torch.bool, device=a.device)
    once = torch.zeros_like(ahead)
    every = torch.ones_like(ahead)
    told = torch.zeros_like(ahead)
    passed = torch.zeros_like(ahead)
    kept = {}
    for m in (n - 1, n + 1):
        if 0 <= m < len(frames):
            still = eye if front is None else _step(front, n, m)
            rb, rf, apart, inside, kept[m] = _pair(a, to_float(frames[m]), _step(back, n, m), still, thr)
            tells = (apart > 2 * thr) & inside
            follows = tells & (rb < thr) & (rf >= thr)
            ahead |= tells & (rf < thr) & (rb >= thr)
            once |= follows
            every &= follows | ~inside
            told |= tells
            passed |= tells & ((rb < thr) | (rf < thr))
    clash = ahead & once
    return Evidence(ahead & ~clash, every & once & ~clash, once & ~clash, ~told, told & ~passed), kept


def _components(mask: np.ndarray, keep: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if not count:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return np.isin(labels, 1 + np.flatnonzero(keep(sizes)))


def _regions(a: Tensor, front: Tensor, back: Tensor, thr: float) -> Tensor:
    """Front labels from the decided pixels: every connected region of undecided pixels takes the label most of the
    decided pixels within `REACH` px of it carry (each votes for the region nearest to it), which keeps the edge it
    induces as short as it can be. Regions are flat first (no step over `thr` to a neighbour), so one never spreads
    across an edge of the picture; the undecided edges are labelled after them. Then specks of front are dropped
    and holes under `HOLE` pixels closed."""
    step = torch.zeros_like(front)
    dy = (a[:, 1:] - a[:, :-1]).abs().amax(0) >= thr
    dx = (a[:, :, 1:] - a[:, :, :-1]).abs().amax(0) >= thr
    step[1:] |= dy
    step[:-1] |= dy
    step[:, 1:] |= dx
    step[:, :-1] |= dx
    f, k, edge = front.cpu().numpy(), (back & ~front).cpu().numpy(), step.cpu().numpy()
    for part in (~edge, np.ones_like(edge)):
        labels, count = ndimage.label(~(f | k) & part)
        if not count:
            continue
        gap, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        near = labels[iy, ix]
        beside = (gap <= REACH) & (f | k)
        total = np.bincount(near[beside], minlength=count + 1)
        fronts = np.bincount(near[beside], weights=f[beside], minlength=count + 1)
        joins = 2 * fronts > total
        joins[0] = False
        told = total > 0
        told[0] = False
        f = f | joins[labels]
        k = k | (told & ~joins)[labels]
    f = _components(f, lambda sizes: sizes >= SPECK)
    holes = ndimage.binary_fill_holes(f) & ~f
    f = f | (holes & ~_components(holes, lambda sizes: sizes >= HOLE))
    return torch.from_numpy(f).to(front.device)


def _zone(front: Tensor) -> Tensor:
    closed = ~dilate(~dilate(front, ZONE), ZONE)
    filled = torch.from_numpy(ndimage.binary_fill_holes(closed.cpu().numpy())).to(front.device)
    return dilate(filled, 3)


def _label(a: Tensor, ev: Evidence, b: Tensor, known: Tensor, ok: Tensor, thr: float) -> tuple[Tensor, Tensor]:
    """A frame's front mask and lighting field. Decided front: it held while the backdrop moved, or it is `lost`
    and unlike the plate. Decided back: it moved with the backdrop, or it is `lost` and like the plate. The rest
    is left to `_regions`. The lighting field is read from the pixels `ok`, which must be backdrop."""
    light = lighting(a - b, ok & known)
    lit = b + field(light, tuple(a.shape[-2:]))
    hi = F.max_pool2d(lit[None], 3, 1, 1)[0]
    lo = -F.max_pool2d(-lit[None], 3, 1, 1)[0]
    off = (F.relu(lo - a) + F.relu(a - hi)).amax(0)
    like = (off < PLATE * thr) & known
    unlike = (off >= PLATE * thr) & known
    front = ev.front | (ev.lost & unlike)
    back = ev.once | (ev.lost & like)
    return _regions(a, front, back, thr), light


def _steady(fronts: list[Tensor], front: Track, kept: list[dict[int, Tensor]]) -> list[Tensor]:
    """The front masks made steadier over a hold: a pixel that did not change in the front's coordinates keeps
    a front label.

    Carried forward and then backward through every pair, but only within `NEAR` pixels of the frame's own
    front, so a drawing's edge does not flicker between two frames that show the same thing while a label never
    outlives the drawing that earned it.
    """
    count = len(fronts)
    near = [dilate(f, NEAR) for f in fronts]
    out = list(fronts)

    def carried(n: int, m: int) -> Tensor:
        there, _ = geometry.sample(out[m][None].float(), _step(front, n, m), tuple(out[n].shape), 'nearest')
        return (there[0] > 0.5) & kept[n][m] & near[n]

    for n in range(1, count):
        out[n] = out[n] | carried(n, n - 1)
    for n in range(count - 2, -1, -1):
        out[n] = out[n] | carried(n, n + 1)
    return out


def _over_holds(count: int, value: Callable[[int], Tensor], front: Track,
                kept: list[dict[int, Tensor]]) -> list[Tensor]:
    """Every frame's `value(n)` (C, H, W, in [0, 1]) averaged over the run of frames through which the pixel did not
    change in the front's coordinates, so what holds on screen has one transmission for as long as it holds.
    Returned in half precision."""
    stored = [value(n).half() for n in range(count)]
    size = tuple(stored[0].shape[-2:])

    def carried(x: Tensor, n: int, m: int) -> Tensor:
        return x if len(tracks_.runs(front)) == 1 else geometry.sample(x.float(), _step(front, n, m), size)[0].half()

    def same(n: int, m: int) -> Tensor:
        return kept[n][m].half()

    sums, counts = [stored[0].half()], [torch.ones(size, dtype=torch.half, device=stored[0].device)]
    for n in range(1, count):
        keep = same(n, n - 1)
        sums.append(stored[n].half() + keep * carried(sums[n - 1], n, n - 1))
        counts.append(1 + keep * carried(counts[n - 1][None], n, n - 1)[0])
    back_sum, back_count = stored[-1].half(), counts[0] * 0 + 1
    stored[-1] = (sums[-1].float() / counts[-1].float()).half()
    for n in range(count - 2, -1, -1):
        keep = same(n, n + 1)
        back_sum = stored[n].half() + keep * carried(back_sum, n, n + 1)
        back_count = 1 + keep * carried(back_count[None], n, n + 1)[0]
        total = sums[n].float() + back_sum.float() - stored[n].float()
        stored[n] = (total / (counts[n].float() + back_count.float() - 1)).half()
        sums[n] = counts[n] = None
    return stored


def _ahead(proof: list[Evidence], back: Track, front: Track) -> bool:
    """Whether `back` is the one in front after all: the pixels proven to follow `front` keep their place under
    `back`'s motion much better than under `front`'s own. A front stays in front on anything less."""
    with_front = with_back = 0.0
    for n in range(0, len(proof) - 1, max(1, (len(proof) - 1) // 12)):
        target = dilate(proof[n + 1].front, 1)
        for track in (front, back):
            moved, _ = geometry.sample(proof[n].front[None].float(), _step(track, n + 1, n), tuple(target.shape), 'nearest')
            hit = float(((moved[0] > 0.5) & target).sum())
            with_front, with_back = (with_front + hit, with_back) if track is front else (with_front, with_back + hit)
    return with_back > SWAP * with_front


def _transmission(a: Tensor, lit: Tensor, known: Tensor, front: Tensor, others: list[tuple[Tensor, Tensor, Tensor]],
                  thr: float) -> Tensor:
    """Frame `a`'s transmission (H, W): 0 in `front`, 1 behind, and in the band around the front's edge the least
    squares slope of the frame on the backdrop `lit`, from the frame itself (against the nearest front colour) and
    from the neighbours `others` that fit (the backdrop sliding under a held edge), pulled to the label by
    `PRIOR`."""
    base = (~front).float()
    away = torch.where(front & known, (a - lit).abs().amax(0), torch.full_like(base, -1.0))
    far, index = F.max_pool2d(away[None, None], 2 * OUTSIDE + 1, 1, OUTSIDE, return_indices=True)
    ink = a.flatten(1)[:, index.flatten()].view_as(a)
    pairs = [(a - ink, lit - ink, known & (far[0, 0] >= 0))] + [(c - a, lit_m - lit, ok) for c, lit_m, ok in others]
    num = torch.zeros_like(base)
    den = torch.zeros_like(base)
    for di, db, ok in pairs:
        power = (db * db).sum(0)
        dot = (di * db).sum(0)
        fits = ((di - (dot / (power + 1e-9)).clamp(0, 1)[None] * db).abs().amax(0) < 1.5 * thr) & ok
        num += torch.where(fits, dot, torch.zeros_like(dot))
        den += torch.where(fits, power, torch.zeros_like(power))
    prior = PRIOR * thr * thr
    mixed = ((num + prior * base) / (den + prior)).clamp(0, 1)
    mixed = torch.where(mixed < 0.1, torch.zeros_like(mixed), torch.where(mixed > 0.9, torch.ones_like(mixed), mixed))
    return torch.where(dilate(front, OUTSIDE) & dilate(~front, INSIDE), mixed, base)


def split(frames: Tensor, tracks: list[Track]) -> Callable[..., list[Layer]] | None:
    """A function from a frame index to that frame's layers, for a shot of two tracks: a backdrop and what
    stands in front of it (drawings that hold still on screen, or a cel sliding on a track of its own).

    Which of the two is in front is read from the frames. Where the front covers the back layer, it is
    completed from the nearest frames that show that point of the backdrop, and from the backdrop's plate where
    none does. A low frequency lighting field stays on the front layer, so a flash or a glow's halo does not
    slide with the backdrop. Returns None when the shot is not of that kind, or when under `FRONT` of the
    frame is proven to stand in front (the shot is then one moving image).
    """
    moving = [i for i, t in enumerate(tracks) if len(tracks_.runs(t)) > 1]
    still = [i for i, t in enumerate(tracks) if len(tracks_.runs(t)) == 1]
    if len(moving) == 1 and still:
        bi, fi = moving[0], still[0]
    elif len(moving) == 2:
        bi, fi = moving
    else:
        return None
    count = len(frames)
    size = tuple(frames.shape[-2:])
    thr = noise(frames, max((tracks[bi], tracks[fi]), key=lambda t: t.support))
    frame = lambda n: to_float(frames[n])
    proof, kept = zip(*[_evidence(frames, tracks[bi], n, thr, tracks[fi]) for n in range(count)])
    if sum(float(ev.front.float().mean()) for ev in proof) < FRONT * count:
        return None
    if _ahead(proof, tracks[bi], tracks[fi]):
        bi, fi = fi, bi
        proof, kept = zip(*[_evidence(frames, tracks[bi], n, thr, tracks[fi]) for n in range(count)])
    back, front = tracks[bi], tracks[fi]

    zones = [_zone(ev.front) for ev in proof]
    shine = lambda n: field(lights[n], size)
    plate = plates.build(back, lambda n: (frame(n), (proof[n].once | proof[n].either) & ~zones[n]))
    fronts = None
    for again in (True, False):
        ok = [proof[n].once | (proof[n].either & ~zones[n]) if fronts is None else ~dilate(fronts[n], 4)
              for n in range(count)]
        fronts, lights = [], []
        for n in range(count):
            b, known = plates.view(plate, back.matrices[n], size)
            f, light = _label(frame(n), proof[n], b, known, ok[n], thr)
            fronts.append(f)
            lights.append(light)
        if again:
            seen = plates.build(back, lambda n: (frame(n) - shine(n), ~dilate(fronts[n], 4)))
            plate = plates.Plate(torch.where(seen.known[None], seen.colour, plate.colour), seen.known | plate.known, plate.origin)
    fronts = _steady(fronts, front, kept)

    def lit(n: int) -> tuple[Tensor, Tensor]:
        b, known = plates.view(plate, back.matrices[n], size)
        return b + shine(n), known

    def edge(n: int) -> Tensor:
        a = frame(n)
        b, known = lit(n)
        others = []
        for m in (n - 1, n + 1):
            if 0 <= m < count:
                step = _step(front, n, m)
                bm, km = lit(m)
                there, inside = geometry.warp(torch.cat([frame(m), bm]), step)
                seen_m, _ = geometry.sample(km[None].float(), step, size, 'nearest')
                others.append((there[:3], there[3:], known & inside & (seen_m[0] > 0.5)))
        return _transmission(a, b, known, fronts[n], others, thr)

    def soft(n: int) -> Tensor:
        t = edge(n)[None]
        return torch.cat([t, ((t > 0.03) & (t < 0.97)).float()])

    through = _over_holds(count, soft, front, kept)
    cache: dict[tuple[int, frozenset], list[Layer]] = {}

    def layers(n: int, without: frozenset = frozenset()) -> list[Layer]:
        """Frame `n`'s layers, back to front. Frames in `without` are not read to complete the back layer."""
        if (n, without) in cache:
            return cache[n, without]
        a = frame(n)
        b, _ = lit(n)
        mean, partly = through[n][0].float(), through[n][1].float()
        trans = torch.where(partly >= 0.5, mean, mean.round())
        trans = torch.where(trans < 0.03, 0.0, torch.where(trans > 0.97, 1.0, trans))[None].expand_as(a)
        pure = (trans[0] > 0.999) & ~dilate(fronts[n], 2)
        behind = b - shine(n)
        need = ~pure
        for m in (n + 1, n - 1, n + 2, n - 2):
            if 0 <= m < count and m not in without and need.any():
                step = _step(back, n, m)
                other, inside = geometry.warp(frame(m) - shine(m), step)
                clear, _ = geometry.sample((~dilate(fronts[m], 3))[None].float(), step, size, 'nearest')
                take = need & inside & (clear[0] > 0.5)
                behind = torch.where(take[None], other, behind)
                need = need & ~take
        behind = torch.where(pure[None], a - shine(n), behind)
        out = [Layer(bi, behind, torch.zeros_like(a)), Layer(fi, a - trans * behind, trans)]
        while len(cache) >= KEEP:
            cache.pop(next(iter(cache)))
        cache[n, without] = out
        return out

    return layers
