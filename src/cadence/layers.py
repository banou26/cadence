"""Layers: a source frame split by track, only where tracks move differently. See DESIGN.md, section 4.3."""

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
GAP = 3
SEEN = 0.2
PLATE = 2.0
FAR = 5.0
NEAR = 6
OUTSIDE = 3
INSIDE = 2
GLOW = 200
KEEP = 4
SWAP = 1.5
FRONT = 0.001


class Evidence(NamedTuple):
    """What a frame's neighbours prove about each pixel (bool, H x W).

    `front`: it held still on screen with a neighbour while the backdrop moved. `back`: it moved with the
    backdrop to every neighbour; `once`: to at least one (a redrawn part can travel like the backdrop for one
    pair). `either`: no neighbour can tell the two readings apart (flat paint).
    """
    front: Tensor
    back: Tensor
    once: Tensor
    either: Tensor


def dilate(mask: Tensor, r: int) -> Tensor:
    """The mask grown by `r` pixels (a square)."""
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def blur(x: Tensor, sigma: float) -> Tensor:
    """Gaussian blur of (C, H, W)."""
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[0]
    x = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)[0]


def lighting(diff: Tensor, ok: Tensor) -> Tensor:
    """The low frequency part of `diff` (3, H, W), read only from the pixels `ok`.

    Medians over `CELL` px cells, median filtered over 3 x 3 cells and upsampled, so a figure that covers a
    cell cannot bend it. Cells with too few pixels take the frame's median.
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
    med = around.reshape(1, 3, hc, wc, 9).median(-1).values
    return F.interpolate(med, (h, w), mode='bilinear', align_corners=False)[0]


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


def _pair(a: Tensor, c: Tensor, back: Tensor, front: Tensor, thr: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    behind, inside_b = geometry.warp(c, back)
    ahead, inside_f = geometry.warp(c, front)
    rough_b, _ = geometry.interval_residual(a, c, back)
    rough_f, _ = geometry.interval_residual(a, c, front)
    nearer = torch.where((rough_f < rough_b)[None], ahead, behind)
    inside = inside_b & inside_f
    lit = a + lighting(nearer - a, (torch.minimum(rough_b, rough_f) < 4 * thr) & inside)
    rb, _ = geometry.interval_residual(lit, c, back)
    rf, _ = geometry.interval_residual(lit, c, front)
    apart, _ = geometry.interval_residual(ahead, c, back)
    return rb, rf, apart, inside


def evidence(frames: Tensor, back: Track, n: int, thr: float, front: Track | None = None) -> Evidence:
    """What frames `n - 1` and `n + 1` prove about frame `n`'s pixels, the lighting change between them removed.

    `front` is the track of what stands in front (the identity when None). A neighbour only counts where
    following the front and following the backdrop predict values over two thresholds apart. Elsewhere grain
    alone would pick a side, and on encoded footage it picks holding still.
    """
    a = to_float(frames[n])
    h, w = a.shape[-2:]
    eye = torch.eye(3, dtype=torch.float64, device=a.device)
    ahead = torch.zeros(h, w, dtype=torch.bool, device=a.device)
    once = torch.zeros_like(ahead)
    every = torch.ones_like(ahead)
    told = torch.zeros_like(ahead)
    for m in (n - 1, n + 1):
        if 0 <= m < len(frames):
            rb, rf, apart, inside = _pair(a, to_float(frames[m]), _step(back, n, m), eye if front is None else _step(front, n, m), thr)
            tells = (apart > 2 * thr) & inside
            follows = tells & (rb < thr) & (rf >= thr)
            ahead |= tells & (rf < thr) & (rb >= thr)
            once |= follows
            every &= follows | ~inside
            told |= tells
    clash = ahead & once
    return Evidence(ahead & ~clash, every & once & ~clash, once & ~clash, ~told)


def _components(mask: np.ndarray, keep: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if not count:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return np.isin(labels, 1 + np.flatnonzero(keep(sizes)))


def _clean(front: Tensor, behind: Tensor) -> Tensor:
    """Drop specks, and close every gap and hole in which the backdrop was not seen moving (`behind`)."""
    closed = ~dilate(~dilate(front, GAP), GAP) & ~behind
    f = _components((front | closed).cpu().numpy(), lambda sizes: sizes >= SPECK)
    holes = ndimage.binary_fill_holes(f) & ~f
    labels, count = ndimage.label(holes)
    if count:
        index = range(1, count + 1)
        sizes = ndimage.sum(holes, labels, index)
        proven = ndimage.sum(behind.cpu().numpy(), labels, index)
        f = f | np.isin(labels, 1 + np.flatnonzero((sizes < HOLE) | (proven < SEEN * sizes)))
    return torch.from_numpy(f).to(front.device)


def _zone(front: Tensor) -> Tensor:
    closed = ~dilate(~dilate(front, ZONE), ZONE)
    filled = torch.from_numpy(ndimage.binary_fill_holes(closed.cpu().numpy())).to(front.device)
    return dilate(filled, 3)


def _label(a: Tensor, ev: Evidence, zone: Tensor, b: Tensor, known: Tensor, thr: float) -> tuple[Tensor, Tensor]:
    light = lighting(a - b, (ev.once | (ev.either & ~ev.front)) & known)
    lit = b + light
    hi = F.max_pool2d(lit[None], 3, 1, 1)[0]
    lo = -F.max_pool2d(-lit[None], 3, 1, 1)[0]
    off = (F.relu(lo - a) + F.relu(a - hi)).amax(0)
    match = (off < PLATE * thr) & known
    unlike = ~(ev.back | match) & (zone | (off >= FAR * thr) | ~known)
    return _clean(ev.front | unlike, ev.once & match), light


def _steady(frames: Tensor, fronts: list[Tensor], front: Track, thr: float) -> list[Tensor]:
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
        step = _step(front, n, m)
        residual, inside = geometry.interval_residual(to_float(frames[n]), to_float(frames[m]), step)
        there, _ = geometry.sample(out[m][None].float(), step, tuple(out[n].shape), 'nearest')
        return (there[0] > 0.5) & (residual < thr) & inside & near[n]

    for n in range(1, count):
        out[n] = out[n] | carried(n, n - 1)
    for n in range(count - 2, -1, -1):
        out[n] = out[n] | carried(n, n + 1)
    return out


def _over_holds(frames: Tensor, values: list[Tensor], front: Track, thr: float) -> list[Tensor]:
    """Each frame's `values` (C, H, W) averaged over the run of frames through which the pixel did not change
    in the front's coordinates, so what holds on screen has one transmission for as long as it holds."""
    count = len(values)
    size = tuple(values[0].shape[-2:])

    def carried(x: Tensor, n: int, m: int) -> Tensor:
        return x if len(tracks_.runs(front)) == 1 else geometry.sample(x.float(), _step(front, n, m), size)[0].half()

    def same(n: int, m: int) -> Tensor:
        residual, inside = geometry.interval_residual(to_float(frames[n]), to_float(frames[m]), _step(front, n, m))
        return ((residual < thr) & inside).half()

    sums, counts = [values[0].half()], [torch.ones(size, dtype=torch.half, device=frames.device)]
    for n in range(1, count):
        keep = same(n, n - 1)
        sums.append(values[n].half() + keep * carried(sums[n - 1], n, n - 1))
        counts.append(1 + keep * carried(counts[n - 1][None], n, n - 1)[0])
    out = [None] * count
    back_sum, back_count = values[-1].half(), counts[0] * 0 + 1
    out[-1] = (sums[-1].float() / counts[-1].float()).half()
    for n in range(count - 2, -1, -1):
        keep = same(n, n + 1)
        back_sum = values[n].half() + keep * carried(back_sum, n, n + 1)
        back_count = 1 + keep * carried(back_count[None], n, n + 1)[0]
        total = sums[n].float() + back_sum.float() - values[n].float()
        out[n] = (total / (counts[n].float() + back_count.float() - 1)).half()
        sums[n] = counts[n] = None
    return out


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


def _transmission(a: Tensor, lit: Tensor, front: Tensor, ev: Evidence, others: list[tuple[Tensor, Tensor, Tensor]],
                  thr: float) -> Tensor:
    edge = torch.maximum(F.avg_pool2d(dilate(front, 1)[None, None].float(), 3, 1, 1)[0, 0], front.float())
    trans = torch.where(front[None], torch.zeros_like(a), (1 - edge)[None].expand_as(a))

    ha, hb = a - blur(a, 6.0), lit - blur(lit, 6.0)
    floor = (1.5 / 255) ** 2
    var = blur(hb * hb, 3.0)
    slope = blur((blur(ha * hb, 3.0) / (var + floor)).clamp(0, 1) * var / (var + 4 * floor), 2.0)
    glow = front & ~dilate(ev.front, 4) & ~ev.either & ((a - lit).amin(0) > 0) & (slope.amax(0) >= 0.2)
    glow = torch.from_numpy(_components(glow.cpu().numpy(), lambda sizes: sizes >= GLOW)).to(front.device)
    trans = torch.where(glow[None], slope, trans)

    num = torch.zeros_like(edge)
    den = torch.zeros_like(edge)
    for c, lit_m, ok in others:
        di, db = c - a, lit_m - lit
        power = (db * db).sum(0)
        dot = (di * db).sum(0)
        fits = ((di - (dot / (power + 1e-9)).clamp(0, 1)[None] * db).abs().amax(0) < 1.5 * thr) & ok
        num += torch.where(fits, dot, torch.zeros_like(dot))
        den += torch.where(fits, power, torch.zeros_like(power))
    sure = den / (den + 3 * (4 / 255) ** 2)
    mixed = sure * (num / (den + 1e-9)).clamp(0, 1) + (1 - sure) * trans.mean(0)
    mixed = torch.where(mixed < 0.1, torch.zeros_like(mixed), torch.where(mixed > 0.9, torch.ones_like(mixed), mixed))
    band = dilate(front, OUTSIDE) & dilate(~front, INSIDE) & ~glow
    return torch.where(band[None], mixed[None].expand_as(a), trans)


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
    proof = [evidence(frames, tracks[bi], n, thr, tracks[fi]) for n in range(count)]
    if sum(float(ev.front.float().mean()) for ev in proof) < FRONT * count:
        return None
    if _ahead(proof, tracks[bi], tracks[fi]):
        bi, fi = fi, bi
        proof = [evidence(frames, tracks[bi], n, thr, tracks[fi]) for n in range(count)]
    back, front = tracks[bi], tracks[fi]

    zones = [_zone(ev.front) for ev in proof]
    plate = plates.build(back, lambda n: (frame(n), (proof[n].once | proof[n].either) & ~zones[n]))
    for again in (True, False):
        fronts, lights = [], []
        for n in range(count):
            b, known = plates.view(plate, back.matrices[n], size)
            f, light = _label(frame(n), proof[n], zones[n], b, known, thr)
            fronts.append(f)
            lights.append(light.half())
        if again:
            seen = plates.build(back, lambda n: (frame(n) - lights[n].float(), ~dilate(fronts[n], 4)))
            plate = plates.Plate(torch.where(seen.known[None], seen.colour, plate.colour), seen.known | plate.known, plate.origin)
    fronts = _steady(frames, fronts, front, thr)

    def lit(n: int) -> tuple[Tensor, Tensor]:
        b, known = plates.view(plate, back.matrices[n], size)
        return b + lights[n].float(), known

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
        return _transmission(a, b, fronts[n], proof[n], others, thr)

    def soft(n: int) -> Tensor:
        t = edge(n)
        return torch.cat([t, ((t > 0.03) & (t < 0.97)).any(0, keepdim=True).float()])

    through = _over_holds(frames, [soft(n) for n in range(count)], front, thr)
    cache: dict[tuple[int, frozenset], list[Layer]] = {}

    def layers(n: int, without: frozenset = frozenset()) -> list[Layer]:
        """Frame `n`'s layers, back to front. Frames in `without` are not read to complete the back layer."""
        if (n, without) in cache:
            return cache[n, without]
        a = frame(n)
        b, _ = lit(n)
        mean, partly = through[n][:3].float(), through[n][3].float()
        trans = torch.where((partly >= 0.5)[None], mean, mean.round())
        trans = torch.where(trans < 0.03, torch.zeros_like(trans), torch.where(trans > 0.97, torch.ones_like(trans), trans))
        pure = (trans.amin(0) > 0.999) & ~dilate(fronts[n], 2)
        behind = b - lights[n].float()
        need = ~pure
        for m in (n + 1, n - 1, n + 2, n - 2):
            if 0 <= m < count and m not in without and need.any():
                step = _step(back, n, m)
                other, inside = geometry.warp(frame(m) - lights[m].float(), step)
                clear, _ = geometry.sample((~dilate(fronts[m], 3))[None].float(), step, size, 'nearest')
                take = need & inside & (clear[0] > 0.5)
                behind = torch.where(take[None], other, behind)
                need = need & ~take
        behind = torch.where(pure[None], a - lights[n].float(), behind)
        out = [Layer(bi, behind, torch.zeros_like(a)), Layer(fi, a - trans * behind, trans)]
        while len(cache) >= KEEP:
            cache.pop(next(iter(cache)))
        cache[n, without] = out
        return out

    return layers
