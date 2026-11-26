"""Layers: a source frame split by track, only where tracks move differently. See DESIGN.md, section 4.2."""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable, NamedTuple

import cv2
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
SPECK = 60
SWEEP = 16
PLATE = 2.0
NEAR = 6
OUTSIDE = 3
INSIDE = 2
PRIOR = 4.0
REACH = 3
WINDOW = 0.25
KEEP = 4
SWAP = 1.5
APART = 4.0
FRONT = 0.001
AROUND = 4
HELD = 0.8
CARRY = 2.0
THREADS = 8
OFF = 24 / 255
DRAWN = 0.02
LIGHT = 8


class Evidence(NamedTuple):
    """What a frame's neighbours prove about each pixel (bool, H x W).

    `front`: it held still on screen with a neighbour while the backdrop moved. `back`: it moved with the
    backdrop to every neighbour; `once`: to at least one (a redrawn part can travel like the backdrop for one
    pair). `either`: no neighbour can tell the two readings apart (flat paint). `lost`: a neighbour can tell them
    apart but neither explains the pixel, and no neighbour explains it (a redraw, or its place there is covered); a
    neighbour across which a moving front is redrawn explains nothing by the backdrop's reading. `rides`: lost, yet
    every neighbour that tells finds it within a pixel of the backdrop's step (the 3 x 3 interval test) and not where
    it stands: a cel drifting on the backdrop by a pixel a frame (ep-a38's canopy).
    """
    front: Tensor
    back: Tensor
    once: Tensor
    either: Tensor
    lost: Tensor
    rides: Tensor


def dilate(mask: Tensor, r: int) -> Tensor:
    """The mask grown by `r` pixels (a square)."""
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def components(mask: Tensor, eight: bool = False) -> tuple[Tensor, int]:
    """The connected pieces of `mask` (bool, H x W), 4 connected or with `eight` 8 connected: an int32 label per
    pixel on the mask's device, 0 outside the mask and 1 to `count` inside, and `count`. Numbers are only names."""
    count, labels = cv2.connectedComponents(mask.cpu().numpy().view(np.uint8), connectivity=8 if eight else 4,
                                            ltype=cv2.CV_32S)
    return torch.from_numpy(labels).to(mask.device), count - 1


def nearer(a: Tensor, b: Tensor) -> Tensor:
    """Bool (H, W): where the nearest pixel of `a` is strictly nearer than the nearest pixel of `b`, exactly; an empty
    mask is infinitely far."""
    far = lambda m: ndimage.distance_transform_edt(~m) if m.any() else np.full(m.shape, np.inf)
    return torch.from_numpy(far(a.cpu().numpy()) < far(b.cpu().numpy())).to(a.device)


def nearest(labels: Tensor, reach: int) -> Tensor:
    """Per pixel, the label of the nearest labelled (non zero) pixel of `labels` within `reach` px, 0 where there is
    none. Of equally near ones, the one in the smallest column, then in the smallest row: SciPy's feature transform
    breaks ties so (it finds the nearest in each column, the upper one on a tie, then the leftmost column)."""
    h, w = labels.shape
    padded = F.pad(labels, (reach,) * 4)
    near = torch.zeros_like(labels)
    for _, dx, dy in sorted((dx * dx + dy * dy, dx, dy) for dx in range(-reach, reach + 1)
                            for dy in range(-reach, reach + 1) if dx * dx + dy * dy <= reach * reach):
        near = torch.where(near > 0, near, padded[reach + dy:reach + dy + h, reach + dx:reach + dx + w])
    return near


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
        step = track.matrices[n + 1] @ geometry.inv(track.matrices[n])
        moved, inside = geometry.warp(to_float(frames[n + 1]), step)
        d = (moved - to_float(frames[n])).abs().amax(0)[inside][::7]
        low.append(float(d.kthvalue(int(0.3 * len(d)) + 1).values))
    return float(np.clip(3.6 * float(np.median(low)), 3 / 255, 8 / 255))


def _step(track: Track, n: int, m: int) -> Tensor:
    """Where a pixel of frame `n` sits in frame `m` when it follows `track`."""
    return track.matrices[m] @ geometry.inv(track.matrices[n])


def _range(c: Tensor, m: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor, Tensor]:
    """What `c` (bilinear) shows where `m` reads each pixel, and its low and high value over the positions within
    `WINDOW` px of there."""
    s = torch.stack([geometry.sample(c, geometry.translation(dx, dy, m.device) @ m, size)[0]
                     for dy in (-WINDOW, 0.0, WINDOW) for dx in (-WINDOW, 0.0, WINDOW)])
    return s[4], s.amin(0), s.amax(0)


def _pair(a: Tensor, c: Tensor, back: Tensor, front: Tensor, thr: float, alone: bool = False) -> tuple[Tensor, ...]:
    """Frame `a` read in its neighbour `c` under the backdrop's step `back` and the front's step `front`: how far `a`
    (the lighting change removed) falls outside each reading's range, how far apart the two readings are, where both
    lie inside `c`, where `a` lies over OFF outside `c`'s 3 x 3 in the front's coordinates, where the 3 x 3 interval
    test explains `a` under the backdrop's step and not the front's (it rides the backdrop within a pixel), and where
    `c` shows `a` unchanged in the front's coordinates (that test), with `alone` only where the backdrop's step does not
    show it unchanged too (flat paint matches under both)."""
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
    return (rb, rf, apart, inside, rough_f > OFF, (rough_b < thr) & (rough_f >= thr),
            (rough_f < thr) & inside_f & ~(alone & (rough_b < thr)))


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
    """`evidence`, and for each neighbour `m` the pixels it shows unchanged in the front's coordinates; when the front
    moves, not in the backdrop's too: a link along the front's step there carried its label onto flat backdrop paint
    of other frames, held there (s1-day-pan's sky and soft trees). When the front moves, a neighbour across which it
    is redrawn proves nothing moved with the backdrop, as the backdrop's reading passes by chance on the new drawing
    (s1-day-pan: an 18k px hole in a flat cape, gaps along strokes in the rows only that neighbour shows): where only
    that reading passes the pixel is lost, and the plate decides. It is redrawn when over DRAWN of what the other
    neighbour proves front lies over OFF outside it, more than the other way round (a neighbour across a redraw
    itself proves only chance pixels)."""
    a = to_float(frames[n])
    eye = torch.eye(3, dtype=torch.float64, device=a.device)
    alone = front is not None and len(tracks_.runs(front)) > 1
    ahead, once, told, passed = (torch.zeros(a.shape[-2:], dtype=torch.bool, device=a.device) for _ in range(4))
    every, rides, kept, pairs = torch.ones_like(ahead), torch.ones_like(ahead), {}, {}
    for m in (n - 1, n + 1):
        if 0 <= m < len(frames):
            still = eye if front is None else _step(front, n, m)
            *pairs[m], kept[m] = _pair(a, to_float(frames[m]), _step(back, n, m), still, thr, alone)
    proven = {m: (apart > 2 * thr) & inside & (rf < thr) & (rb >= thr) for m, (rb, rf, apart, inside, *_) in pairs.items()}
    redrawn = {m: (proven[2 * n - m] & inside & off).sum().double() / (proven[2 * n - m] & inside).sum().clamp(min=1)
               for m, (*_, inside, off, _) in pairs.items() if alone and 2 * n - m in pairs}
    for m, (rb, rf, apart, inside, _, drift) in pairs.items():
        proves = redrawn[m] <= redrawn[2 * n - m].clamp(min=DRAWN) if m in redrawn else True
        tells = (apart > 2 * thr) & inside
        follows = tells & (rb < thr) & (rf >= thr)
        ahead |= proven[m]
        once |= follows & proves
        every &= follows | ~inside
        told |= tells
        passed |= tells & (rf < thr) | follows & proves
        rides &= drift & proves | ~tells
    clash = ahead & once
    lost = told & ~passed
    return Evidence(ahead & ~clash, every & once & ~clash, once & ~clash, ~told, lost, lost & rides), kept


def _regions(a: Tensor, front: Tensor, back: Tensor, thr: float) -> Tensor:
    """Front labels from the decided pixels: every connected region of undecided pixels takes the label most of the
    decided pixels within `REACH` px of it carry (each votes for the region nearest to it), which keeps the edge it
    induces as short as it can be. Regions are flat first (no step over `thr` to a neighbour), so one never spreads
    across an edge of the picture; the undecided edges are labelled after them. Then specks of front are dropped."""
    dy = ((a[:, 1:] - a[:, :-1]).abs().amax(0) >= thr).float()
    dx = ((a[:, :, 1:] - a[:, :, :-1]).abs().amax(0) >= thr).float()
    step = F.pad(dy, (0, 0, 1, 0)) + F.pad(dy, (0, 0, 0, 1)) + F.pad(dx, (1, 0)) + F.pad(dx, (0, 1)) > 0
    f, k = front, back & ~front
    for part in (~step, torch.ones_like(step)):
        labels, count = components(~(f | k) & part)
        if not count:
            continue
        near = torch.where(f | k, nearest(labels, REACH), 0)
        total = torch.bincount(near.flatten(), minlength=count + 1)
        fronts = torch.bincount(near[f], minlength=count + 1)
        joins, told = 2 * fronts > total, total > 0
        joins[0] = told[0] = False
        f, k = f | joins[labels], k | (told & ~joins)[labels]
    labels, _ = components(f)
    keep = torch.bincount(labels.flatten()) >= SPECK
    keep[0] = False
    return keep[labels]


def _label(a: Tensor, ev: Evidence, b: Tensor, known: Tensor, ok: Tensor, inside: Tensor, thr: float,
           reach: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """A frame's front mask, lighting field and the pixels unlike the plate. Decided front: it held while the backdrop
    moved, or it is unlike the plate and `lost` (not riding the backdrop: what drifts on it by a pixel is no proof of
    holding, and is left to `_regions`) or flat nearer a pixel that held than one that moved (`inside`, from
    `nearer`), or, with `reach` (a frame with one neighbour), it is `lost` and the plate knows nothing within `reach` px
    of it: nothing can tell it, so it keeps its source timing. Decided back: it moved with the backdrop, or it is `lost`
    and like the plate. The rest is left to `_regions`. The lighting field is read from the pixels `ok`, which must be
    backdrop."""
    light = lighting(a - b, ok & known)
    lit = b + field(light, tuple(a.shape[-2:]))
    off = (F.relu(-F.max_pool2d(-lit[None], 3, 1, 1)[0] - a) + F.relu(a - F.max_pool2d(lit[None], 3, 1, 1)[0])).amax(0)
    like, unlike = (off < PLATE * thr) & known, (off >= PLATE * thr) & known
    front = ev.front | ((ev.lost & ~ev.rides | (ev.either & inside)) & unlike)
    if reach is not None:
        front = front | (ev.lost & ~dilate(known, reach))
    return _moving(_regions(a, front, ev.once | (ev.lost & like), thr), unlike, ev), light, unlike


def _moving(front: Tensor, unlike: Tensor, ev: Evidence) -> Tensor:
    """`front` less every connected piece of front or of paint unlike the plate in which more pixels moved with the
    backdrop than held or were lost: one thing, one decision, so a glow riding the backdrop is not torn by its few
    pixels that read as held."""
    pieces, count = components(front | unlike, eight=True)
    tally = lambda m: torch.bincount(pieces[m], minlength=count + 1)
    return front & ~(tally(ev.once) > tally(ev.front | ev.lost))[pieces]


def _links(frame: Callable[[int], Tensor], fronts: list[Tensor], front: Track, kept: list[dict[int, Tensor]],
           thr: float) -> list[dict[int, Tensor]]:
    """Where a frame and its neighbour show one drawing, the same seen from both. Near a drawing that is the drawing's
    textured pixels within `AROUND` px: `HELD` of them unchanged links its edge and the pockets the backdrop slides
    under, fewer cut the link even where the pixel matches (flat paint across a redraw). Elsewhere, `kept`."""
    near = [dilate(f, NEAR) for f in fronts]
    pool = lambda x: F.avg_pool2d(x[None, None].float(), 2 * AROUND + 1, 1, AROUND, count_include_pad=False)[0, 0]

    def one(n: int, m: int) -> Tensor:
        a = frame(n)
        sure = fronts[n] & ((F.max_pool2d(a[None], 3, 1, 1)[0] + F.max_pool2d(-a[None], 3, 1, 1)[0]).amax(0) > 2 * thr)
        share, some = pool(sure & kept[n][m]), pool(sure)
        return torch.where(some > 0, (share >= HELD * some) & (kept[n][m] | near[n]), kept[n][m])

    links = [{m: one(n, m) for m in kept[n]} for n in range(len(fronts))]
    seen = lambda n, m: geometry.sample(links[m][n][None].float(), _step(front, n, m), mode='nearest')[0][0] > 0.5
    return [{m: links[n][m] & seen(n, m) for m in links[n]} for n in range(len(fronts))]


def _over_holds(count: int, value: Callable[[int], Tensor], front: Track,
                kept: list[dict[int, Tensor]]) -> list[Tensor]:
    """Every frame's `value(n)` (C, H, W, in [0, 1]) averaged over the run of frames that `kept` links at the pixel, so
    what holds on screen has one value for as long as it holds. Returned in half precision, in host memory: a whole
    shot's running sums on the card took 5 GiB of a 144 frame shot (ep-a38 peaked at 11.1 GiB)."""
    own = [torch.cat([v, torch.ones_like(v[:1])]).half().cpu() for v in map(value, range(count))]
    card, still = lambda x: x.to(front.matrices.device), len(tracks_.runs(front)) == 1

    def carried(x: Tensor, n: int, m: int) -> Tensor:
        return kept[n][m].half() * (x if still else geometry.sample(x.float(), _step(front, n, m))[0].half())

    ahead = [own[0]]
    for n in range(1, count):
        ahead.append((card(own[n]) + carried(card(ahead[-1]), n, n - 1)).cpu())
    out, behind = [None] * count, card(own[-1])
    for n in range(count - 1, -1, -1):
        behind = behind if n == count - 1 else card(own[n]) + carried(behind, n, n + 1)
        total = card(ahead[n]).float() + behind.float() - card(own[n]).float()
        out[n], ahead[n], own[n] = (total[:-1] / total[-1]).half().cpu(), None, None
    return out


def _apart(a: Track, b: Track, n: int) -> float:
    """How far apart the steps of `a` and `b` from frame `n` to `n + 1` put a corner of the screen, in px."""
    corners = geometry.corners(a.size, a.matrices.device)
    ends = [geometry.apply(_step(t, n, n + 1), corners) for t in (a, b)]
    return float((ends[0] - ends[1]).norm(dim=-1).max())


def _ahead(proof: list[Evidence], back: Track, front: Track) -> bool:
    """Whether `back` is the one in front after all. When both move, every pair of frames on which they move `APART` px
    or more apart votes for the track that carries the outline between their proven pixels (the edge of the layer in
    front travels with it, whatever the support of either), and a `SWAP` majority of those votes decides. Otherwise, or
    on a split vote: whether the pixels proven to follow `front` keep their place under `back`'s motion `SWAP` times
    better than under `front`'s own. A front stays in front on anything less."""
    def lands(mask: Callable[[int], Tensor], track: Track, n: int) -> Tensor:
        moved = geometry.sample(mask(n)[None].float(), _step(track, n + 1, n), mode='nearest')[0][0] > 0.5
        return moved & dilate(mask(n + 1), 1)
    if len(tracks_.runs(front)) > 1:
        rim = lambda n: (proof[n].front & dilate(proof[n].once, 2)) | (proof[n].once & dilate(proof[n].front, 2))
        votes = [0, 0]
        for n in (n for n in range(len(proof) - 1) if _apart(back, front, n) >= APART):
            b, f = lands(rim, back, n), lands(rim, front, n)
            lead = int((b & ~f).sum()) - int((f & ~b).sum())
            if lead:
                votes[lead > 0] += 1
        if max(votes) > SWAP * min(votes):
            return votes[1] > votes[0]
    picks = range(0, len(proof) - 1, max(1, (len(proof) - 1) // 12))
    hits = lambda track: sum(float(lands(lambda k: proof[k].front, track, n).sum()) for n in picks)
    return hits(back) > SWAP * hits(front)


def _transmission(a: Tensor, lit: Tensor, known: Tensor, front: Tensor, others: list[tuple[Tensor, Tensor, Tensor]],
                  thr: float) -> Tensor:
    """Frame `a`'s transmission (H, W): 1 behind, and over the front and `OUTSIDE` px around it the least squares slope
    of the frame on the backdrop `lit`, from the neighbours `others` that fit (the backdrop sliding under a held edge,
    a soft rim or a light) and, in the band around the front's edge, from the frame itself (against the nearest front
    colour), pulled to the label (0 in `front`) by `PRIOR`."""
    base = (~front).float()
    away = torch.where(front & known, (a - lit).abs().amax(0), torch.full_like(base, -1.0))
    far, index = F.max_pool2d(away[None, None], 2 * OUTSIDE + 1, 1, OUTSIDE, return_indices=True)
    ink = a.flatten(1)[:, index.flatten()].view_as(a)
    band = dilate(front, OUTSIDE) & dilate(~front, INSIDE)
    pairs = [(a - ink, lit - ink, known & band & (far[0, 0] >= 0))] + [(c - a, m - lit, ok) for c, m, ok in others]
    num, den = torch.zeros_like(base), torch.zeros_like(base)
    for di, db, ok in pairs:
        power = (db * db).sum(0)
        dot = (di * db).sum(0)
        fits = ((di - (dot / (power + 1e-9)).clamp(0, 1)[None] * db).abs().amax(0) < 1.5 * thr) & ok
        num += torch.where(fits, dot, torch.zeros_like(dot))
        den += torch.where(fits, power, torch.zeros_like(power))
    prior = PRIOR * thr * thr
    mixed = ((num + prior * base) / (den + prior)).clamp(0, 1)
    mixed = torch.where((mixed < 0.1) | (mixed > 0.9), mixed.round(), mixed)
    return torch.where(dilate(front, OUTSIDE), mixed, base)


def _relit(plain: Tensor, own: Tensor, seen: Tensor, thr: float) -> tuple[Tensor, Tensor]:
    """The plate `plain` under the light the frame itself shows: around each pixel (LIGHT px) the mean of the frame's own
    back pixels `own` (where `seen`) and their one gain on the plate there, pulled to 1 by PRIOR. And where that is a
    light: a row of own pixels around, their mean over OFF from the plate's (less is the plate's own error, and a
    neighbour's pixel completes better)."""
    k = 2 * LIGHT + 1
    share = F.avg_pool2d(seen[None, None].float(), k, 1, LIGHT)[0]
    mean = lambda x: F.avg_pool2d((x * seen)[None], k, 1, LIGHT)[0] / share.clamp(min=1e-6)
    mo, mp, prior = mean(own), mean(plain), PRIOR * thr * thr
    gain = ((mean(own * plain) - mo * mp).sum(0) + prior) / ((mean(plain * plain) - mp * mp).sum(0) + prior)
    return mo + gain.clamp(0, 1) * (plain - mp), (share[0] * k >= 1) & ((mo - mp).abs().amax(0) > OFF)


def _held(near: Tensor, reads: Tensor, shown: Tensor, reach: float, seen: Evidence) -> tuple[Tensor, Tensor]:
    """The pixels of a frame that hold still with the front: every pocket, whole, that reads a back point its `near`
    frames do not show at an instant the frame is shown or has no pixel that moved with the backdrop (`seen`), unless
    one of its pixels moved with it to both neighbours, and each pixel of `shown` (the front lets something through)
    that `reads` a point no frame surely shows. A pocket is a region of `shown` where a square half the backdrop's
    `reach` over those instants wide does not fit."""
    r = max(1, round(reach / 2))
    pockets, count = components(shown & ~dilate(~dilate(~shown, r), r))
    tally = lambda mask: torch.bincount(pockets[mask & (pockets > 0)], minlength=count + 1)
    hold = ((tally(near) > 0) | (tally(seen.once) == 0)) & (tally(seen.back) == 0)
    hold[0] = False
    return hold[pockets], reads & shown


def split(frames: Tensor, tracks: list[Track]) -> Callable[..., list[Layer]] | None:
    """A function from a frame index to that frame's layers, for a shot of a backdrop and what stands in front of it
    (drawings that hold still on screen, or a cel sliding on a track of its own).

    The backdrop is the best supported moving track, the front the best supported other one; which is in front is
    read from the frames. Under the front the back layer is completed from the nearest frames that surely show the
    point, then from the median of every frame that surely shows it, and under a light the frame itself shows around,
    from that median as the light shows it (`_relit`): the plate of what was labelled back only tells a drawing from
    the backdrop. A pixel that would show a point no frame surely shows, and a pocket the neighbours do
    not complete, hold still with the front, decided once for as long as the drawing around holds. A low frequency
    lighting field stays on the front layer, so a flash or a glow's halo does not slide with the backdrop. Returns
    None when the shot is not of that kind, or when under `FRONT` of the frame is proven to stand in front.
    """
    moving = [i for i, t in enumerate(tracks) if len(tracks_.runs(t)) > 1]
    if len(tracks) < 2 or not 0 < len(moving) <= 2:
        return None
    bi = max(moving, key=lambda i: tracks[i].support)
    fi = max((i for i in range(len(tracks)) if i != bi), key=lambda i: tracks[i].support)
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

    shine = lambda n: field(lights[n], size)
    told = [bool((~ev.either).any()) for ev in proof]
    with ThreadPoolExecutor(THREADS) as pool:
        far = pool.map(lambda m: nearer(*m), torch.stack([torch.stack([ev.front, ev.once]) for ev in proof]).cpu())
        plate = plates.build(back, frame, lambda n: proof[n].once)
        inside = [x.to(frames.device) for x in far]
    fronts, apart = None, [_apart(back, front, n) for n in range(count - 1)]
    ends = {n: math.ceil(max(apart[max(n - 1, 0):n + 1], default=0.0)) for n in (0, count - 1)}
    for again in (True, True, False):
        ok = [proof[n].once if fronts is None else ~dilate(fronts[n], 4) for n in range(count)]
        labelled = [_label(frame(n), proof[n], *plates.view(plate, back.matrices[n], size), ok[n], inside[n], thr,
                           ends.get(n)) for n in range(count)]
        fronts, lights, unlike = (list(x) for x in zip(*labelled))
        if again:
            seen = plates.build(back, lambda n: frame(n) - shine(n), lambda n: ~dilate(fronts[n], 4) & told[n])
            plate = plates.Plate(torch.where(seen.known[None], seen.colour, plate.colour), seen.known | plate.known,
                                 plate.origin)
    near = [{m: kept[n][m] & dilate(fronts[n], NEAR) for m in kept[n]} for n in range(count)]
    carry = _over_holds(count, lambda n: fronts[n][None].float(), front, near)
    fronts = [f | (e[0].to(f.device) > 0) for f, e in zip(fronts, carry)]
    del near, carry, inside

    @lru_cache(3)
    def lit(n: int) -> tuple[Tensor, Tensor]:
        """The plate under frame `n`'s light, and where it is known: asked for the frame and for both its neighbours."""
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

    links = lambda: _links(frame, fronts, front, kept, thr)
    own = [edge(n).half().cpu() for n in range(count)]
    lit.cache_clear()
    solved = _over_holds(count, lambda n: torch.stack([t := own[n].to(frames.device).float(), ((t > 0) & (t < 1)).float()]),
                         front, links())

    def through(n: int) -> Tensor:
        mean, partly = solved[n].to(frames.device).float()
        return torch.where(partly >= 0.5, mean, mean.round())

    clears = [~dilate(f, 3) & (through(n) > 0.999) for n, f in enumerate(fronts)]
    sures = [c & (~u | ev.back) & t for c, u, ev, t in zip(clears, unlike, proof, told)]
    surely = plates.build(back, lambda n: frame(n) - shine(n), lambda n: sures[n])

    sweeps: dict[int, tuple[list[Tensor], float]] = {}

    def sweep(n: int) -> tuple[list[Tensor], float]:
        """The matrices that read frame `n` at the instants it is shown, and how far they carry its centre."""
        if n not in sweeps:
            at = [back.matrices[n] @ geometry.inv(tracks_.sample(back, min(max(n + k / SWEEP, 0), count - 1)))
                  for k in range(-SWEEP // 2, SWEEP // 2 + 1)]
            centre = geometry.up(torch.tensor([[size[1] / 2, size[0] / 2]], dtype=torch.float64), back.matrices.device)
            sweeps[n] = at, float(torch.stack([(geometry.apply(a, centre) - centre).norm() for a in at]).max())
        return sweeps[n]

    def held(n: int, trans: Tensor, without: frozenset = frozenset()) -> tuple[list, Tensor, Tensor, Tensor]:
        """The neighbours that complete frame `n`'s back layer where they surely show the point (`sures`: clear of their
        front by their own transmission over the hold too, as a label can miss a drawing the hold holds: ep-a518's coat
        came as backdrop into the band a redraw uncovers), its pixels that hold still with the front (`_held`): those
        that read a point neither they nor `surely` show (not `surely` where a neighbour shows it clear of its front but
        not surely: the backdrop may have changed there), a point past
        the frame's edge counting as shown where the next frame in time shows it clear of its front, and its pixels
        that never hold: those that moved with the backdrop to both neighbours, where it carries them `CARRY` px or
        more while the frame is shown (slower, a proof of motion is too weak to outrank a hold)."""
        need, takes, doubt = ~((trans > 0.999) & ~dilate(fronts[n], 2)), [], torch.zeros_like(trans, dtype=torch.bool)
        pick = lambda x, a: geometry.sample(x[None].float(), a, size, 'nearest')
        for m in (n + 1, n - 1, n + 2, n - 2):
            if 0 <= m < count and m not in without:
                (clear, inside), (shows, _) = pick(sures[m], _step(back, n, m)), pick(clears[m], _step(back, n, m))
                takes.append((m, need & inside & (clear[0] > 0.5)))
                need, doubt = need & ~takes[-1][1], doubt | (inside & (shows[0] > 0.5) & (clear[0] < 0.5))
        at, reach = sweep(n)
        gone = []
        for k, a in enumerate(at):
            m = n + (1 if k > SWEEP // 2 else -1)
            there, seen = pick(clears[m], _step(back, n, m) @ a) if 0 <= m < count and m not in without else (None, None)
            gone.append(True if seen is None else ~(seen & (there[0] > 0.5)))

        def reads(unsure: Tensor) -> Tensor:
            out = torch.zeros_like(unsure)
            for a, outside in zip(at, gone):
                here, inside = pick(unsure, a)
                out |= torch.where(inside, here[0] > 0.5, outside)
            return out

        known = plates.known(surely, back.matrices[n], size) & ~doubt
        pockets, unseen = _held(reads(need), reads(need & ~known), trans > 0, reach, proof[n])
        return takes, pockets, unseen, proof[n].back & (reach >= CARRY)

    def pocket(n: int) -> Tensor:
        # Light a drawing lets through inside is no pocket: carried along the links of flat paint it held speckle.
        rim = torch.where(dilate(~fronts[n], INSIDE), own[n].to(frames.device).float(), 0.0)
        return held(n, rim)[1][None].float()

    ever = _over_holds(count, pocket, front, links())
    cache: dict[tuple[int, frozenset], list[Layer]] = {}

    def layers(n: int, without: frozenset = frozenset()) -> list[Layer]:
        """Frame `n`'s layers, back to front. Frames in `without` are not read to complete the back layer."""
        if (n, without) in cache:
            return cache[n, without]
        a, trans = frame(n), through(n)
        (behind, known), own = plates.view(surely, back.matrices[n], size), (trans > 0.999) & ~dilate(fronts[n], 2)
        lit, glows = _relit(behind, a - shine(n), own & known, thr)
        takes, pockets, unseen, free = held(n, trans, without)
        for m, take in takes:
            behind = torch.where(take[None], geometry.warp(frame(m) - shine(m), _step(back, n, m))[0], behind)
        behind = torch.where(own[None], a - shine(n), torch.where((glows & known)[None], lit, behind))
        ever_n = (ever[n][0].to(frames.device) > 0) & dilate(fronts[n], max(1, round(sweep(n)[1] / 2)))
        trans = torch.where((pockets | unseen | ever_n) & ~free, 0.0, trans)[None].expand_as(a)
        out = [Layer(bi, behind, torch.zeros_like(a)), Layer(fi, a - trans * behind, trans)]
        while len(cache) >= KEEP:
            cache.pop(next(iter(cache)))
        cache[n, without] = out
        return out

    return layers
