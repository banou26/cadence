"""Scores of converter outputs against exact truth or against what the source proves. See DESIGN.md, section 4.5."""

import math
from itertools import islice
from typing import Callable, Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from . import geometry, render
from . import layers as layers_
from . import tracks as tracks_
from .io import to_float, to_u16
from .model import Layer, Track

CODES = (4, 12, 24)
WORST = 5
IDENTITY = 0.005
HELD = 0.5
TOLD = 0.001
SAMPLE = 8
GREY = 0.5
BAND = 3
FLIP = 0.15
CRAWL = 2
CLASSES = ('front', 'back', 'edge', 'strip')
TILE = 256
PEAKS = 3
PEAK = 0.08
TEXTURED = 0.01
WINDOW = 15
PEEL = 0.5
REACH = 2
CARRY = 3
PERSIST = 24
NEAR = 24 / 255
ALONE = 6

Predict = Callable[[Tensor, int, float], Tensor]


def _image(x: Tensor) -> Tensor:
    return x if x.is_floating_point() else to_float(x)


def _psnr(mse: float) -> float:
    return 10 * math.log10(1 / max(mse, 1e-10))


def _eye(device) -> Tensor:
    return torch.eye(3, dtype=torch.float64, device=device)


def _step(track: Track, n: int, m: int) -> Tensor:
    return track.matrices[n] @ geometry.inv(track.matrices[m])


def error(predicted: Tensor, truth: Tensor, mask: Tensor | None = None) -> dict:
    """How far `predicted` is from `truth` (3, H, W), over the pixels of the bool `mask` (H, W), or all of them.

    `over4`, `over12`, `over24` count the pixels whose largest channel difference is over that many codes (1 code
    is 1/255); `mean` is the mean absolute difference in codes; `psnr` is in dB, 100 at most; `pixels` is how
    many pixels were judged.
    """
    d = (_image(predicted) - _image(truth)).abs() * 255
    if mask is not None:
        d = d[:, mask]
    worst = d.amax(0)
    pixels = worst.numel()
    mse = float((d / 255).square().mean()) if pixels else 0.0
    return {f'over{c}': int((worst > c).sum()) for c in CODES} | {
        'mean': float(d.mean()) if pixels else 0.0,
        'psnr': _psnr(mse),
        'pixels': pixels,
    }


def _total(scores: list[dict]) -> dict:
    pixels = sum(s['pixels'] for s in scores)
    share = [s['pixels'] / max(pixels, 1) for s in scores]
    mse = sum(w * 10 ** (-s['psnr'] / 10) for w, s in zip(share, scores))
    return {f'over{c}': sum(s[f'over{c}'] for s in scores) for c in CODES} | {
        'mean': sum(w * s['mean'] for w, s in zip(share, scores)),
        'psnr': _psnr(mse),
        'pixels': pixels,
    }


def _summary(scores: list[dict], key: str) -> dict:
    ranked = sorted(scores, key=lambda s: (s['over12'], s['over4'], s['mean']), reverse=True)
    return {'total': _total(scores), 'worst': [s[key] for s in ranked[:WORST]], key + 's': scores}


def against_truth(shot, outputs: Iterable[Tensor]) -> dict:
    """A synthetic shot's exact output frames (`shot.truth`) against the converter's outputs in output order.

    The truth stops at the last source frame, so only the first `len(shot.truth)` outputs are compared; fewer is an
    error. Returns the score of every frame, their total and `worst`, the frames with the most pixels over 12 codes
    first.
    """
    pairs = zip(islice(outputs, len(shot.truth)), shot.truth, strict=True)
    scores = [error(o, t) | {'frame': k} for k, (o, t) in enumerate(pairs)]
    return _summary(scores, 'frame')


def noise(frames: Tensor, tracks: list[Track]) -> float:
    """The shot's noise threshold in [0, 1] units, as the layers measure it (`layers.noise`, DESIGN.md 4.1) under
    the track with the most support, so a score and the converter call the same difference a match."""
    u16 = frames if frames.dtype == torch.uint16 else to_u16(frames)
    return layers_.noise(u16, max(tracks, key=lambda t: t.support))


def still_share(tracks: list[Track]) -> float:
    """The share of the frame that decisively holds still on screen: the support of the track that never moves."""
    return max((t.support for t in tracks if not render.moves(t)), default=0.0)


def _on(tracks: list[Track], t: float, m: int) -> bool:
    return all(torch.allclose(tracks_.sample(track, t), track.matrices[m], atol=1e-6) for track in tracks)


def held(after: Tensor, before: Tensor, tracks: list[Track], n: int, m: int, tau: float) -> Tensor:
    """Bool (H, W): the pixels of `after` (frame `m`) that `before` (frame `n`) shows under one of the tracks.

    A pixel holds under a track when its position in frame `n` lies within the outer pixel centres and it passes
    the interval test there, widened by `tau`.
    """
    a, b = _image(after), _image(before)
    out = torch.zeros(a.shape[-2:], dtype=torch.bool, device=a.device)
    for track in tracks:
        reading = _step(track, n, m)
        r, _ = geometry.interval_residual(a, b, reading)
        out |= render.shows(reading, tuple(a.shape[-2:]), a.device) & (r <= tau)
    return out


def _holding(frames: Tensor, tracks: list[Track], n: int, m: int, tau: float) -> tuple[Tensor, Tensor]:
    """Frame `m`'s pixels that no moving track explains, decisively (residual over twice `tau` under each, inside
    frame `n`), and those of them the identity explains."""
    a, b = _image(frames[m]), _image(frames[n])
    told = torch.ones(a.shape[-2:], dtype=torch.bool, device=a.device)
    for track in tracks:
        if render.moves(track):
            r, valid = geometry.interval_residual(a, b, _step(track, n, m))
            told &= valid & (r > 2 * tau)
    r, _ = geometry.interval_residual(a, b, _eye(a.device))
    return told, told & (r <= tau)


def _brackets(t: float, count: int) -> tuple[int, int]:
    """The frames of the shot on either side of `t`; past either end of the shot, the end frame twice."""
    return min(max(math.floor(t), 0), count - 1), min(max(math.floor(t) + 1, 0), count - 1)


def _peel(image: Tensor, layer: tuple[Tensor, Tensor] | None) -> tuple[Tensor, Tensor]:
    """What lies behind a layer in front of `image` (its premultiplied colour and transmission), and where it can be
    told: at least PEEL of it shows through there and all around (3 x 3). Without a layer: the image, everywhere."""
    if layer is None:
        return image, torch.ones(image.shape[-2:], dtype=torch.bool, device=image.device)
    colour, transmission = layer
    shows = -F.max_pool2d(-transmission.amin(0)[None, None], 3, 1, 1)[0, 0] >= PEEL
    return (image - colour) / transmission.clamp(min=PEEL), shows


def _readings(frames: Tensor, tracks: list[Track], t: float, tau: float,
              still: Callable[[int], tuple[Tensor, Tensor] | None] | None = None, kept: dict | None = None,
              front: Callable[[int], Layer] | None = None, warped: dict | None = None, ends: bool = False) -> list[tuple]:
    """Per bracketing frame and track moved to `t`: the low and high bound an output pixel may take, where the
    reading lies inside the frame (and, with `still`, behind that frame's held layer where it shows through), the
    frame, whether the frame is read where it stands (a track that has not moved it), and where it reads paint that
    the frame's `front` layer lets at least PEEL of through (everywhere on that layer's own track, or without it).
    `kept` carries from one instant to the next, for the frames bracketing `t` only, each frame's range and its last
    reading per track with its matrix: a frame read under the same matrix again (a track that holds) is not read
    twice. `warped` (see `made_up`) gives a frame already moved to `t` by a track."""
    kept = {} if kept is None else kept
    now = list(dict.fromkeys(_brackets(t, len(frames))))
    for m in [m for m in kept if m not in now]:
        del kept[m]
    out, back = [], [geometry.inv(tracks_.sample(track, t, ends)) for track in tracks]
    for m in now:
        if m not in kept:
            b, shows = _peel(_image(frames[m]), still(m) if still else None)
            cover = front(m) if front else None
            kept[m] = (b, shows, torch.cat([-F.max_pool2d(-b[None], 3, 1, 1)[0], F.max_pool2d(b[None], 3, 1, 1)[0]]), {},
                       cover and (cover.track, cover.transmission.amin(0)[None]))
        b, shows, pooled, read, cover = kept[m]
        for i, track in enumerate(tracks):
            a = track.matrices[m] @ back[i]
            if i not in read or not torch.equal(read[i][0], a):
                bounds, valid = geometry.sample(pooled, a)
                moved = None if still or not warped else warped.get((m, t, id(track)))
                moved = geometry.warp(b, a)[0] if moved is None else moved
                if still:
                    valid = valid & (geometry.sample(shows[None].float(), a, mode='nearest')[0][0] > 0.5)
                stands = bool(torch.allclose(a, _eye(a.device), atol=1e-6))
                through = valid if cover is None or i == cover[0] else geometry.sample(cover[1], a)[0][0] >= PEEL
                read[i] = a, moved, (torch.minimum(bounds[:3], moved) - tau, torch.maximum(bounds[3:], moved) + tau,
                                     valid, m, stands, through)
            out.append(read[i][2])
    return out


def _nearest(image: Tensor, readings: list[tuple], memo: dict | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """How far each pixel of `image` lies outside the range of the reading nearest to it (H, W: 0 inside a range,
    inf where no reading lies inside its frame), and that range (low and high, 3 x H x W). `memo` keeps each range's
    distance to this `image`, by the range's identity, for the next call on the same image and readings."""
    off, lo, hi = torch.full(image.shape[-2:], math.inf, device=image.device), image, image
    memo = {} if memo is None else memo
    for low, high, valid, *_ in readings:
        if id(low) not in memo:
            memo[id(low)] = (F.relu(low - image) + F.relu(image - high)).amax(0)
        miss = torch.where(valid, memo[id(low)], math.inf)
        nearer = miss < off
        off, lo, hi = torch.where(nearer, miss, off), torch.where(nearer, low, lo), torch.where(nearer, high, hi)
    return off, lo, hi


def _unexplained(image: Tensor, readings: list[tuple], memo: dict | None = None) -> Tensor:
    return _nearest(image, readings, memo)[0] > 0


def _guard(image: Tensor, under: Tensor, bad: Tensor, held: Tensor, readings: list[tuple],
           layer: tuple[Tensor, Tensor] | None, memo: dict | None = None) -> Tensor:
    """What is written of `image` (see `made_up`): `held` (its made up pixels and ghosts taken from its frame), but a
    `bad` one within NEAR of the range of the nearest of `readings` (judged `under` the held `layer`) is clamped to
    that range where this lies nearer than its frame's pixel to the mean of the explained pixels in its 3 x 3."""
    off, lo, hi = _nearest(under, readings, memo)
    near = under.clamp(lo, hi) if layer is None else layer[0] + layer[1].clamp(min=PEEL) * under.clamp(lo, hi)
    told = (off == 0).float()[None, None]
    around = (F.avg_pool2d(image[None] * told, 3, 1, 1) / F.avg_pool2d(told, 3, 1, 1))[0]  # NaN where none: held
    fits = bad & (off <= NEAR) & ((near - around).abs().amax(0) < (held - around).abs().amax(0))
    return torch.where(fits, near, held)


def _glides(image: Tensor, read: list[tuple], frame: Tensor, memo: dict) -> Tensor:
    """Per pixel, the frame moved by the track whose reading's range lies nearest `image` (`read`: matrix, moved frame,
    reading, as `_readings` keeps them); `frame` itself where none of them lies inside the frame."""
    off, out = _nearest(image, [r for _, _, r in read], memo)[0], frame
    for _, moved, (low, _, valid, *_) in read:
        out = torch.where((valid & (memo[id(low)] == off))[None], moved, out)
    return out


def _carried(readings: list[tuple], n: int, drawn: bool) -> list[tuple]:
    """The readings that move the frames other than `n`, where they read paint their front lets through, or with
    `drawn`, where they read that frame's drawing."""
    return [(*r[:2], r[2] & (~r[5] if drawn else r[5]), *r[3:]) for r in readings if r[3] != n and not r[4]]


def _ghost(image: Tensor, readings: list[tuple], n: int, memo: dict | None = None) -> Tensor:
    """Pixels (bool, H x W) that no reading of frame `n` holds and that another frame holds only where its drawing is:
    where it stands, or read through its front by a track that moves it. That frame's drawing showing through, a
    second drawing in one output, a coat's rim the backdrop carries into the band a redraw uncovers (ep-a518)."""
    own = [r for r in readings if r[3] == n]
    stands = [r for r in readings if r[3] != n and r[4]]
    return (_unexplained(image, own, memo) & ~_unexplained(image, stands + _carried(readings, n, True), memo)
            & _unexplained(image, _carried(readings, n, False), memo))


def _share(mask: Tensor) -> float:
    return float(mask.float().mean())


def _pooled(rows: list[dict], key: str) -> float:
    counts = [r[key] for r in rows]
    return sum(c for c, _ in counts) / max(sum(p for _, p in counts), 1)


def _tiles(image: Tensor) -> Tensor:
    """The detail of an image (3, H, W), its mean over the channels less a 9 x 9 mean, as half overlapping tiles of
    TILE px (T, TILE, TILE)."""
    y = image.mean(0)
    y = y - F.avg_pool2d(y[None, None], 9, 1, 4, count_include_pad=False)[0, 0]
    return y.unfold(0, TILE, TILE // 2).unfold(1, TILE, TILE // 2).reshape(-1, TILE, TILE)


def _surfaces(a: Tensor, b: Tensor) -> Tensor:
    """The phase correlation of each tile of `a` with the same tile of `b`."""
    win = torch.hann_window(TILE, periodic=False, device=a.device)
    win = win[:, None] * win
    cross = torch.fft.rfft2(b * win) * torch.fft.rfft2(a * win).conj()
    return torch.fft.irfft2(cross / (cross.abs() + 1e-9), s=(TILE, TILE))


def _pool(r: Tensor, k: int) -> Tensor:
    return F.max_pool2d(F.pad(r[:, None], (k, k, k, k), mode='circular'), 2 * k + 1, 1)[:, 0]


def dragged(before: Tensor, here: Tensor, after: Tensor, tau: float) -> tuple[int, int]:
    """Motions the conversion made inside a source frame that the next source frame does not continue.

    `before` and `here` are consecutive outputs made from one source frame, `after` the next output, made from the
    next source frame (float, 3 x H x W). Content on the wrong track is moved forward between the first two and
    snaps back at the third, which `made_up` cannot see: a source pixel moved by the wrong track is still a source
    pixel. Per tile of TILE px, each of the PEAKS highest peaks of the motion from `before` to `here` that is a
    pixel or more long and at least PEAK high is judged; it is dragged when the motion from `here` to `after` has no
    peak there of half its relative height. A tile is judged only when TEXTURED of its pixels carry detail over
    twice the noise threshold `tau`: on flat paint the only detail is grain, which rides its layer inside a source
    frame and is new (or left untouched by the encoder) in the next. Returns (dragged, judged); (0, 0) on a frame
    smaller than a tile.
    """
    if min(here.shape[-2:]) < TILE:
        return 0, 0
    a, b, c = _tiles(before), _tiles(here), _tiles(after)
    within, across = _surfaces(a, b), _surfaces(b, c)
    tops, index = torch.where(within == _pool(within, 2), within, -1.0).flatten(1).topk(PEAKS)
    x, y = (index % TILE + TILE // 2) % TILE - TILE // 2, (index // TILE + TILE // 2) % TILE - TILE // 2
    there = _pool(across, 1).flatten(1).gather(1, index)
    textured = (b.abs() > 2 * tau).float().mean((1, 2)) >= TEXTURED
    judged = textured[:, None] & (torch.maximum(x.abs(), y.abs()) >= 1) & (tops >= PEAK)
    bad = judged & (there / across.flatten(1).amax(1, keepdim=True) < 0.5 * tops / tops[:, :1])
    return int(bad.sum()), int(judged.sum())


def follows(frames: Tensor, tracks: list[Track], n: int, tau: float, readable: bool = False) -> dict[int, Tensor]:
    """Per moving track (by its index), the pixels of frame `n` (bool, H x W) that provably move with it: its step
    to the frame before and to the frame after explains them, the frame where they are does not, and the two
    readings lie over `2 tau` apart. Nothing at the ends of the shot, where one neighbour alone cannot say. With
    `readable`, the pixels that may move with it: a neighbour whose frame its step reads outside of does not count
    against them."""
    return _follows(frames, tracks, n, tau)[readable]


def _follows(frames: Tensor, tracks: list[Track], n: int, tau: float) -> tuple[dict, dict, dict]:
    """`follows` without and with `readable`, from one reading of the neighbours, and the pixels one neighbour proves
    to move with a track (the ends of the shot too) where none that can tell denies it and no pixel within ALONE px
    is proven by a neighbour to hold still against it: holding needs proof, and a held drawing's edge is one."""
    a, out, may, one, deny, held = _image(frames[n]), {}, {}, {}, {}, {}
    for m in (n - 1, n + 1):
        if not 0 <= m < len(frames):
            continue
        b = _image(frames[m])
        here, inside = geometry.interval_residual(a, b, _eye(a.device))
        for i, track in enumerate(tracks):
            if not render.moves(track):
                continue
            step = track.matrices[m] @ geometry.inv(track.matrices[n])
            there, valid = geometry.interval_residual(a, b, step)
            tells = valid & ((geometry.warp(b, step)[0] - b).abs().amax(0) > 2 * tau)
            sure = inside & (here > tau) & (there <= tau) & tells
            for got, hit in ((out, sure), (may, inside & (here > tau) & (sure | ~valid))):
                got[i] = got[i] & hit if i in got else hit
            for got, hit in ((one, sure), (deny, tells & ~sure), (held, tells & inside & (here <= tau) & (there > tau))):
                got[i] = got[i] | hit if i in got else hit
    lone = {i: one[i] & ~deny[i] & ~layers_.dilate(held[i], ALONE) for i in one}
    return (out, may, lone) if 0 < n < len(frames) - 1 else ({}, {}, lone)


def stuck(image: Tensor, frames: Tensor, tracks: list[Track], n: int, t: float, tau: float,
          moving: dict[int, Tensor], still: Callable[[int], tuple[Tensor, Tensor] | None] | None = None,
          read: dict[int, tuple] | None = None, may: dict[int, Tensor] | None = None, lone: bool = False,
          ends: bool = False) -> Tensor:
    """Output pixels (bool, H x W) held at their source place although the frames prove they move.

    The output at time `t` shows frame `n`'s own pixel there (within `tau`), the pixel follows a track (`moving`,
    from `follows`), and gliding with every track that may carry it (`may`, from `follows` with `readable`, else
    `moving`) would have moved it REACH px or more by `t` and changed it by over `2 tau`: flat paint that two
    tracks explain proves that it moves, not with which. Neither `made_up` (a source pixel held still is a source pixel) nor `dragged` (it does not
    move inside a source frame) sees these: a plane's soft edge left behind by the plane, backdrop held with a
    drawing. They show as a patch that judders beside paint that glides. With `still` (as in `made_up`), where frame
    `n`'s held layer lets at least PEEL through, the output and the frame are compared behind it: light that
    rightly stays over paint that moves is not paint held in place. Where it lets less through the pixel is
    judged as it is, so a piece of a plane wrongly held on that layer is still found. `read`, when given, maps a
    track's index to its matrix from frame `n` to `t` and frame `n` moved by it (behind the held layer with
    `still`), as `_readings` made them.

    With `lone`, `moving` is the proof of one neighbour (`_follows`; ep-a38's wagon: flat cloth in a travelling
    outline is told by the neighbour the outline crosses only), and a pixel counts where gliding with every moving
    track would move it REACH px or more inside frame `n` and change it by over NEAR: what follows a front's own
    track, or a border strip no frame of its drawing shows (`render.at`), is not held without proof.
    """
    def found(image: Tensor, src: Tensor, read: dict) -> Tensor:
        out = (image - src).abs().amax(0) <= tau
        claimed = torch.zeros_like(out)
        xs, ys = geometry.grid(_eye(src.device), tuple(src.shape[-2:]), src.device)
        for i, mask in moving.items():
            if i not in read:
                a = tracks[i].matrices[n] @ geometry.inv(tracks_.sample(tracks[i], t, ends))
                read = read | {i: (a, geometry.warp(src, a)[0])}
            a, moved = read[i][:2]
            sx, sy = geometry.grid(a, tuple(src.shape[-2:]), src.device)
            far = (sx - xs) ** 2 + (sy - ys) ** 2 >= REACH ** 2
            claimed |= mask
            if lone:
                out &= far & render.shows(a, tuple(src.shape[-2:]), src.device) & ((moved - src).abs().amax(0) > NEAR)
            else:
                out &= ~(mask if may is None else may[i]) | (far & ((moved - src).abs().amax(0) > 2 * tau))
        return out & claimed
    layer = still(n) if still else None
    src = _image(frames[n])
    if layer is None:
        return found(image, src, read or {})
    return torch.where(layer[1].amin(0) >= PEEL, found(_peel(image, layer)[0], _peel(src, layer)[0], read or {}),
                       found(image, src, {}))


def _holds(frames: Tensor, track: Track, n: int, tau: float, others: tuple[Track, ...] = ()) -> Tensor:
    """Frame `n`'s pixels (bool, H x W) proven to hold still on screen while `track` moves: `layers.evidence`'s front
    (what `cli.shares` reads), where the step of the track or of any of the `others` explains the pixel in no neighbour
    (3 x 3 interval test): a frame beside a pair on which the track is a few px off is shown on it by its other
    neighbour, and paint another track carries is neither held nor the track's (s1-day-pan's soft trees, proven held
    against her own track by chance). `frames` are uint16."""
    a, out = _image(frames[n]), layers_.evidence(frames, track, n, tau).front
    for m in (n - 1, n + 1):
        if 0 <= m < len(frames):
            for k in (track, *others):
                out &= geometry.interval_residual(a, _image(frames[m]), _step(k, m, n))[0] > tau
    return out


def carried(image: Tensor, frames: Tensor, track: Track, n: int, t: float, tau: float,
            proof: dict | None = None, others: tuple[Track, ...] = (), ends: bool = False) -> Tensor:
    """Output pixels (bool, H x W) shown moved though the frames prove they hold still on screen: the mirror of `stuck`.

    Frame `n`'s pixel holds while `track` and the moving `others` move (`_holds`), frame `n` covers the output pixel
    under the track moved to `t`, which brought what the output shows from CARRY px or more away, and the output lies
    over NEAR from frame `n`'s pixel there. A held drawing moved with the picture or with a moving layer: made up
    pixels, ghosts and the last guard cannot see it (a pixel moved by a track is that track's reading), nor can
    `stuck`, which counts the opposite error. `proof` keeps frame `n`'s proof for the next instant; it is made only
    where the track carries a pixel CARRY px or more.
    `frames` are uint16.
    """
    size, device = tuple(frames.shape[-2:]), frames.device
    a = track.matrices[n] @ geometry.inv(tracks_.sample(track, t, ends))
    (sx, sy), (xs, ys) = geometry.grid(a, size, device), geometry.grid(_eye(device), size, device)
    out = render.shows(a, size, device) & ((sx - xs) ** 2 + (sy - ys) ** 2 >= CARRY ** 2)
    if not out.any():
        return out
    proof = {} if proof is None else proof
    if n not in proof:
        proof.clear()
        proof[n] = _holds(frames, track, n, tau, others)
    return out & proof[n] & ((_image(image) - _image(frames[n])).abs().amax(0) > NEAR)


def _border(image: Tensor, tracks: list[Track], layer: Layer, n: int, t: float, readings: list[tuple]) -> Tensor:
    """Output pixels (bool, H x W) in the rows and columns that frame `n`'s front `layer`, on a moving track, brings in
    by `t` from outside frame `n`, that no reading of the other frame around `t` (`readings`) holds within NEAR: a
    drawing torn along the frame's edge. Where no frame of the drawing shows those rows the render keeps its own pixels
    there unmoved (`render.at`), and beside each redraw of s1-day-pan a band of 12 to 37 rows held across her while the
    rows under it moved. No neighbour of that drawing shows them either, so the torn patch cannot see it."""
    track = tracks[layer.track]
    out = ~render.shows(track.matrices[n] @ geometry.inv(tracks_.sample(track, t)), tuple(image.shape[-2:]), image.device)
    return out & (_nearest(image, [r for r in readings if r[3] != n])[0] > NEAR) if out.any() else out


def _held_back(image: Tensor, frames: Tensor, tracks: list[Track], layer: Layer, n: int, tau: float, read: dict,
               proof: dict) -> Tensor:
    """Output pixels (bool, H x W) of frame `n`'s front `layer` (letting under half through) shown as the frame has them
    where frame `n`'s own evidence moves them with the backdrop (`layers.evidence`: to a neighbour at least), and the
    backdrop's track moved to the output (`read`, as `_readings` keeps it) would change them over NEAR: paint that moves
    with the backdrop held with the drawings, a fault of the split. In Log Horizon 30865 it marks camouflaged creatures
    that ride the zoom (frame 30868), in Yani Neko 4092 a face that shakes with the wall (frame 4107), each held whole,
    which does not show at normal size; it does not mark the damage seen there (Log Horizon's refocused forest, whose
    pixels no neighbour proves moving; Yani Neko's specks along the hair a frame earlier, 0.46%). `proof` keeps frame
    `n`'s evidence. `frames` are uint16."""
    moving = [i for i, k in enumerate(tracks) if render.moves(k) and i != layer.track]
    if not moving:
        return torch.zeros(image.shape[-2:], dtype=torch.bool, device=image.device)
    i = max(moving, key=lambda i: tracks[i].support)
    if n not in proof:
        proof.clear()
        proof[n] = layers_.evidence(frames, tracks[i], n, tau, tracks[layer.track]).once
    src = _image(frames[n])
    return (proof[n] & (layer.transmission.amin(0) < 0.5) & ((image - src).abs().amax(0) <= tau)
            & ((read[i][1] - src).abs().amax(0) > NEAR))


def _lasting(peak: dict[int, int], n: int, lasting: int) -> int:
    """`lasting`, the largest patch that outputs of two source frames two or more apart both reach, once frame `n`'s
    outputs reach `peak[n]` (`peak`: the largest patch of each frame's outputs so far)."""
    return max([lasting] + [min(peak[n], v) for m, v in peak.items() if abs(m - n) >= 2])


def _patch(mask: Tensor) -> int:
    """The most pixels of `mask` in any WINDOW x WINDOW window."""
    return round(float(F.avg_pool2d(mask[None, None].float(), WINDOW, 1, WINDOW // 2).max()) * WINDOW * WINDOW)


def made_up(frames: Tensor, tracks: list[Track], at: Callable[[float], Tensor],
            classes: Callable[[float], Tensor] | None = None, instants: list[float] | None = None,
            out: Callable[[float, Tensor], object] | None = None,
            still: Callable[[int], tuple[Tensor, Tensor] | None] | None = None,
            stop: Callable[[dict], object] | None = None, front: Callable[[int], Layer] | None = None,
            warped: dict | None = None, hold: Callable[[float, dict | None], str | None] | None = None,
            taken_back: Callable[[int, int], str | None] | None = None, ends: bool = False,
            pins: Callable[[Tensor, int, float], dict] | None = None,
            repair: Callable[[Tensor, int, float, float], tuple[Tensor, dict]] | None = None) -> dict:
    """Output pixels that no source frame shows: the check that needs no ground truth.

    `at(t)` is the converter's output at time `t`; it is called once for every one of `instants`, in order. They are
    in source frames of the shot and may reach half a frame past either end (the instants whose nearest frame is in
    the shot); by default every output instant of a 24000/1001 shot at 60000/1001 (`render.times`).
    At an instant strictly between source frames, an output pixel is made up when neither frame that brackets `t`,
    read under any of the tracks moved to `t`, holds its value: within the range of the 3 x 3 around the read
    position or at the resampled value, widened by the shot's `noise`. `classes(t)` is an int map (H, W) indexing
    CLASSES (`layer_classes`).

    Returns shares in [0, 1] over the instants between frames: `made up`, `moved` (pixels over the threshold from
    both bracketing frames at the same place), per class when `classes` is given, `worst` (the instants with the
    most made up pixels), every instant in `frames`, and the controls: `whole t` (the same test at the whole
    instants, 0 when the output is the source there), `repetition` (plain repetition, 0 by construction) and
    `grey strip` (the strip class painted mid grey, near 1 when the test can see a hole there; None without classes).
    Also `dragged`, the share of the `judged` motions between consecutive outputs of one source frame that the next
    source frame does not continue (`dragged`), over every change of source frame (with `ends`, those whose three
    outputs start at or after the first knot of the moving track with the most support: before it the track holds, an
    output there is its frame unmoved, and the glide after it would read as taken back); and `blob`, the most made up
    pixels found in any WINDOW x WINDOW window of one instant: a share cannot see one ghost of a few hundred pixels
    in two million, and that is what the eye catches. `ghost` and `ghost blob` count the pixels that no reading of
    the output's own frame holds and that the other bracketing frame holds where it stands, and only there: that
    frame's drawing showing through, a second drawing in one output. `stuck` and `stuck blob` count, in what is
    written, the pixels held at their source place although the frames prove they move (`stuck`); `torn blob` those
    one neighbour proves to move with nothing near them proven to hold (`stuck` with `lone`): a tear; `torn twice` the
    largest such patch that two outputs within PERSIST source frames both reach, in each row up to its instant (one
    output's speck is not seen); `carried blob` those shown moved by the moving track with the most support though the
    frames prove they hold still (`carried`); `carried lasting` the largest such patch that outputs of two source frames
    two or more apart both reach, in each row up to its instant: one pair of frames cannot tell a held drawing from one
    redrawn where it stood. Neither carried patch is read past the shot's first or last frame, where that frame is on both
    sides of the instant (the track holds there, `tracks.sample`; when it went on at its last speed, Yani Neko
    6898-6906, a tilt of 67 px a frame, read 76 and 68 there on flat paint, 37 inside). With `front`, `border blob` counts the rows a front layer on a moving track brings in at the frame's edge where the other frame
    around the instant does not hold them (`_border`). With `front`, `held back` is the share of the frame
    that it holds with its drawings though its own evidence moves it with the backdrop (`_held_back`), and `held back
    twice` the largest share that two in-between outputs in a row both reach, in each row up to its instant.

    `out(t, image)`, when given, receives every output in order with its made up pixels and its ghosts replaced by
    what its nearest source frame has there: such a pixel keeps its source timing instead (a speck or a hairline
    becomes a pixel that steps as the source does, a ghost the drawing of its own frame). Where frame `n`'s `front`
    layer is on a moving track nothing holds still there, so such a pixel is frame `n` moved instead, by the moving
    track whose reading's range lies nearest it (`_glides`; its frame's pixel where none reads inside the frame): in
    place, the old pixels of a moving outline show as dots (ep-a457, s1-day-pan). A made up pixel within NEAR of a
    reading of its own frame, or of the other frame moved, is clamped to that reading's range instead where this fits
    the pixels around it better (`_guard`): the place moved, and its frame's pixel there would turn a faint halo into a
    dash. The other scores are those of the outputs as `at` made them; `stuck` is judged with every pixel the guard
    replaces at what replaced it, clamped or not: a clamp leaves a block held a few codes off held as seen.

    `still(n)`, when given, is frame `n`'s layer on a track that never moves, in front of everything else (its
    premultiplied colour and transmission; None when the frame has none): held particles, light. An output from
    frame `n` shows that layer unmoved over paint that moves, an honest mixture no source frame holds. So every
    comparison is made behind it: the output with frame `n`'s layer taken off against the bracketing frames with
    their own taken off, where at least PEEL of what lies behind shows through; the rest is the held layer's own
    and is not judged here.

    `stop(row)`, when given, ends the scoring after the first instant whose row it holds true for (a bound over the
    instants already crossed there): the scores are then those of the instants up to it.

    `front(n)`, when given, is frame `n`'s layer in front of the backdrop under held drawings. What the other frame
    holds read through that layer (where it lets under PEEL through) by a track that moves it is that frame's drawing
    carried along: a ghost where no reading of the output's own frame holds the pixel, never a range the guard brings a
    pixel to.

    `warped`, when given, is where `at` leaves the frame it moved by a track, as {(n, t, id(track)): image}
    (`render.at`): that reading is not made again.

    `ends` is the render's (`tracks.sample`: the track held at its end knots): every frame moved to `t` is read with
    it, and with it a change is not judged on three outputs that start before the first knot.

    `repair(image, n, t, tau)`, when given, can restore a stationary graphic before any check, including the
    comparison of three successive outputs. Its counts go in the row of the repaired picture.

    `pins(image, n, t)`, when given (`pinned.Reader`), adds its fields to the row of every output between source frames,
    the outputs past the shot's ends too (where `carried` is not read), on the image `carried` reads, as made before any
    hold: a part that stays in place on screen over a lasting run of frames, shown moved (`pinned blob` and the level
    free fields beside it); the scores then keep the largest `pinned blob` of the rows. Without it no row has those
    fields and nothing of them is read.

    `hold(t, row)`, when given, is the gate of each output: asked once its row is made (None at a whole instant, which
    gets no row), as if the output were shown, it gives why the output is held, or None. A held output is written as
    its nearest source frame, unmoved (the frame a viewer sees at the nearest whole instant, as the shot's ends are
    under a track that holds there), and it is left out of every score: its row goes to `held rows` (with its `why`),
    not to `frames`, and the running values of the rows after it (`torn twice`, `carried lasting`) read only the
    outputs shown. `taken_back(taken, judged)`, given with `hold`, rules on each change of source frame alone: the motions
    `dragged` judges there and those taken back (read on the outputs as moved, held or not, so a hold hides no
    change); when it gives a reason the change from frame m to m + 1 is taken back, and every output strictly between
    whole instants whose nearest frame is m or m + 1 is held for it: the glide inside frame m that the next frame
    takes back, and the outputs of the frame it snaps to, so the picture steps from m to m + 1 as the source does.
    Outputs are written a source frame late for it (frame m's once the first output of m + 1 is judged). With `hold`,
    `stop` is asked on each row before the hold: an output whose row it holds true for is written as made and ends
    the scoring, as without `hold`. `held` lists the instants held, `held why` their reasons, `changes` every change judged
    ([m, judged, taken back]); `dragged` and `judged` are those of every change, as converted. A hold changes what is
    written, not what is read: every change is judged on the outputs as moved, and `as moved` gives the shares `made
    up` and `moved` over every row, held or shown (`made up` and `moved` themselves are those of the outputs shown).
    """
    tau = noise(frames, tracks)
    count = len(frames)
    rows, whole, last, drag, moving, kept, proof, peak, lasting = [], [], [], [0, 0], (None, {}), {}, {}, {}, 0
    tears, twice, back, kept_back = [], 0, {}, [0.0, 0.0]
    lead = max((k for k in tracks if render.moves(k)), key=lambda k: k.support, default=None)
    # with `ends`, before the lead's first knot the track holds there (`tracks.sample`): an output there is its frame
    # unmoved, and a triple that starts on one reads the glide that follows as taken back (wistoria 33963: 85 of 94 at
    # its first change; 22 first changes of the 283 attempts of runs 1898 to 1904 read so only because of the hold)
    begins = float(tracks_.knots(lead)[0][0]) if lead is not None and ends else -math.inf
    u16 = frames if frames.dtype == torch.uint16 else to_u16(frames)
    holds, reasons, aside, changes, pending, shown, taken, marked, stamps = [], [], [], [], [], [], None, set(), []

    def behind(image: Tensor, n: int) -> tuple[Tensor, Tensor]:
        return _peel(image, still(n) if still else None)

    def running(t: float, n: int, tear: int, blob: int) -> tuple:
        """`tears`, `twice`, `peak`, `lasting` once the output at `t` of frame `n` is shown, the state left as it is."""
        crossed = [(s, v) for s, v in tears if t - s <= PERSIST]
        mark = dict(peak)
        mark[n] = max(mark.get(n, 0), blob)
        return crossed + [(t, tear)], max([twice] + [min(tear, v) for _, v in crossed]), mark, _lasting(mark, n, lasting)

    def flush() -> None:
        for t, n, written, row in pending:
            if t in marked:
                if out is not None:
                    out(t, _image(frames[n]))
                continue
            if out is not None:
                out(t, written)
            if row is not None:
                rows.append(row)
        pending.clear()

    def unshow(gone: set) -> None:
        """Outputs held after their running values were counted (a change taken back): the state read again."""
        nonlocal tears, twice, peak, lasting
        shown[:] = [x for x in shown if x[0] not in gone]
        tears, twice, peak, lasting = [], 0, {}, 0
        for t, n, tear, blob in shown:
            tears, twice, peak, lasting = running(t, n, tear, blob)

    def put(t: float, why: str, row: dict | None) -> None:
        holds.append(t)
        reasons.append(why)
        marked.add(t)
        if row is not None:
            aside.append(row | {'why': why})
    for t in render.times(count) if instants is None else instants:
        image = _image(at(t))
        nearest = render.nearest(t, count)
        local = None
        if repair is not None and t != math.floor(t):
            image, local = repair(image, nearest, t, tau)
        last, stamps = (last + [(nearest, image)])[-3:], (stamps + [t])[-3:]
        if len(last) == 3 and last[0][0] == last[1][0] != last[2][0] and stamps[0] >= begins:
            here = dragged(*(x for _, x in last), tau)
            drag = [a + b for a, b in zip(drag, here)]
            if hold is not None and here[1]:
                changes.append([last[1][0], here[1], here[0]])
            if hold is not None and taken_back is not None:
                taken = (last[1][0], why) if (why := taken_back(*here)) else None
                if taken:
                    gone = {u for u, n, _, row in pending if n == taken[0] and row is not None and u not in marked}
                    for u, n, _, row in pending:
                        if u in gone:
                            put(u, why, row)
                    if gone:
                        unshow(gone)
        if hold is not None and pending and pending[-1][1] != nearest:
            flush()
        readings = _readings(frames, tracks, t, tau, still, kept, front, warped, ends)
        under, shows = behind(image, nearest)
        memo = {}
        bad = _unexplained(under, readings, memo) & shows
        ghost = _ghost(under, readings, nearest, memo) & shows
        pin = _image(frames[nearest])
        if front is not None and render.moves(tracks[front(nearest).track]):
            pin = _glides(under, [r for i, r in kept[nearest][3].items() if render.moves(tracks[i])], pin, memo)
        held = torch.where((bad | ghost)[None], pin, image)
        placed = [r for r in readings if r[3] == nearest] + _carried(readings, nearest, False)
        written = _guard(image, under, bad, held, placed, still(nearest) if still else None, memo)
        if t == math.floor(t):
            if hold is not None and (why := hold(t, None)):
                put(t, why, None)
                pending.append((t, nearest, written, None))
                continue
            if hold is not None:
                pending.append((t, nearest, written, None))
            elif out is not None:
                out(t, written)
            whole.append(_share(bad))
            continue
        n, m = _brackets(t, count)
        a, b = _image(frames[n]), _image(frames[m])
        apart = ((image - a).abs().amax(0) > tau) & ((image - b).abs().amax(0) > tau)
        if moving[0] != nearest:
            moving = (nearest, *_follows(frames, tracks, nearest, tau))
        fixed = stuck(held, frames, tracks, nearest, t, tau, moving[1], still, kept[nearest][3], moving[2], ends=ends)
        torn = stuck(held, frames, tracks, nearest, t, tau, moving[3], still, kept[nearest][3], lone=True, ends=ends)
        edge = _border(held, tracks, front(nearest), nearest, t, readings) if front else torch.zeros_like(torn)
        stilled = (_share(_held_back(held, u16, tracks, front(nearest), nearest, tau, kept[nearest][3], back))
                   if front else 0.0)
        others = tuple(k for k in tracks if k is not lead and render.moves(k))
        inside = lead and 0 < t < count - 1
        drawn = carried(held, u16, lead, nearest, t, tau, proof, others, ends) if inside else torch.zeros_like(torn)
        under, shows = behind(a, n)
        blob, tear = _patch(drawn), _patch(torn)
        state = running(t, nearest, tear, blob)
        row = {'t': t, 'made up': _share(bad), 'moved': _share(apart),
               'repetition': _share(_unexplained(under, readings) & shows), 'blob': _patch(bad),
               'ghost': _share(ghost), 'ghost blob': _patch(ghost), 'stuck': _share(fixed), 'stuck blob': _patch(fixed),
               'torn blob': tear, 'torn twice': state[1], 'carried blob': blob, 'carried lasting': state[3],
               'border blob': _patch(edge), 'held back': stilled,
               'held back twice': max(kept_back[0], min(stilled, kept_back[1]))}
        if pins is not None:
            row |= pins(held, nearest, t)
        if local:
            row |= local
        if classes is not None:
            labels = classes(t)
            strip = labels == CLASSES.index('strip')
            grey = _unexplained(torch.where(strip[None], GREY, image), readings) & strip
            row |= {name: [int((bad & (labels == k)).sum()), int((labels == k).sum())] for k, name in enumerate(CLASSES)}
            row['grey strip'] = [int(grey.sum()), int(strip.sum())]
        if hold is not None:
            pending.append((t, nearest, written, row))
            if stop and stop(row):
                # a check that refuses the shot reads the output before any hold: it is written and the attempt ends
                tears, twice, peak, lasting = state
                break
            why = hold(t, row) or (taken[1] if taken and nearest in (taken[0], taken[0] + 1) else None)
            if why:
                put(t, why, row)
                continue
        elif out is not None:
            out(t, written)
        tears, twice, peak, lasting = state
        shown.append((t, nearest, tear, blob))
        kept_back = [row['held back twice'], stilled]
        if hold is None:
            rows.append(row)
            if stop and stop(row):
                break
    flush()
    mean = lambda key: sum(r[key] for r in rows) / max(len(rows), 1)
    scores = {
        'noise': tau * 255, 'made up': mean('made up'), 'moved': mean('moved'),
        'dragged': drag[0] / max(drag[1], 1), 'judged': drag[1], 'blob': max((r['blob'] for r in rows), default=0),
        'ghost': mean('ghost'), 'ghost blob': max((r['ghost blob'] for r in rows), default=0),
        'stuck': mean('stuck'), 'stuck blob': max((r['stuck blob'] for r in rows), default=0),
        'torn blob': max((r['torn blob'] for r in rows), default=0), 'torn twice': twice,
        'carried blob': max((r['carried blob'] for r in rows), default=0), 'carried lasting': lasting,
        'border blob': max((r['border blob'] for r in rows), default=0),
        'held back': max((r['held back'] for r in rows), default=0.0), 'held back twice': kept_back[0],
        'worst': [r['t'] for r in sorted(rows, key=lambda r: -r['made up'])[:WORST]],
        'controls': {'whole t': sum(whole) / max(len(whole), 1), 'repetition': mean('repetition'),
                     'grey strip': _pooled(rows, 'grey strip') if classes is not None else None},
    }
    if pins is not None:
        scores['pinned blob'] = max((r['pinned blob'] for r in rows), default=0)
    if classes is not None:
        scores['classes'] = {name: _pooled(rows, name) for name in CLASSES}
    if hold is not None:
        order = sorted(range(len(holds)), key=holds.__getitem__)
        holds, reasons = [holds[i] for i in order], [reasons[i] for i in order]
        every = rows + aside
        scores |= {'held why': reasons, 'held rows': sorted(aside, key=lambda r: r['t']), 'changes': changes,
                   'as moved': {key: sum(r[key] for r in every) / max(len(every), 1) for key in ('made up', 'moved')}
                   | {'rows': len(every)}}
    return scores | {'held': holds, 'frames': rows}


def layer_classes(count: int, tracks: list[Track], layers: Callable[[int], list[Layer]]) -> Callable[[float], Tensor]:
    """The class map of a layered render at time `t`: an int map (H, W) indexing CLASSES, from frame `n =
    render.nearest(t, count)`'s front (its last layer, where the mean transmission is under 0.5) moved to `t`.

    `strip`: what the front covered in frame `n` at the back layer's position and no longer covers at `t`, the
    part the render had to complete. `edge`: within BAND px of the front's edge at `t`. Then `front` and `back`.
    """
    def classes(t: float) -> Tensor:
        n = render.nearest(t, count)
        frame = layers(n)
        front = (frame[-1].transmission.mean(0) < 0.5)[None].float()

        def moved(layer: Layer) -> Tensor:
            track = tracks[layer.track]
            a = track.matrices[n] @ geometry.inv(tracks_.sample(track, t))
            return geometry.sample(front, a, mode='nearest')[0][0] > 0.5

        now, covered = moved(frame[-1]), moved(frame[0])
        labels = torch.where(now, CLASSES.index('front'), CLASSES.index('back'))
        labels[layers_.dilate(now, BAND) & layers_.dilate(~now, BAND)] = CLASSES.index('edge')
        labels[covered & ~now] = CLASSES.index('strip')
        return labels
    return classes


def flips(frames: Tensor, tracks: list[Track], layers: Callable[[int], list[Layer]]) -> dict:
    """Layer labels that change where the content provably held on screen: crawling lines, a front that flickers.

    Held between frames `n` and `n + 1`: the pair matches under the identity and decisively not under any moving
    track. Such a pixel flips when its front or back label (front where the last layer's mean transmission is
    under 0.5) differs between `layers(n)` and `layers(n + 1)`, or that transmission differs by more than FLIP in a
    channel. Near 0 for layers that do not crawl. `control` is the share the front of `n + 1` shrunk by CRAWL px
    would flip, a crawl the score must see. Returns shares of the held pixels, per pair and over the shot.
    """
    tau = noise(frames, tracks)
    rows = []
    for n in range(len(frames) - 1):
        _, still = _holding(frames, tracks, n, n + 1, tau)
        t0, t1 = layers(n)[-1].transmission, layers(n + 1)[-1].transmission
        f0, f1 = t0.mean(0) < 0.5, t1.mean(0) < 0.5
        flip = (f0 != f1) | ((t0 - t1).abs().amax(0) > FLIP)
        crawl = f0 != (f1 & ~layers_.dilate(~f1, CRAWL))
        rows.append({'pair': n, 'held': int(still.sum()), 'flips': int((flip & still).sum()),
                     'control': int((crawl & still).sum())})
    total = max(sum(r['held'] for r in rows), 1)
    ranked = sorted(rows, key=lambda r: -r['flips'] / max(r['held'], 1))
    return {'noise': tau * 255, 'flips': sum(r['flips'] for r in rows) / total,
            'control': sum(r['control'] for r in rows) / total, 'held': total / (len(rows) * frames[0, 0].numel()),
            'worst': [r['pair'] for r in ranked[:WORST]], 'pairs': rows}


def steps(tracks: list[Track]) -> list[tuple[int, int, float]]:
    """The held pair steps `(n, m, t)`: frame `n` rendered at time `t` predicts frame `m`.

    From hold to hold of the moving track with the most support: the centre frame of one hold rendered at the centre
    time of the next, against that hold's centre frame (on ones `n, n + 1, n + 1`). Every pair when nothing moves.
    """
    moving = [t for t in tracks if render.moves(t)]
    if not moving:
        return [(n, n + 1, float(n + 1)) for n in range(len(tracks[0].matrices) - 1)]
    centres = [((a + b) // 2, (a + b) / 2) for a, b in tracks_.runs(max(moving, key=lambda t: t.support))]
    return [(n, m, t) for (n, _), (m, t) in zip(centres, centres[1:])]


def _spread(items: list, count: int | None) -> list:
    if count is None or len(items) <= count:
        return items
    return [items[int((i + 0.5) * len(items) / count)] for i in range(count)]


def held_pairs(frames: Tensor, tracks: list[Track], predict: Predict, causal: bool = False,
               sample: int | None = None) -> dict:
    """Held pair prediction: `predict(past, n, t)`, frame `n` rendered at time `t` from `past = frames[:n + 1]` (it
    never sees the frame it predicts), against frame `m`, for every step of `steps(tracks)`.

    Judged only where frame `m` holds what frame `n` shows under one of the tracks, with the shot's noise threshold,
    and only on steps where every track sits at `t` on its measured matrix of frame `m`; the others are listed as
    `moved`. A step is `held` when its drawings held (most of the pixels no moving track explains are explained by
    the identity, or the shot has under IDENTITY of the frame holding still, where every step counts), else
    `redraw`. `sample` scores that many steps spread over the shot instead of all of them (a causal predictor that
    builds its model from `past` for every step is slow; use at least SAMPLE). `causal` says the predictor's model
    was built from `past` alone; without it the result is labelled an upper bound.
    """
    tau = noise(frames, tracks)
    one = still_share(tracks) < IDENTITY
    todo = [s for s in steps(tracks) if _on(tracks, s[2], s[1])]
    moved = [s[0] for s in steps(tracks) if not _on(tracks, s[2], s[1])]
    out = {'held': [], 'redraw': []}
    for n, m, t in _spread(todo, sample):
        mask = held(frames[m], frames[n], tracks, n, m, tau)
        told, still = _holding(frames, tracks, n, m, tau)
        share = None if one or _share(told) < TOLD else int(still.sum()) / int(told.sum())
        row = error(predict(frames[:n + 1], n, t), frames[m], mask) | {
            'pair': n, 'target': m, 't': t, 'judged': _share(mask), 'held share': share}
        out['held' if share is None or share >= HELD else 'redraw'].append(row)
    scored = out['held'] + out['redraw']
    return {'kind': 'causal' if causal else 'upper bound: the model read every frame', 'noise': tau * 255,
            'judged': sum(s['judged'] for s in scored) / max(len(scored), 1), 'moved': moved,
            'held': _summary(out['held'], 'pair'), 'redraw': _summary(out['redraw'], 'pair')}


def identity(frames: Tensor, tracks: list[Track], at: Callable[[float], Tensor]) -> dict:
    """The output at each whole time `t = n` (`at(t)`) against source frame `n`.

    Judged on the frames where every track sits on its measured matrix; the others (inside the holds of a stepped
    track, which the render moves on purpose) are listed as `moved`.
    """
    scores, moved = [], []
    for n in range(len(frames)):
        if _on(tracks, n, n):
            scores.append(error(at(float(n)), frames[n]) | {'frame': n})
        else:
            moved.append(n)
    return _summary(scores, 'frame') | {'moved': moved}


def dropped(frames: Tensor, estimate: Callable[[Tensor], list[Track]],
            convert_at: Callable[[Tensor, list[Track], float], Tensor]) -> dict:
    """The dropped frame holdout, which scores the track interpolation.

    Tracks are estimated on the even frames only, and `convert_at(even frames, their tracks, t)` renders each odd
    frame at its instant `t = j + 0.5` in even frame units. It is compared with the odd frame where that frame holds
    what the even frame before it shows, judged as in `held_pairs` with tracks estimated on all frames, and odd
    frames where those tracks are off their measured matrices are listed as `moved`.
    """
    full = estimate(frames)
    even = frames[0::2]
    tracks = estimate(even)
    tau = noise(frames, full)
    count = (len(frames) - 1) // 2
    scores, moved = [], []
    for j in range(count):
        if not _on(full, 2 * j + 1, 2 * j + 1):
            moved.append(2 * j + 1)
            continue
        mask = held(frames[2 * j + 1], frames[2 * j], full, 2 * j, 2 * j + 1, tau)
        predicted = convert_at(even, tracks, j + 0.5)
        scores.append(error(predicted, frames[2 * j + 1], mask) | {'frame': 2 * j + 1, 'judged': _share(mask)})
    out = _summary(scores, 'frame')
    return out | {'noise': tau * 255, 'judged': sum(s['judged'] for s in scores) / max(count, 1), 'moved': moved}
