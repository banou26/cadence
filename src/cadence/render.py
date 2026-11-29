"""Output frames from source frames, tracks and layers. See DESIGN.md, section 4.4."""

import math
from fractions import Fraction
from typing import Callable, Iterator

import torch
import torch.nn.functional as F
from torch import Tensor

from . import geometry
from . import tracks as tracks_
from .io import FPS_IN, FPS_OUT, to_float, to_u16
from .model import Layer, Track

Layers = Callable[[int], list[Layer]]
FAR = 12
OFF = 24 / 255
DRAWN = 0.02
CLEAR = 0.05
RING = 8
OTHER = 0.2
LEVEL = 4 / 255


def times(count: int, fps_in: Fraction = FPS_IN, fps_out: Fraction = FPS_OUT) -> list[float]:
    """Every output time `k * fps_in / fps_out` (in source frames) below `count`, computed exactly before the float."""
    step = Fraction(fps_in) / Fraction(fps_out)
    return [float(k * step) for k in range(math.ceil(count / step))]


def nearest(t: float, count: int) -> int:
    """The source frame shown at time `t`: frame `n` is shown on `[n - 0.5, n + 0.5)`, the last one past the end."""
    return min(count - 1, math.floor(t + 0.5))


def moves(track: Track) -> bool:
    """Whether the track's matrices change at all over the shot."""
    return len(tracks_.runs(track)) > 1


def _image(x: Tensor) -> Tensor:
    return x if x.is_floating_point() else to_float(x)


def shows(a: Tensor, size: tuple[int, int], device) -> Tensor:
    """Bool (H, W): the output pixels whose source position under `a` lies within the source's outer pixel centres.

    Stricter than `geometry.warp`'s mask: past the outer centres a warp only extrapolates the edge, so the render
    takes such a pixel from a frame that shows it inside.
    """
    sx, sy = geometry.grid(a, size, device)
    h, w = size
    e = 1e-6
    return (sx >= -e) & (sx <= w - 1 + e) & (sy >= -e) & (sy <= h - 1 + e)


def _drawn(frames: Tensor, track: Track, n: int, m: int, judged: Tensor) -> bool:
    """Whether frame `m` shows frame `n`'s drawing: at most DRAWN of `judged` lies over OFF outside frame `m`'s 3 x 3
    under `track` (s1-day-pan's figure: 6 to 30% where it is redrawn on threes, under 0.1% where it holds)."""
    off, inside = geometry.interval_residual(_image(frames[n]), _image(frames[m]),
                                             track.matrices[m] @ geometry.inv(track.matrices[n]))
    return int((judged & inside & (off > OFF)).sum()) <= DRAWN * int((judged & inside).sum())


def _fill(image: Tensor, missing: Tensor, source: Callable[[int], Tensor], count: int, track: Track, n: int,
          t: float, same: Callable[[int], bool] | None = None) -> tuple[Tensor, Tensor]:
    """`image` with its `missing` pixels taken from the other frames that show those points of the track, nearest
    to `t` first, and what is still missing. Frames over FAR from `t` are not tried: they could add a border row
    at most, at the price of every frame's layers. A frame for which `same` is false gives nothing."""
    back = geometry.inv(tracks_.sample(track, t))
    size, fresh = tuple(image.shape[-2:]), False
    for m in sorted(range(count), key=lambda m: (abs(m - t), m)):
        if not missing.any() or abs(m - t) > FAR:
            break
        if m == n:
            continue
        a = track.matrices[m] @ back
        shown = shows(a, size, image.device)
        take = missing & shown
        box = _box(take)
        if box is None or (same and not same(m)):
            continue
        r0, r1, c0, c1 = box
        if not fresh:
            image, fresh = image.clone(), True
        image[..., r0:r1, c0:c1] = torch.where(take[r0:r1, c0:c1], geometry.warp_box(source(m), a, box),
                                               image[..., r0:r1, c0:c1])
        missing = missing & ~shown
    return image, missing


def _box(mask: Tensor) -> tuple[int, int, int, int] | None:
    """The rows and columns (r0, r1, c0, c1, ends exclusive) that hold every pixel of `mask`, None when it is empty,
    in one read."""
    h, w = mask.shape
    rows, cols = mask.any(1), mask.any(0)
    ir, ic = torch.arange(h, device=mask.device), torch.arange(w, device=mask.device)
    r0, r1, c0, c1 = torch.stack([torch.where(rows, ir, h).min(), torch.where(rows, ir, -1).max(),
                                  torch.where(cols, ic, w).min(), torch.where(cols, ic, -1).max()]).tolist()
    return None if r1 < 0 else (r0, r1 + 1, c0, c1 + 1)


def _single(frames: Tensor, track: Track, n: int, t: float, warped: dict | None = None) -> Tensor:
    back, here = geometry.inv(tracks_.sample(track, t)), _image(frames[n])
    a = track.matrices[n] @ back
    image, _ = geometry.warp(here, a)
    if warped is not None:
        warped.clear()
        warped[n, t, id(track)] = image
    size = tuple(image.shape[-2:])
    (h, w), (sx, sy) = size, geometry.grid(a, size, image.device)
    past = torch.stack([-sx, sx - (w - 1), -sy, sy - (h - 1)])
    side, residuals, refused = torch.where(past.amax(0) > 1e-6, past.argmax(0), -1), {}, set()

    def agrees(m: int, ring: tuple) -> bool:
        if m not in residuals:
            there = _image(frames[m])[None]
            pooled = torch.cat([-F.max_pool2d(-there, 3, 1, 1)[0], F.max_pool2d(there, 3, 1, 1)[0]])
            bounds, inside = geometry.sample(pooled, track.matrices[m] @ geometry.inv(track.matrices[n]))
            above, below = (here - bounds[3:]).clamp(min=0), (bounds[:3] - here).clamp(min=0)
            residuals[m] = (above + below).amax(0), inside, (above - below).mean(0)
        off, inside, lift = (x[ring] for x in residuals[m])
        count = int(inside.sum())
        if int((inside & (off > OFF)).sum()) > OTHER * count or abs(float(lift[inside].sum())) > LEVEL * count:
            refused.add(m)
            return False
        return True

    missing = torch.zeros(size, dtype=torch.bool, device=image.device)
    for i, ring in enumerate(((slice(None), slice(0, RING)), (slice(None), slice(w - RING, w)), (slice(0, RING),),
                              (slice(h - RING, h),))):
        image, left = _fill(image, side == i, lambda m: _image(frames[m]), len(frames), track, n, t,
                            lambda m: agrees(m, ring))
        missing |= left
    for m in refused:
        missing &= ~shows(track.matrices[m] @ back, size, image.device)
    return torch.where(missing, here, image)


def single(frames: Tensor, track: Track, t: float) -> Tensor:
    """The shot moved as one image by its only moving track, at time `t` (float, 3 x H x W).

    Frame `n = nearest(t)` is read at `M(n) M(t)^-1 x`. Output pixels it does not show come from the other frames
    that show that point of the track, nearest to `t` first in either direction, each only past an edge of frame `n`
    where it shows the same picture: over OTHER of frame `n`'s RING outer pixels along that edge over OFF outside its
    3 x 3, or those pixels over LEVEL above or below its 3 x 3 on average, make it another picture (lightning on and
    off, a dissolve, a figure redrawn there: Wistoria 826, Log Horizon 490). A pixel only other pictures show holds
    the moved frame's edge (the warp repeats it outward; frame `n`'s own pixel there would show its strip twice);
    where no frame shows it the pixel keeps what frame `n` has there (a strip at the border that steps as the source
    does). On a track that moves every frame the result at a whole `t` is the source frame.
    """
    return _single(frames, track, nearest(t, len(frames)), t)


def _stacked(layer: Layer) -> Tensor:
    return torch.cat([layer.colour, layer.transmission])


def _moved_layer(layer: Layer, tracks: list[Track], n: int, t: float,
                 back: bool = False) -> tuple[Tensor, Tensor | None, Tensor]:
    """The layer moved to `t`; a `back` layer without its transmission, which nothing behind it reads."""
    track = tracks[layer.track]
    a = track.matrices[n] @ geometry.inv(tracks_.sample(track, t))
    moved, _ = geometry.warp(layer.colour if back else _stacked(layer), a)
    return moved[:3], None if back else moved[3:].clamp(0, 1), shows(a, tuple(moved.shape[-2:]), moved.device)


def _over(parts: list[tuple[Tensor, Tensor, Tensor]]) -> Tensor:
    image = parts[0][0]
    for colour, transmission, _ in parts[1:]:
        image = colour + transmission * image
    return image


def composite(layers: list[Layer], tracks: list[Track], n: int, t: float) -> tuple[Tensor, Tensor]:
    """Frame `n`'s layers (back to front), each moved by its own track to time `t`, composited.

    Premultiplied colour and transmission are warped together; transmission is clamped to [0, 1] after the warp.
    Returns the image (3, H, W) and a bool mask (H, W) of the pixels where the back layer had no source in frame
    `n`, its position outside the outer pixel centres (there it repeats its edge until a later stage fills it). At
    `t` where every track is at its measured matrix the result is the recomposed frame.
    """
    parts = [_moved_layer(layer, tracks, n, t) for layer in layers]
    return _over(parts), ~parts[0][2]


def dominant(tracks: list[Track]) -> Track | None:
    """The track with the largest support (a moving one on a tie), or None when that track does not move."""
    if not tracks:
        return None
    best = max(tracks, key=lambda track: (track.support, moves(track)))
    return best if moves(best) else None


def at(frames: Tensor, tracks: list[Track], n: int, t: float, layers: Layers | None = None,
       warped: dict | None = None) -> Tensor:
    """The output image at time `t` built from source frame `n` (float in [0, 1], 3 x H x W), as `convert` makes it
    before rounding.

    Without layers the frame moves with the dominant track as in `single`, or stays as it is when that track does
    not move. With layers (a function from a frame index to its layers, one per track in a fixed order) each layer
    moves with its own track, and its pixels that frame `n` does not show come from the same track's layers of the
    nearest frames that show them, the front one's (the last) only from frames of its drawing (`_drawn`, where it
    lets under CLEAR through): a figure redrawn on threes is never completed with another drawing. Where no frame
    shows a layer in front, it keeps its own pixels of frame `n` there, unmoved, over the layers behind; where none
    shows the back layer, the pixel keeps what frame `n` has there. Only the frames in `frames` are read, so a caller
    can withhold those after `n`. `warped`, when given, is left holding, without layers, frame `n` moved by its track
    as {(n, t, id(track)): image} before any border is filled, and nothing an earlier call put there.
    """
    if layers is None:
        track = dominant(tracks)
        return (_image(frames[n]) if track is None else _single(frames, track, n, t, warped)).clamp(0, 1)
    parts, unseen, own = [], None, layers(n)
    for i, layer in enumerate(own):
        colour, transmission, shown = _moved_layer(layer, tracks, n, t, i == 0)
        missing, track, alone = ~shown, tracks[layer.track], layer.transmission.amax(0) < CLEAR
        if not i and missing.any():
            colour, missing = _fill(colour, missing, lambda m: layers(m)[0].colour, len(frames), track, n, t)
        elif i and missing.any():
            same = (lambda m: _drawn(frames, track, n, m, alone)) if i == len(own) - 1 else None
            both, missing = _fill(torch.cat([colour, transmission]), missing, lambda m: _stacked(layers(m)[i]),
                                  len(frames), track, n, t, same)
            both = torch.where(missing, _stacked(layer), both)
            colour, transmission = both[:3], both[3:].clamp(0, 1)
        unseen = missing if i == 0 else unseen
        parts.append((colour, transmission, shown))
    return torch.where(unseen, _image(frames[n]), _over(parts)).clamp(0, 1)


def convert(frames: Tensor, tracks: list[Track], layers: Layers | None = None,
            fps_out: Fraction = FPS_OUT) -> Iterator[Tensor]:
    """The converted shot at `fps_out`, one `uint16` frame (3, H, W) per output time, from `n = nearest(t)`.

    With no moving track it repeats the source frames exactly.
    """
    for t in times(len(frames), FPS_IN, fps_out):
        yield to_u16(at(frames, tracks, nearest(t, len(frames)), t, layers))
