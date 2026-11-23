"""Plates: what a track shows when nothing covers it. See DESIGN.md, section 4.2."""

from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import Tensor

from . import geometry
from .model import Track

ROWS = 120


class Plate(NamedTuple):
    """A track's still image on a pixel grid in track coordinates.

    Plate pixel `(i, j)` sits at track coordinates `(j + origin[0], i + origin[1])`. `known` (H, W) is False
    where no frame ever showed the point; there `colour` repeats the nearest known pixel, so a fill is the
    same in every frame.
    """
    colour: Tensor
    known: Tensor
    origin: tuple[float, float]


def extent(track: Track) -> tuple[tuple[float, float], tuple[int, int]]:
    """The origin and (H, W) of the grid that covers everything the track's frames show."""
    corners = geometry.corners(track.size, track.matrices.device)
    seen = torch.stack([geometry.apply(geometry.inv(m), corners) for m in track.matrices])
    lo = torch.floor(seen.amin((0, 1)))
    hi = torch.ceil(seen.amax((0, 1)))
    return (float(lo[0]), float(lo[1])), (int(hi[1] - lo[1]) + 1, int(hi[0] - lo[0]) + 1)


def onto(origin: tuple[float, float], matrix: Tensor) -> Tensor:
    """The warp matrix that reads a frame onto the plate grid: plate pixel to screen position under `matrix`."""
    return matrix @ geometry.translation(*origin, device=matrix.device)


def off(origin: tuple[float, float], matrix: Tensor) -> Tensor:
    """The warp matrix that reads the plate onto a screen: screen pixel to plate pixel under `matrix`."""
    return geometry.translation(-origin[0], -origin[1], device=matrix.device) @ geometry.inv(matrix)


def build(track: Track, image: Callable[[int], Tensor], mask: Callable[[int], Tensor]) -> Plate:
    """The median over time of what the frames show of the track.

    `image(n)` returns frame `n` as float (3, H, W) and `mask(n)` a bool mask (H, W) of the pixels to use, which
    should leave out everything that might lie in front of the track (a mask is asked once, an image once per
    `ROWS` rows of the plate). A frame gives a plate pixel only where the whole resampling kernel reads pixels it
    may use, so nothing masked out bleeds in; a sample whose kernel reaches past the frame's edge (where the edge
    is repeated) is used only where no frame shows the point otherwise. Points nothing showed are filled from the
    nearest known plate pixel.
    """
    origin, (hp, wp) = extent(track)
    count = len(track.matrices)
    device = track.matrices.device
    colour = torch.zeros(3, hp, wp, device=device)
    known = torch.zeros(hp, wp, dtype=torch.bool, device=device)
    clear, lobes = [], geometry.LOBES
    for n in range(count):
        used = mask(n)[None, None].float()
        clear.append([-F.max_pool2d(-F.pad(used, (lobes,) * 4, value=edge), 2 * lobes + 1, 1)[0] > 0.5
                      for edge in (0.0, 1.0)])
    starts = range(0, hp, ROWS)
    ms = torch.stack([onto((origin[0], origin[1] + r0), m) for r0 in starts for m in track.matrices])
    rs = (ms / ms[:, 2:, 2:]).cpu()
    for w, r0 in enumerate(starts):
        rows = min(ROWS, hp - r0)
        stacks = torch.full((2, count, 3, rows, wp), torch.nan, device=device)
        for n in range(count):
            m = ms[w * count + n]
            moved, inside = geometry.warp(image(n), m, (rows, wp), rs[w * count + n])
            for k in range(2):
                use, _ = geometry.sample(clear[n][k].float(), m, (rows, wp), 'nearest')
                stacks[k, n] = torch.where((inside & (use[0] > 0.5))[None], moved, stacks[k, n])
        best, rest = (x.nanmedian(0).values for x in stacks)
        colour[:, r0:r0 + rows] = torch.where(best.isnan(), rest, best)
        known[r0:r0 + rows] = ~stacks[1, :, 0].isnan().all(0)
        del stacks
    if not known.all() and known.any():
        index = ndimage.distance_transform_edt(~known.cpu().numpy(), return_distances=False, return_indices=True)
        iy, ix = (geometry.up(torch.from_numpy(np.ascontiguousarray(i)), device) for i in index)
        colour = colour.nan_to_num(0.0)[:, iy, ix]
    return Plate(colour.nan_to_num(0.0), known, origin)


def view(plate: Plate, matrix: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """The plate as a screen of `size` shows it when the track is at `matrix`, and where it is known."""
    return geometry.warp(plate.colour, off(plate.origin, matrix), size)[0], known(plate, matrix, size)


def known(plate: Plate, matrix: Tensor, size: tuple[int, int]) -> Tensor:
    """Where `view` knows the plate, without its colour."""
    seen, inside = geometry.sample(plate.known[None].float(), off(plate.origin, matrix), size, 'nearest')
    return inside & (seen[0] > 0.5)
