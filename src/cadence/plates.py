"""Plates: what a track shows when nothing covers it. See DESIGN.md, section 4.2."""

from typing import Callable, NamedTuple

import numpy as np
import torch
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
    h, w = track.size
    corners = torch.tensor([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=torch.float64, device=track.matrices.device)
    seen = torch.stack([geometry.apply(torch.linalg.inv(m), corners) for m in track.matrices])
    lo = torch.floor(seen.amin((0, 1)))
    hi = torch.ceil(seen.amax((0, 1)))
    return (float(lo[0]), float(lo[1])), (int(hi[1] - lo[1]) + 1, int(hi[0] - lo[0]) + 1)


def onto(origin: tuple[float, float], matrix: Tensor) -> Tensor:
    """The warp matrix that reads a frame onto the plate grid: plate pixel to screen position under `matrix`."""
    return matrix @ geometry.translation(*origin, device=matrix.device)


def off(origin: tuple[float, float], matrix: Tensor) -> Tensor:
    """The warp matrix that reads the plate onto a screen: screen pixel to plate pixel under `matrix`."""
    return geometry.translation(-origin[0], -origin[1], device=matrix.device) @ torch.linalg.inv(matrix)


def build(track: Track, sample: Callable[[int], tuple[Tensor, Tensor]]) -> Plate:
    """The median over time of what the frames show of the track.

    `sample(n)` returns frame `n` as float (3, H, W) and a bool mask (H, W) of the pixels to use, which
    should leave out everything that might lie in front of the track. Points nothing showed are filled from
    the nearest known plate pixel.
    """
    origin, (hp, wp) = extent(track)
    count = len(track.matrices)
    device = track.matrices.device
    colour = torch.zeros(3, hp, wp, device=device)
    known = torch.zeros(hp, wp, dtype=torch.bool, device=device)
    for r0 in range(0, hp, ROWS):
        rows = min(ROWS, hp - r0)
        window = (origin[0], origin[1] + r0)
        stack = torch.full((count, 3, rows, wp), torch.nan, device=device)
        for n in range(count):
            image, mask = sample(n)
            m = onto(window, track.matrices[n])
            moved, inside = geometry.warp(image, m, (rows, wp))
            use, _ = geometry.sample(mask[None].float(), m, (rows, wp), 'nearest')
            stack[n] = torch.where((inside & (use[0] > 0.5))[None], moved, stack[n])
        colour[:, r0:r0 + rows] = stack.nanmedian(0).values
        known[r0:r0 + rows] = ~stack[:, 0].isnan().all(0)
        del stack
    if not known.all() and known.any():
        index = ndimage.distance_transform_edt(~known.cpu().numpy(), return_distances=False, return_indices=True)
        iy, ix = (torch.from_numpy(np.ascontiguousarray(i)).to(device) for i in index)
        colour = colour.nan_to_num(0.0)[:, iy, ix]
    return Plate(colour.nan_to_num(0.0), known, origin)


def view(plate: Plate, matrix: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """The plate as a screen of `size` shows it when the track is at `matrix`, and where it is known."""
    m = off(plate.origin, matrix)
    colour, inside = geometry.warp(plate.colour, m, size)
    known, _ = geometry.sample(plate.known[None].float(), m, size, 'nearest')
    return colour, inside & (known[0] > 0.5)
