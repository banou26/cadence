"""The plain data the stages pass to each other. See DESIGN.md, section 3."""

from typing import NamedTuple

from torch import Tensor


class Track(NamedTuple):
    """One compositing motion over a shot.

    `matrices[n]` (N, 3, 3), float64, maps track coordinates to screen coordinates at source frame `n`.
    Frames where the track holds still carry exactly equal matrices, which is how a stepped track is read.
    `model` is 'identity', 'translation', 'similarity' or 'homography'. `size` is the screen's (H, W).
    `support` is the mean share of the frame that follows this track and no other.
    """
    matrices: Tensor
    model: str
    size: tuple[int, int]
    support: float = 0.0


class Slide(NamedTuple):
    """A `Track`, its fields read the same way, whose translation goes straight from offset to offset of `path` on
    the axes the path gives, as (axis, times, offsets) of the matrix's entry [axis, 2], and holds the first and last
    beyond, instead of passing through the centre of each hold (`tracks.sample`): a held drawing that glides."""
    matrices: Tensor
    model: str
    size: tuple[int, int]
    support: float
    path: tuple[tuple[int, tuple[float, ...], tuple[float, ...]], ...]


class Layer(NamedTuple):
    """A track's content on one source frame's pixel grid.

    `colour` (3, H, W) is premultiplied; `transmission` (3, H, W) is 1 where the layer lets what lies
    behind it through. Layers of a frame are listed back to front and recompose the frame exactly.
    """
    track: int
    colour: Tensor
    transmission: Tensor
