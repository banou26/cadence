"""Sparse joint box integration of translated, piecewise-constant RGBA texels.

Each queried integer screen coordinate is the center of a unit output pixel.
Source texel k occupies [k-.5, k+.5), translated by its physical origin. Compose
the source cells first, then integrate their composite over that unit square.
Filtering each source separately before Porter-Duff is generally not equivalent.

This is an explicit encoded-BGR sampling model, not recovered physical matting,
semantic ownership, or reconstruction of unseen source artwork. Outside a finite
texture contributes transparent black; separate source-rectangle support makes
that modeling assumption inspectable. Source arrays are never changed.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np


MAX_COORDINATE = 2**31 - 1


@dataclass(frozen=True)
class JointSample:
    color: np.ndarray
    opacity: np.ndarray
    fully_observed: np.ndarray
    source_rectangle_coverage: np.ndarray
    source_rectangle_whole: np.ndarray
    subcell_count: int


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _texture(image, origin):
    require(isinstance(image, np.ndarray) and image.dtype == np.uint16 and image.ndim == 3
            and image.shape[2] == 4 and min(image.shape[:2]) > 0, 'nonempty uint16 BGRA texture required')
    require(((isinstance(origin, (tuple, list)) and len(origin) == 2)
             or (isinstance(origin, np.ndarray) and origin.shape == (2,)))
            and all(isinstance(value, (int, float, np.integer, np.floating))
                    and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value))
                    and abs(float(value)) <= MAX_COORDINATE for value in origin),
            'finite bounded physical (x,y) origin required')
    integer, fraction = [], []
    for value in origin:
        value = float(value)
        whole = math.floor(value)
        integer.append(whole)
        # Exact dyadic cuts preserve a tiny positive cell instead of rounding it
        # away and falsely certifying full support. This geometry is shared by N.
        fraction.append(Fraction.from_float(value) - whole)
    return image, tuple(integer), tuple(fraction)


def joint_sample(screen_xy, plate, plate_origin, layers):
    """Integrate sparse output pixels, returning float64 premultiplied BGR codes.

    screen_xy is integer[N,2], with x then y. plate and every drawing are straight
    uint16 BGRA; alpha represents source-cell coverage. layers is a sequence of
    (drawing, physical_origin_xy) in bottom-to-top painter order.

    Origins locate source texel(0,0) in screen space: plate_origin=-camera;
    drawing_origin=frozen_integer_placement-selected_sampling_phase. Source
    rectangles and true opacity are distinct. fully_observed is a strict logical
    certificate over every positive-area subcell, not a rounded opacity==1 test.
    Rectangle columns are plate first, then drawings in the supplied order.

    Ordinary bilinear sampling equals this box model for one translated texture.
    Joint composition additionally preserves correlations between source masks,
    observed background coverage, and texture colors within each output pixel.
    """
    require(isinstance(screen_xy, np.ndarray) and screen_xy.ndim == 2 and screen_xy.shape[1] == 2
            and np.issubdtype(screen_xy.dtype, np.integer)
            and all(abs(int(value)) <= MAX_COORDINATE for value in screen_xy.ravel()),
            'bounded integer Nx2 screen coordinates required')
    require(isinstance(layers, (list, tuple)), 'ordered drawing/origin sequence required')
    textures = [_texture(plate, plate_origin)]
    for layer in layers:
        require(isinstance(layer, (tuple, list)) and len(layer) == 2, 'drawing/origin pair required')
        textures.append(_texture(*layer))
    points = screen_xy.astype(np.int64)
    count = len(points)
    color = np.zeros((count, 3), np.float64)
    opacity = np.zeros(count, np.float64)
    observed = np.ones(count, bool)
    rectangle_coverage = np.zeros((count, len(textures)), np.float64)
    rectangle_whole = np.ones((count, len(textures)), bool)
    cuts = [sorted({Fraction(0), Fraction(1)} | {texture[2][axis] for texture in textures})
            for axis in (0, 1)]
    subcells = (len(cuts[0])-1) * (len(cuts[1])-1)
    for left, right in zip(cuts[0], cuts[0][1:]):
        for top, bottom in zip(cuts[1], cuts[1][1:]):
            area = float((right-left) * (bottom-top))
            composed = np.zeros((count, 3), np.float64)
            coverage = np.zeros(count, np.float64)
            cell_observed = np.zeros(count, bool)
            for index, (image, integer, fraction) in enumerate(textures):
                # Equivalent to nearest-cell lookup at an interior midpoint;
                # endpoint ordering remains exact for sub-ULP-width subcells.
                sx = points[:, 0] - integer[0] - int(left < fraction[0])
                sy = points[:, 1] - integer[1] - int(top < fraction[1])
                inside = (sx >= 0) & (sy >= 0) & (sx < image.shape[1]) & (sy < image.shape[0])
                rectangle_coverage[:, index] += area * inside
                rectangle_whole[:, index] &= inside
                rgba = np.zeros((count, 4), np.uint16)
                rgba[inside] = image[sy[inside], sx[inside]]
                alpha = rgba[:, 3].astype(np.float64) / 65535.
                source_color = rgba[:, :3].astype(np.float64) / 257.
                composed = source_color * alpha[:, None] + composed * (1-alpha[:, None])
                coverage = alpha + coverage * (1-alpha)
                cell_observed |= rgba[:, 3] == 65535
            color += area * composed
            opacity += area * coverage
            observed &= cell_observed
    # Logical certificates permit exact endpoints despite floating accumulation;
    # they do not turn an unobserved subcell into observed data.
    opacity[observed] = 1.
    rectangle_coverage[rectangle_whole] = 1.
    require(np.all(opacity >= 0) and np.all(opacity <= 1 + subcells*np.finfo(np.float64).eps),
            'integrated coverage exceeded numerical roundoff')
    require(np.all(rectangle_coverage >= 0)
            and np.all(rectangle_coverage <= 1 + subcells*np.finfo(np.float64).eps),
            'integrated rectangle coverage exceeded numerical roundoff')
    np.minimum(opacity, 1., out=opacity)
    np.minimum(rectangle_coverage, 1., out=rectangle_coverage)
    return JointSample(color, opacity, observed, rectangle_coverage, rectangle_whole, subcells)
