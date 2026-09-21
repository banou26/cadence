"""Premultiplied source-phase sampling for one recovered uint16 BGRA drawing.

At frozen integer placement p, phase d reads source coordinate (screen - p + d),
so physical placement is p - d. Source rectangle coverage is separate from the
matte: partial foreground alpha over a known background is not missing scene
data. No outside-source artwork is manufactured.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class PhaseSample:
    color: np.ndarray
    alpha: np.ndarray
    source_validity: np.ndarray
    offset: tuple[int, int]
    source_whole: np.ndarray
    opaque_source: np.ndarray

    @property
    def identity_support(self):
        """Whole source support and opaque artwork, suitable for RGB identity checks.

        This excludes antialiased/matte edges where a composited original also
        contains background RGB. It is not the output composite's opacity.
        """
        return self.source_whole & self.opaque_source


def phase_sample(state, dx=0., dy=0.):
    """Return premultiplied BGR codes, matte, rectangle coverage, and crop offset.

    Color is float32 premultiplied BGR in0..255; alpha and source_validity are
    float32 in0..1. source_whole and opaque_source are strict boolean support,
    not equality tests on rounded interpolated coverage. Fractional axes gain one pixel so either edge's nonzero
    contribution survives. Integer phase is an exact pixel translation with no
    resampler; zero phase matches the existing over_state conversion arithmetic.
    """
    require(isinstance(state, np.ndarray) and state.dtype == np.uint16 and state.ndim == 3
            and state.shape[2] == 4 and min(state.shape[:2]) > 0, 'nonempty uint16 BGRA drawing required')
    require(all(isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
                and math.isfinite(float(value)) for value in (dx, dy)), 'finite numeric sampling phases required')
    dx, dy = float(dx), float(dy)
    ox, oy = -math.ceil(dx), -math.ceil(dy)
    fx, fy = dx + ox, dy + oy
    height, width = state.shape[:2]
    alpha = state[..., 3].astype(np.float32) / np.float32(65535)
    color = state[..., :3].astype(np.float32) / np.float32(65535 / 255)
    color *= alpha[..., None]
    validity = np.ones((height, width), np.float32)
    if fx == 0 and fy == 0:
        return PhaseSample(color, alpha, validity, (ox, oy), np.ones((height, width), bool),
                           state[..., 3] == 65535)
    output_width, output_height = width + int(fx != 0), height + int(fy != 0)
    require(max(height, width, output_height, output_width) < 32767,
            'drawing exceeds OpenCV remap dimensions')
    # Separate maps avoid the installed OpenCV5 aliased-x/y float-map failure.
    mx, my = np.meshgrid(np.arange(output_width, dtype=np.float32) + np.float32(fx),
                         np.arange(output_height, dtype=np.float32) + np.float32(fy))

    def sample(array):
        return cv2.remap(array, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.)

    whole = (mx >= 0) & (my >= 0) & (mx <= width - 1) & (my <= height - 1)
    forbidden = cv2.remap((state[..., 3] != 65535).astype(np.float32), mx, my, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=1.)
    return PhaseSample(sample(color), sample(alpha), sample(validity), (ox, oy), whole,
                       whole & (forbidden == 0))


def over_phase(color, opacity, sampled, x, y):
    """Composite a PhaseSample at a frozen integer placement, in place.

    Inputs are premultiplied float32 BGR codes and float32 scene opacity.
    source_validity is deliberately not used as alpha: the existing background
    can supply the remainder of a fractional foreground matte. Callers auditing
    source observation coverage must inspect source_validity independently.
    """
    require(isinstance(sampled, PhaseSample), 'PhaseSample required')
    require(isinstance(color, np.ndarray) and isinstance(opacity, np.ndarray)
            and color.dtype == opacity.dtype == np.float32 and opacity.ndim == 2
            and color.shape == (*opacity.shape, 3), 'matching float32 premultiplied color and opacity required')
    require(np.isfinite(color).all() and np.isfinite(opacity).all()
            and np.all((opacity >= 0) & (opacity <= 1)), 'finite color and scene opacity in0..1 required')
    require(all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
                for value in (x, y)), 'integer frozen placement required')
    require(isinstance(sampled.offset, tuple) and len(sampled.offset) == 2
            and all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
                    for value in sampled.offset), 'integer phase sample offset required')
    require(all(isinstance(value, np.ndarray) for value in (sampled.color, sampled.alpha,
                sampled.source_validity, sampled.source_whole, sampled.opaque_source)),
            'phase sample fields must be ndarrays')
    require(sampled.color.dtype == sampled.alpha.dtype == sampled.source_validity.dtype == np.float32
            and sampled.alpha.ndim == 2 and sampled.color.shape == (*sampled.alpha.shape, 3)
            and sampled.source_validity.shape == sampled.alpha.shape,
            'matching float32 phase sample arrays required')
    require(sampled.source_whole.dtype == sampled.opaque_source.dtype == bool
            and sampled.source_whole.shape == sampled.opaque_source.shape == sampled.alpha.shape,
            'matching boolean phase support arrays required')
    require(np.isfinite(sampled.color).all() and np.isfinite(sampled.alpha).all()
            and np.isfinite(sampled.source_validity).all()
            and np.all((sampled.alpha >= 0) & (sampled.alpha <= 1))
            and np.all((sampled.source_validity >= 0) & (sampled.source_validity <= 1)),
            'finite phase color, alpha and source validity required')
    height, width = opacity.shape
    sh, sw = sampled.alpha.shape
    x, y = int(x) + sampled.offset[0], int(y) + sampled.offset[1]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + sw), min(height, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    crop = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
    area = np.s_[y0:y1, x0:x1]
    alpha = sampled.alpha[crop]
    color[area] = sampled.color[crop] + color[area] * (1 - alpha[..., None])
    opacity[area] = alpha + opacity[area] * (1 - alpha)
