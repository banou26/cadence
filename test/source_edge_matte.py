"""Conditional constant-foreground matting, without changing mask ownership.

The supplied background must be independently observed, not inferred from the
same composited source. A locally uniform, eroded source core is a foreground
*prior*, not an ownership proof. An opaque intermediate-colored outline can be
indistinguishable from a fractional matte; this primitive cannot resolve that
ambiguity. Unaccepted pixels retain the exact binary-source representation.
This is an affine code-space hypothesis, not a claim about linear-light physical
compositing or the transfer function used by the original production.

Accepted P = C - (1 - alpha) * B recomposes the original source C over this B.
It need not recompose over a different render plate, even one visually similar
to B. Analysis pools core colors; output P retains raw source noise. No clipping,
quantization, inpainting, or color synthesis is used to conceal a failed fit.
"""
from dataclasses import dataclass

import cv2
import numpy as np


REASONS = (
    'outside_candidate_band',
    'no_observed_background',
    'insufficient_foreground_core',
    'mixed_foreground_core',
    'background_equal_core',
    'unidentifiable_foreground_background',
    'source_equals_background',
    'nonfractional_alpha',
    'color_line_mismatch',
    'premultiplied_gamut_violation',
    'accepted_conditional_matte',
)

BAND_RADIUS = 2
CORE_RADIUS = 3
LOCAL_RADIUS = 5
MIN_CORE_SAMPLES = 8
MAX_CORE_RANGE = 6.
MIN_CONTRAST = 24.
MAX_LINE_RESIDUAL = 3.
BACKGROUND_EQUAL_TOLERANCE = 3.


@dataclass(frozen=True)
class MatteResult:
    premultiplied: np.ndarray
    alpha: np.ndarray
    accepted: np.ndarray
    candidate_band: np.ndarray
    local_foreground: np.ndarray
    foreground_support: np.ndarray
    reason: np.ndarray
    reason_counts: dict[str, int]
    diagnostics: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)


def disk(radius):
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


def recover_matte(source, observed_background, background_support, seed_alpha):
    """Return float32 premultiplied BGR codes and alpha, plus refusal evidence.

    source: nonempty uint16 BGR source-image crop, preserving original values.
    observed_background: same-shaped float32 straight BGR, in 0..255 codes.
    background_support: boolean HxW, true only for entirely observed B samples.
    seed_alpha: boolean HxW inferred ownership, never expanded by this function.

    Candidate pixels are inside the seed within two Euclidean pixels of a seed
    zero *inside the supplied image*. The unknown crop exterior cannot create a
    boundary. Foreground evidence uses every radius-three-eroded core sample in
    the fixed 11x11 window, not a selected favorable mode or fitted neighbor ROI.
    Thin structures without that core and locally conflicting colors refuse.

    Strict B support is required at the candidate. Where core B is also known,
    any background-equal core sample vetoes the local foreground prior. Unknown
    core B does not become evidence: the accepted fit remains conditional on the
    uniform-core foreground assumption, recorded explicitly in diagnostics.
    """
    require(isinstance(source, np.ndarray) and source.dtype == np.uint16
            and source.ndim == 3 and source.shape[2] == 3
            and min(source.shape[:2]) > 0, 'nonempty uint16 BGR source required')
    shape = source.shape[:2]
    require(isinstance(observed_background, np.ndarray)
            and observed_background.dtype == np.float32
            and observed_background.shape == source.shape,
            'matching float32 BGR background required')
    require(np.isfinite(observed_background).all()
            and np.all((observed_background >= 0) & (observed_background <= 255)),
            'background codes must be finite and in 0..255')
    require(all(isinstance(value, np.ndarray) and value.dtype == bool
                and value.shape == shape for value in (background_support, seed_alpha)),
            'matching boolean background support and seed alpha required')

    color = source.astype(np.float32) / np.float32(257)
    alpha = seed_alpha.astype(np.float32)
    premultiplied = color * alpha[..., None]
    near_background = cv2.dilate((~seed_alpha).astype(np.uint8), disk(BAND_RADIUS),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    candidate = seed_alpha & near_background
    core = cv2.erode(seed_alpha.astype(np.uint8), disk(CORE_RADIUS),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    window = (2 * LOCAL_RADIUS + 1,) * 2

    def total(array):
        return cv2.boxFilter(array.astype(np.float32), cv2.CV_32F, window,
                             normalize=False, borderType=cv2.BORDER_CONSTANT)

    count = np.rint(total(core)).astype(np.int32)
    local_foreground = total(color * core[..., None]) / np.maximum(count[..., None], 1)
    local_foreground = local_foreground.astype(np.float32)
    kernel = np.ones(window, np.uint8)
    maximum = cv2.dilate(np.where(core[..., None], color, np.float32(-1)), kernel,
                         borderType=cv2.BORDER_CONSTANT, borderValue=(-1.,) * 3)
    minimum = cv2.erode(np.where(core[..., None], color, np.float32(256)), kernel,
                        borderType=cv2.BORDER_CONSTANT, borderValue=(256.,) * 3)
    core_range = np.max(maximum - minimum, axis=2)
    source_background_difference = np.max(np.abs(color - observed_background), axis=2)
    equal_core = core & background_support & (source_background_difference <= BACKGROUND_EQUAL_TOLERANCE)
    conflicting_core_count = np.rint(total(equal_core)).astype(np.int32)
    known_core_count = np.rint(total(core & background_support)).astype(np.int32)

    direction = local_foreground - observed_background
    contrast = np.max(np.abs(direction), axis=2)
    denominator = np.sum(direction * direction, axis=2)
    projection = np.zeros(shape, np.float32)
    np.divide(np.sum((color - observed_background) * direction, axis=2), denominator,
              out=projection, where=denominator > 0)
    line_residual = np.max(np.abs(color - (observed_background
                                           + projection[..., None] * direction)), axis=2)
    proposed_premultiplied = color - (1 - projection[..., None]) * observed_background
    gamut_ok = np.all((proposed_premultiplied >= 0)
                      & (proposed_premultiplied <= 255 * projection[..., None]), axis=2)

    reason = np.zeros(shape, np.uint8)
    pending = candidate.copy()

    def reject(name, condition):
        rejected = pending & condition
        reason[rejected] = REASONS.index(name)
        pending[rejected] = False

    reject('no_observed_background', ~background_support)
    reject('insufficient_foreground_core', count < MIN_CORE_SAMPLES)
    reject('mixed_foreground_core', core_range > MAX_CORE_RANGE)
    reject('background_equal_core', conflicting_core_count > 0)
    reject('unidentifiable_foreground_background', contrast < MIN_CONTRAST)
    reject('source_equals_background', source_background_difference <= BACKGROUND_EQUAL_TOLERANCE)
    reject('nonfractional_alpha', ~((projection > 0) & (projection < 1)))
    reject('color_line_mismatch', line_residual > MAX_LINE_RESIDUAL)
    reject('premultiplied_gamut_violation', ~gamut_ok)
    accepted = pending
    reason[accepted] = REASONS.index('accepted_conditional_matte')
    alpha[accepted] = projection[accepted]
    premultiplied[accepted] = proposed_premultiplied[accepted]
    counts = np.bincount(reason.ravel(), minlength=len(REASONS))
    return MatteResult(
        premultiplied, alpha, accepted, candidate, local_foreground, count, reason,
        {name: int(counts[index]) for index, name in enumerate(REASONS)},
        {
            'status': 'conditional_constant_foreground_matte_not_ownership_proof',
            'candidate_band': 'inside_seed_within_euclidean_radius_of_in_image_seed_zero',
            'band_radius': BAND_RADIUS,
            'core_radius': CORE_RADIUS,
            'local_window': list(window),
            'minimum_core_samples': MIN_CORE_SAMPLES,
            'maximum_core_channel_range_codes': MAX_CORE_RANGE,
            'minimum_foreground_background_contrast_codes': MIN_CONTRAST,
            'maximum_color_line_residual_codes': MAX_LINE_RESIDUAL,
            'background_equal_tolerance_codes': BACKGROUND_EQUAL_TOLERANCE,
            'accepted_with_all_core_background_observed': int(np.count_nonzero(accepted & (known_core_count == count))),
            'accepted_with_partly_unobserved_core_background': int(np.count_nonzero(accepted & (known_core_count < count))),
            'outside_seed_accepted': int(np.count_nonzero(accepted & ~seed_alpha)),
            'fallback': 'raw_source_codes_times_binary_seed_alpha',
            'home_identity_requires_same_observed_background': True,
            'opaque_intermediate_color_is_not_identifiable_from_fractional_alpha': True,
        },
    )
