"""Conservative source-color contrast against eligible original donor footprints.

This pure control does not infer clear-view eligibility or layer ownership. It
compares two hypotheses separately: directly reprojected original donor colors,
and the channelwise envelope of their actual positive bilinear taps. The latter
is an intentionally loose color set, not a bound on noise or registration error
outside those footprints. It can refuse genuine low-contrast foreground lines.

Callers must supply same-frame donor taps and exact sampling weights, never a
mosaic assembled from different donors or already filtered atlas samples.
All clear-eligibility and geometric decisions precede this comparison with C.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContrastResult:
    eligible_donors: np.ndarray
    direct_samples: np.ndarray
    clear_count: np.ndarray
    clear_span: np.ndarray
    direct_range: np.ndarray
    supported: np.ndarray
    direct_low: np.ndarray
    direct_high: np.ndarray
    footprint_low: np.ndarray
    footprint_high: np.ndarray
    direct_distance: np.ndarray
    footprint_distance: np.ndarray
    single_pass_unexplained: np.ndarray
    footprint_unexplained: np.ndarray


def require(condition, message):
    if not condition:
        raise ValueError(message)


def footprint_contrast(source, donor_taps, weights, clear_taps, eligible, frames):
    """Compare N source colors to T original-frame bilinear donor footprints.

    source: float32[N,3] BGR codes, 0..255.
    donor_taps: float32[T,N,4,3] original BGR codes, not sampled atlas RGB;
        tap order is top-left, top-right, bottom-left, bottom-right.
    weights: float32[T,N,4], finite nonnegative bilinear weights summing to one.
    clear_taps: bool[T,N,4], strict source support and independently clear taps.
    eligible: bool[T,N], independently fixed clear-view eligibility per donor.
    frames: increasing distinct integer[T] original frame IDs.

    No positive weight, however small, may access an unknown tap. Zero-weight
    taps do not contribute color, support, or envelope extent. Supported queries
    retain the existing four-view, 18-frame-span, 12-code temporal-range rule.
    Both contrast decisions use the unchanged strict >12-code threshold.

    Unknown query bounds/distances are zero placeholders; supported is required
    for either output decision. Channelwise envelopes ignore color covariance
    and subpixel weight constraints, so failure to distinguish is not BG proof.
    """
    require(isinstance(source, np.ndarray) and source.dtype == np.float32
            and source.ndim == 2 and source.shape[1] == 3 and source.shape[0] > 0,
            'nonempty float32 Nx3 source colors required')
    require(isinstance(donor_taps, np.ndarray) and donor_taps.dtype == np.float32
            and donor_taps.ndim == 4 and donor_taps.shape[1:] == (len(source), 4, 3)
            and len(donor_taps) > 0, 'float32 TxNx4x3 original donor taps required')
    shape = donor_taps.shape[:-1]
    require(isinstance(weights, np.ndarray) and weights.dtype == np.float32 and weights.shape == shape,
            'matching float32 bilinear weights required')
    require(isinstance(clear_taps, np.ndarray) and clear_taps.dtype == bool and clear_taps.shape == shape
            and isinstance(eligible, np.ndarray) and eligible.dtype == bool and eligible.shape == shape[:2],
            'matching boolean clear taps and eligibility required')
    require(isinstance(frames, np.ndarray) and frames.shape == (len(donor_taps),)
            and np.issubdtype(frames.dtype, np.integer)
            and all(0 <= int(frame) <= np.iinfo(np.int64).max for frame in frames)
            and all(int(frames[i]) < int(frames[i+1]) for i in range(len(frames)-1)),
            'distinct ordered nonnegative integer frame IDs required')
    require(all(np.isfinite(value).all() and np.all((value >= 0) & (value <= 255))
                for value in (source, donor_taps)), 'finite source and donor colors in 0..255 required')
    require(np.isfinite(weights).all() and np.all((weights >= 0) & (weights <= 1))
            and np.all(np.abs(weights.sum(axis=2, dtype=np.float64) - 1.) <= 1e-7)
            and np.all(np.abs(weights[..., 0] * weights[..., 3]
                              - weights[..., 1] * weights[..., 2]) <= 1e-7),
            'nonnegative finite unit-sum separable bilinear weights required')

    positive = weights > 0
    donors = eligible & np.all(~positive | clear_taps, axis=2)
    direct = np.sum(donor_taps * weights[..., None], axis=2, dtype=np.float32)
    count = donors.sum(axis=0).astype(np.int32)
    observed = count > 0
    # Convert IDs before reduction so unsigned underflow cannot invent a span.
    ids = frames.astype(np.int64)
    first = np.min(np.where(donors, ids[:, None], np.iinfo(np.int64).max), axis=0)
    last = np.max(np.where(donors, ids[:, None], 0), axis=0)
    span = np.where(observed, last - first, 0)

    def bounds(values, valid, axes):
        low = np.min(np.where(valid[..., None], values, np.inf), axis=axes)
        high = np.max(np.where(valid[..., None], values, -np.inf), axis=axes)
        low[~observed], high[~observed] = 0, 0
        return low, high

    direct_low, direct_high = bounds(direct, donors, 0)
    footprint_low, footprint_high = bounds(donor_taps, donors[..., None] & positive, (0, 2))
    spread = (direct_high - direct_low).max(axis=1)
    supported = (count >= 4) & (span >= 18) & (spread <= 12.)

    def distance(low, high):
        result = np.maximum(np.maximum(low - source, source - high), 0).max(axis=1)
        result[~observed] = 0
        return result

    direct_distance = distance(direct_low, direct_high)
    footprint_distance = distance(footprint_low, footprint_high)
    return ContrastResult(donors, direct, count, span, spread, supported,
        direct_low, direct_high, footprint_low, footprint_high, direct_distance, footprint_distance,
        supported & (direct_distance > 12.), supported & (footprint_distance > 12.))
