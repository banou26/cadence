"""Conditional componentwise checks for a supplied rendered-contrast interval.

The declared renderer is float64(source + difference), clipped to [0,255],
then cast to float32. This does not establish that supplied intervals contain
truth, implement the four-code regression gate, or certify native rendering.
In particular, reassociating native query + (source - donor) as source +
(query - donor) need not preserve floating-point results.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RenderedChangeCheck:
    """Read-only outputs; accepted and changed have one value per BGR triplet.

    changed concerns the emitted float32 RGB, not the supplied differences.
    Acceptance is conditional on the supplied interval and declared renderer.
    """

    old: np.ndarray
    new: np.ndarray
    true_lower: np.ndarray
    true_upper: np.ndarray
    per_component_nonworsening: np.ndarray
    accepted: np.ndarray
    changed: np.ndarray


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _render(source, difference):
    # Overflow of a finite addition saturates at the corresponding clip limit.
    with np.errstate(over='ignore', under='ignore', invalid='raise'):
        return np.clip(source+difference, 0, 255).astype(np.float32)


def _validate(values, dtype, *, bounded=False):
    message = 'finite same-shaped '+np.dtype(dtype).name+' BGR arrays required'
    try:
        values = tuple(np.asarray(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error
    shape = values[0].shape
    if (len(shape) not in (1, 2) or shape[-1] != 3
            or any(value.shape != shape or value.dtype != np.dtype(dtype)
                   or not np.isfinite(value).all() for value in values)):
        raise ValueError(message+' with shape (3,) or (N,3)')
    if bounded and any(np.any(value < 0) or np.any(value > 255) for value in values):
        raise ValueError('rendered values must lie in [0,255]')
    return values


def check_rendered_intervals(old_rendered, proposed_rendered, true_lower, true_upper):
    """Check supplied float32 outputs against every true interval component.

    All inputs have shape (3,) or (N,3), identical shape, and values in [0,255].
    Exact componentwise non-worsening implies maximum-channel non-worsening,
    but is not the four-code/amplification gate. The caller must independently
    justify the true interval and its numerical enclosure. Accepting actual
    native outputs here does not solve native true-interval construction.
    """
    old, new, true_lower, true_upper = _validate(
        (old_rendered, proposed_rendered, true_lower, true_upper), np.float32, bounded=True)
    if np.any(true_lower > true_upper):
        raise ValueError('rendered lower bound must not exceed upper bound')
    old64, new64 = old.astype(np.float64), new.astype(np.float64)
    midpoint = (old64+new64)*.5
    increasing, decreasing = new > old, new < old
    allowed = ((old == new) | (increasing & (true_lower >= midpoint))
               | (decreasing & (true_upper <= midpoint)))

    # Widely separated binary32 exponents can round even a binary64 midpoint.
    # Strict comparisons are safe; ties need exact integer units of 2**-149.
    ambiguous = (increasing & (true_lower == midpoint)) | (decreasing & (true_upper == midpoint))
    scale = float(2**149)
    for index in np.flatnonzero(ambiguous):
        up = bool(increasing.flat[index])
        bound = true_lower.flat[index] if up else true_upper.flat[index]
        twice_bound = 2*int(float(bound)*scale)
        sum_predictions = int(float(old.flat[index])*scale)+int(float(new.flat[index])*scale)
        allowed.flat[index] = twice_bound >= sum_predictions if up else twice_bound <= sum_predictions

    return RenderedChangeCheck(*map(_readonly, (old, new, true_lower, true_upper, allowed,
        np.all(allowed, axis=-1), np.any(old != new, axis=-1))))


def check_rendered_change(source, old_difference, proposed_difference,
                          difference_lower, difference_upper):
    """Check the analytic source+D renderer, not a native drop-in replacement.

    Inputs are finite float64 arrays with identical shape (3,) or (N,3).
    Monotone IEEE float64 addition, clipping and float32 conversion map both
    interval endpoints through the same declared renderer. The componentwise
    comparison is exact for those float32 outputs, including ties/subnormals.
    This neither verifies feasibility/noise bounds nor promotes support.

    Native query+(source-donor) may differ from source+(query-donor). For actual
    native outputs use check_rendered_intervals, with an independently justified
    true interval that accounts for native composition and operation order.
    """
    source, old_difference, proposed_difference, lower, upper = _validate(
        (source, old_difference, proposed_difference, difference_lower, difference_upper), np.float64)
    if np.any(lower > upper):
        raise ValueError('difference lower bound must not exceed upper bound')
    return check_rendered_intervals(_render(source, old_difference), _render(source, proposed_difference),
        _render(source, lower), _render(source, upper))
