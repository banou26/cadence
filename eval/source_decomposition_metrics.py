"""Ground-truth diagnostics for saved source decomposition, not admission.

These metrics distinguish extra scenery, missed visible foreground and RGB
error. They do not infer object identities, judge unseen plate pixels, or turn
original-frame reconstruction into evidence of correct intermediate motion.
Fixture truth is evaluation-only and must follow frozen extraction outputs.
"""
import numpy as np


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _alpha(value, shape, name):
    array = np.asarray(value)
    _require(array.shape == shape and array.dtype.kind == 'f'
        and np.isfinite(array).all() and np.all((array >= 0) & (array <= 1)),
        name+' must be finite screen alpha in [0,1]')
    return array.astype(np.float64)


def _rgb(value, shape, name):
    array = np.asarray(value)
    _require(array.shape == (*shape, 3) and array.dtype.kind == 'f'
        and np.isfinite(array).all() and np.all((array >= 0) & (array <= 255)),
        name+' must be finite floating BGR codes in [0,255]')
    return array.astype(np.float64)


def paint_counts(painted_alpha, target_alpha, front_alpha):
    """Compare the saved foreground union to visible authored foreground.

    The two fixture slots are target behind front_occluder. Their identities
    need not match inferred layers: this checks aggregate visible coverage,
    never individual-object tracking. Exact positive alpha retains fine lines
    and translucent effects; no tolerance makes them disappear from the test.
    """
    shape = np.asarray(target_alpha).shape
    _require(len(shape) == 2 and min(shape) > 0, 'nonempty screen required')
    target = _alpha(target_alpha, shape, 'target')
    front = _alpha(front_alpha, shape, 'front')
    painted = _alpha(painted_alpha, shape, 'painted')
    truth = front + (1-front)*target
    # Positive factors avoid erasing a tiny genuine contribution by rounding
    # the alpha union up to one beneath a nearly opaque occluder.
    visible_target = (front < 1) & (target > 0)
    foreground = (front > 0) | visible_target
    present = painted > 0
    false_positive = present & ~foreground
    missed = foreground & ~present
    mixed = (truth > 0) & (truth < 1)
    discrepancy = np.abs(painted-truth)
    return dict(screen_pixels=target.size,
        painted_pixels=int(present.sum()), foreground_pixels=int(foreground.sum()),
        background_pixels=int((~foreground).sum()),
        scenery_carried_pixels=int(false_positive.sum()),
        missed_foreground_pixels=int(missed.sum()),
        covered_foreground_pixels=int((foreground & present).sum()),
        visible_target_pixels=int(visible_target.sum()),
        visible_front_pixels=int((front > 0).sum()),
        fractional_foreground_pixels=int(mixed.sum()),
        alpha_absolute_error_sum=float(discrepancy.sum()),
        alpha_absolute_error_max=float(discrepancy.max()),
        opaque_on_fractional_pixels=int((mixed & (painted == 1)).sum()))


def frame_metrics(image, supported, painted_alpha, source, target_alpha, front_alpha):
    """Measure full-frame RGB and support without hiding unsupported pixels.

    RGB errors use every pixel, including any uncovered sampling placeholder.
    Sampling support is geometric only: an observed composite copied into the
    plate can be fully covered without being a recovered clean background.
    Source is the exact exported original after documented16-bit quantization.
    Metrics do not assess unseen canonical pixels, state identity or60fps timing.
    """
    shape = np.asarray(target_alpha).shape
    counts = paint_counts(painted_alpha, target_alpha, front_alpha)
    known = np.asarray(supported)
    _require(known.dtype == bool and known.shape == shape, 'explicit boolean support required')
    actual = _rgb(image, shape, 'recomposition')
    original = _rgb(source, shape, 'exported original')
    per_pixel = np.abs(actual-original).max(axis=2)
    counts.update(sampling_covered_pixels=int(known.sum()), sampling_uncovered_pixels=int((~known).sum()),
        rgb_absolute_error_sum=float(np.abs(actual-original).sum()),
        rgb_channel_samples=actual.size, rgb_max_error=float(per_pixel.max()),
        rgb_pixel_error_sum=float(per_pixel.sum()),
        rgb_pixels_over_four=int((per_pixel > 4).sum()),
        rgb_pixels_over_ten=int((per_pixel > 10).sum()),
        rgb_pixels_over_thirty=int((per_pixel > 30).sum()),
        rgb_sampling_covered_pixels_over_four=int(((per_pixel > 4) & known).sum()),
        rgb_sampling_uncovered_pixels_over_four=int(((per_pixel > 4) & ~known).sum()))
    return counts


def aggregate(rows):
    """Combine every frame's population without averaging away short failures."""
    rows = tuple(rows)
    _require(bool(rows), 'all evaluated frames, including empty-foreground frames, required')
    fields = set(rows[0])
    _require(all(set(row) == fields for row in rows), 'consistent complete frame metrics required')
    maxima = {'alpha_absolute_error_max', 'rgb_max_error'}
    result = {name: max(row[name] for row in rows) if name in maxima
        else sum(row[name] for row in rows) for name in fields}
    result['frames'] = len(rows)
    result['scope'] = 'visible full-frame original recomposition and aggregate foreground coverage'
    result['object_identity_or_intermediate_motion_verified'] = False
    result['hidden_plate_recovery_verified'] = False
    result['artifact_free_claim'] = False
    return result
