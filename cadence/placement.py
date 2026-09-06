"""Translation-only local reference tracks, separate from drawing exposures.

Point matches can witness a local stable part. They cannot identify the original
cel origin across a redraw. This module exposes that distinction and every
continuity assumption; it never consumes masks, centroids, or source colors.
"""
import numpy as np


def translation_witness(first, second, *, radius=2.5, minimum_points=6,
                        minimum_fraction=.35, minimum_span=8.):
    """Find a deterministic point-displacement cluster, not a whole-object pose."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (first.ndim != 2 or first.shape[1:] != (2,) or first.shape != second.shape
            or not np.isfinite(first).all() or not np.isfinite(second).all()
            or radius <= 0 or minimum_points < 2 or not 0 < minimum_fraction <= 1
            or minimum_span < 0):
        raise ValueError('finite matching point arrays and positive consensus limits required')
    result = dict(status='unsupported', scope='local reference translation, not whole-object registration',
                  matches=len(first), translation_xy=None, inliers=0, inlier_indices=[],
                  radius_pixels=float(radius), minimum_points=minimum_points,
                  minimum_fraction=minimum_fraction, minimum_span=minimum_span)
    if not len(first):
        return result
    vectors, proposals = second - first, []
    for seed in vectors:
        shift = seed.copy()
        for _ in range(3):
            inside = np.linalg.norm(vectors - shift, axis=1) <= radius
            shift = np.median(vectors[inside], axis=0)
        errors = np.linalg.norm(vectors - shift, axis=1)
        inside = errors <= radius
        proposals.append((int(inside.sum()), float(np.median(errors[inside])), shift, inside))
    count, residual, shift, inside = min(proposals, key=lambda item: (-item[0], item[1]))
    # A comparably supported incompatible cluster is evidence against choosing
    # one placement origin from this mixed set of local feature correspondences.
    alternative = max((item[0] for item in proposals
                       if np.linalg.norm(item[2] - shift) > 2 * radius), default=0)
    span = np.minimum(np.ptp(first[inside], axis=0), np.ptp(second[inside], axis=0))
    supported = (count >= minimum_points and count / len(first) >= minimum_fraction
                 and min(span) >= minimum_span and alternative < .8 * count)
    result.update(status='local_reference_supported' if supported else 'unsupported',
                  translation_xy=shift.tolist(), inliers=count,
                  inlier_indices=np.flatnonzero(inside).tolist(), inlier_fraction=count / len(first),
                  residual_median=residual, minimum_source_target_span_xy=span.tolist(),
                  alternative_cluster_points=alternative)
    return result


def placement_track(exposure_times, witnesses, *, allow_continuity=False,
                    allow_screen_reference=False):
    """Integrate exposure-to-exposure reference shifts into sparse placement keys.

    Unsupported intervals break strict tracks. Explicit experimental continuity
    fills them from median supported velocity. Only an explicit screen-reference
    option can fill a group with no measured velocity. Neither is a recovery claim.
    The first reference position is zero by coordinate convention.
    """
    times = np.asarray(exposure_times, float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or len(witnesses) != len(times) - 1):
        raise ValueError('increasing exposure keys and one witness per interval required')
    measured = np.asarray([row.get('status') == 'local_reference_supported' for row in witnesses])
    shifts = np.full((len(witnesses), 2), np.nan)
    for index in np.flatnonzero(measured):
        value = np.asarray(witnesses[index].get('translation_xy'), float)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError('supported witness must contain a finite translation')
        shifts[index] = value
    velocities = shifts[measured] / np.diff(times)[measured, None]
    velocity = np.median(velocities, axis=0) if len(velocities) else None
    provenance = ['measured_local_reference' if value else 'unknown' for value in measured]
    for index in np.flatnonzero(~measured):
        if allow_continuity and velocity is not None:
            shifts[index] = velocity * (times[index + 1] - times[index])
            provenance[index] = 'assumed_median_measured_velocity'
        elif allow_screen_reference:
            shifts[index] = 0
            provenance[index] = 'assumed_screen_reference'
    positions = np.full((len(times), 2), np.nan)
    positions[0] = 0
    for index, shift in enumerate(shifts):
        if np.isfinite(positions[index]).all() and np.isfinite(shift).all():
            positions[index + 1] = positions[index] + shift
    return dict(exposure_times=times, motion_times=times.copy(), positions_xy=positions,
                interval_translation_xy=shifts, interval_measured=measured,
                interval_provenance=provenance, reference_origin_convention='first exposure position is zero',
                contains_assumptions=any(value.startswith('assumed_') for value in provenance),
                complete=bool(np.isfinite(positions).all()), quality_accepted=False)


def placement_at(track, time):
    """Interpolate placement without treating original source times specially."""
    time = float(time)
    times, positions = np.asarray(track['motion_times']), np.asarray(track['positions_xy'])
    if not np.isfinite(time) or not times[0] <= time <= times[-1]:
        raise ValueError('time outside placement track')
    exact = np.flatnonzero(times == time)
    if len(exact):
        result = positions[exact[0]].copy()
    else:
        right = int(np.searchsorted(times, time))
        fraction = (time - times[right - 1]) / (times[right] - times[right - 1])
        result = (1 - fraction) * positions[right - 1] + fraction * positions[right]
    if not np.isfinite(result).all():
        raise ValueError('placement interval depends on unsupported reference motion')
    return result


def source_registration(track, source_time):
    """Return held drawing index and source-raster-to-reference translation."""
    times = np.asarray(track['exposure_times'])
    source_time = float(source_time)
    motion_times = np.asarray(track['motion_times'])
    if not np.isfinite(source_time) or not times[0] <= source_time <= motion_times[-1]:
        raise ValueError('source time outside declared exposures')
    index = int(np.searchsorted(times, source_time, side='right') - 1)
    position = placement_at(track, times[index])
    matrix = np.eye(3)
    matrix[:2, 2] = -position
    return index, matrix
