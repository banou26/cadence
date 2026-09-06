"""Full-shot experimental local-reference placement with visible assumptions."""
import numpy as np


def complete_reference_track(witnesses, *, fallback_velocity, fixed_observed=None,
                             fixed_desired=None, fixed_known=None):
    """Separate donor registration from a linearly retimed exposure trajectory.

    Each witness describes one actual source transition. Unknown redraw jumps
    use nearby measured redraw velocity, then the declared fallback prior. This
    is model completion, not recovery of a hidden cel origin. Small measured
    source offsets within a held drawing are retained in donor registration.
    """
    count = len(witnesses) + 1
    fallback = np.asarray(fallback_velocity, float)
    if fallback.shape != (count - 1, 2) or not np.isfinite(fallback).all():
        raise ValueError('one explicit finite fallback velocity per source transition required')
    held = np.asarray([bool(row.get('held_art')) for row in witnesses], bool)
    measured = np.asarray([row.get('status') == 'local_reference_supported' for row in witnesses], bool)
    shifts = np.full((count - 1, 2), np.nan)
    for index in np.flatnonzero(measured):
        shift = np.asarray(witnesses[index]['translation_xy'], float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            raise ValueError('a supported witness needs a finite local translation')
        shifts[index] = shift
    boundaries = np.r_[0, np.flatnonzero(~held) + 1]
    span = np.ones(count - 1)
    last_boundary = 0
    for index in range(count - 1):
        if not held[index]:
            span[index] = index + 1 - last_boundary
            last_boundary = index + 1
    redraw = np.flatnonzero(measured & ~held)
    redraw_velocity = shifts[redraw] / span[redraw, None]
    provenance = ['measured_local_reference' if value else 'unknown' for value in measured]
    for index in np.flatnonzero(~measured):
        nearby = np.abs(redraw - index) <= 12
        if nearby.any():
            velocity = np.median(redraw_velocity[nearby], axis=0)
            provenance[index] = 'assumed_nearby_local_redraw_velocity'
        elif len(redraw):
            velocity = np.median(redraw_velocity, axis=0)
            provenance[index] = 'assumed_shot_local_redraw_velocity'
        else:
            velocity = fallback[index]
            provenance[index] = 'assumed_declared_fallback_velocity'
        shifts[index] = velocity * span[index]
    observed = np.vstack([np.zeros(2), np.cumsum(shifts, axis=0)])
    source_assumed = np.logical_or.accumulate(np.r_[False, ~measured])
    if fixed_observed is not None:
        fixed = np.asarray(fixed_observed, float)
        if fixed.shape != observed.shape:
            raise ValueError('fixed observed reference shape differs')
        valid = np.isfinite(fixed).all(axis=1)
        if valid.any():
            anchors = np.flatnonzero(valid)
            known = np.zeros(count,bool) if fixed_known is None else np.asarray(fixed_known,bool)
            if known.shape != (count,):
                raise ValueError('fixed known-reference flags differ')
            observed[:anchors[0]] += fixed[anchors[0]] - observed[anchors[0]]
            for left,right in zip(anchors,np.r_[anchors[1:],count]):
                observed[left:right] += fixed[left] - observed[left]
                source_assumed[left:right] = np.logical_or.accumulate(
                    np.r_[not known[left], ~measured[left:right-1]])
    keys = np.unique(np.r_[boundaries, count - 1]).astype(int)
    desired = np.column_stack([np.interp(np.arange(count), keys, observed[keys, axis])
                               for axis in range(2)])
    desired_assumed = np.zeros(count, bool)
    for left, right in zip(keys[:-1], keys[1:]):
        desired_assumed[left:right + 1] |= source_assumed[left:right + 1].any()
    if fixed_desired is not None:
        fixed = np.asarray(fixed_desired, float)
        if fixed.shape != desired.shape:
            raise ValueError('fixed desired reference shape differs')
        valid = np.isfinite(fixed).all(axis=1)
        desired[valid] = fixed[valid]
        desired_assumed[valid] = source_assumed[valid]
    drawing_source = boundaries[np.searchsorted(boundaries, np.arange(count), side='right') - 1]
    registration = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    registration[:, :2, 2] = -observed
    return dict(observed_position_xy=observed, desired_position_xy=desired,
        observed_position_known=~source_assumed, registration_assumed=source_assumed,
        desired_position_assumed=desired_assumed, source_to_drawing=registration,
        drawing_source_indices=drawing_source, exposure_times=boundaries,
        interval_translation_xy=shifts, interval_provenance=provenance,
        interval_measured=measured,
        contains_assumptions=bool(source_assumed.any()), quality_accepted=False)


def placement_delta(track, time, donor):
    """Use observed donor coordinates even when the donor is inside a hold."""
    desired = np.asarray(track['desired_position_xy'], float)
    observed = np.asarray(track['observed_position_xy'], float)
    if (desired.shape != observed.shape or desired.ndim != 2 or desired.shape[1] != 2
            or not np.isfinite(time) or not 0 <= time <= len(desired)-1
            or not 0 <= donor < len(desired) or int(donor) != donor):
        raise ValueError('supported source time and integer donor required')
    position = np.array([np.interp(time, np.arange(len(desired)), desired[:, axis])
                         for axis in range(2)])
    return position - observed[int(donor)]
