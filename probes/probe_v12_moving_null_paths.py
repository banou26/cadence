"""Small source-only moving-path null controls, without native fitting or gating."""
from hashlib import sha256

import numpy as np

from cadence.endpoint_noise_diagnostic import NoiseTrajectoryControls
from cadence.integer_drawing import _translation
from cadence.inverse_drawing import CompositeObservation
from cadence.occupancy_graph import _fingerprint


def collect_moving_null_paths(observations, local_shape, canonical_xy, offsets_xy,
                             source_ids, *, outside_known=False, conditioning=None):
    """Retain complete translated original-null query AND conditioning paths.

    ``conditioning[source_id]`` may supply observed_source_ids, operator [3,3N],
    mean_query [3] and mean_observed [3N] copied from a frozen original model.
    Its observed residuals are gathered at the SAME translated screen point as
    that query, at their own source times. Every gathered sample must be visible
    and outside the supplied finite canvas. No covered residual is sampled.

    No conditioning means a RAW moving-path component control, not a replay of
    corrected native fitting. Spatial transportability remains an assumption.
    """
    if not outside_known:
        raise ValueError('explicit finite-canvas outside-known premise required')
    retained = []
    for observation in observations:
        if (not isinstance(observation, CompositeObservation) or len(retained) >= 63
                or np.prod(observation.image.shape[:2]) > 16384
                or (retained and observation.image.shape != retained[0].image.shape)):
            raise ValueError('bounded original same-screen observations required; no native ingestion')
        retained.append(observation)
    observations = tuple(retained)
    if len(observations) < 2:
        raise ValueError('at least two original observations required')
    ids = [o.source_id for o in observations]
    if any(b <= a for a, b in zip(ids, ids[1:])):
        raise ValueError('chronological unique original source IDs required')
    shape, canonical, offsets = np.asarray(local_shape), np.asarray(canonical_xy), np.asarray(offsets_xy)
    if (shape.shape != (2,) or canonical.shape != (2,) or offsets.ndim != 2 or offsets.shape[1] != 2
            or not 2 <= len(offsets) <= 256 or any(not np.issubdtype(a.dtype, np.integer) for a in (shape, canonical, offsets))
            or np.any(shape <= 0) or np.any(canonical < 0) or np.any(canonical >= shape[::-1])
            or len(np.unique(offsets, axis=0)) != len(offsets)):
        raise ValueError('integer canvas, interior canonical point and unique bounded integer offsets required')
    selected = tuple(source_ids)
    if (len(selected) < 2 or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in selected)
            or any(b <= a for a, b in zip(selected, selected[1:])) or not set(selected).issubset(ids)):
        raise ValueError('exact chronological eligible source IDs required')
    selected = tuple(map(int, selected))
    indexed = {o.source_id: o for o in observations}
    translations = {i: np.array(_translation(o.local_to_screen)) for i, o in indexed.items()}
    supplied = {} if conditioning is None else conditioning
    if not isinstance(supplied, dict) or (conditioning is not None and set(supplied) != set(selected)):
        raise ValueError('frozen conditioning row required for each selected source')
    specs = {}
    for i in selected:
        if conditioning is None:
            specs[i] = dict(observed_source_ids=[], operator=np.zeros((3, 0)),
                            mean_query=np.zeros(3), mean_observed=np.zeros(0))
            continue
        row = supplied[i]
        donor_ids = tuple(row['observed_source_ids'])
        op, mq, mo = (np.asarray(row[key], float) for key in ('operator', 'mean_query', 'mean_observed'))
        if (len(set(donor_ids)) != len(donor_ids) or not set(donor_ids).issubset(ids) or i in donor_ids
                or any(isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)) for j in donor_ids)
                or op.shape != (3, 3*len(donor_ids)) or mq.shape != (3,) or mo.shape != (3*len(donor_ids),)
                or any(not np.isfinite(a).all() for a in (op, mq, mo))):
            raise ValueError('finite frozen conditional operator and distinct original donor IDs required')
        specs[i] = dict(observed_source_ids=donor_ids, operator=op, mean_query=mq, mean_observed=mo)
    h, w = observations[0].image.shape[:2]
    def eligibility(i, point):
        x, y = point
        if not (0 <= x < w and 0 <= y < h):
            return 1
        local = point-translations[i]
        if 0 <= local[0] < shape[1] and 0 <= local[1] < shape[0]:
            return 2
        if not indexed[i].unoccluded[y, x]:
            return 4
        return 0
    residuals = np.zeros((len(offsets), len(selected), 3))
    invalid = np.zeros((len(offsets), len(selected)), np.uint8)
    for t, i in enumerate(selected):
        center = canonical+translations[i]
        if not (0 <= center[0] < w and 0 <= center[1] < h) or not indexed[i].unoccluded[center[1], center[0]]:
            raise ValueError('selected source IDs must match actually visible canonical queries')
        row = specs[i]
        for k, offset in enumerate(offsets):
            point = center+offset
            code = eligibility(i, point)
            for donor in row['observed_source_ids']:
                if eligibility(donor, point):
                    code |= 8
            invalid[k, t] = code
            if code:
                continue
            x, y = point
            def original_residual(source):
                obs = indexed[source]
                return obs.image[y, x].astype(float)-obs.background[y, x].astype(float)
            raw = original_residual(i)
            donor_values = np.concatenate([original_residual(j) for j in row['observed_source_ids']]) if row['observed_source_ids'] else np.zeros(0)
            residuals[k, t] = raw-row['mean_query']-row['operator']@(donor_values-row['mean_observed'])
    kept = ~invalid.any(axis=1)
    provenance = ('translated complete original outside-canvas null paths, exact source IDs and integer path; '
        +('frozen conditional operator evaluated from translated original donor samples' if conditioning is not None else 'raw residual control, no conditioning applied'))
    controls = NoiseTrajectoryControls(residuals[kept], selected, provenance) if kept.sum() >= 2 else None
    digest = sha256()
    for i, row in specs.items():
        digest.update(str((i, tuple(row['observed_source_ids']))).encode())
        for key in ('operator', 'mean_query', 'mean_observed'):
            digest.update(np.ascontiguousarray(row[key], dtype=np.float64).tobytes())
    report = dict(status='complete' if controls is not None else 'insufficient_complete_null_paths',
        source_ids=list(selected), sources=[dict(source_id=o.source_id, sha256=_fingerprint(o)) for o in observations],
        canonical_xy=canonical.tolist(), offsets_xy=offsets.tolist(), retained_offsets_xy=offsets[kept].tolist(),
        proposed_paths=len(offsets), complete_paths=int(kept.sum()), invalid_codes=invalid.tolist(),
        invalid_code_bits=dict(offscreen=1, inside_supplied_canvas=2, occluded=4, invalid_conditioning_donor=8),
        conditioning_applied=conditioning is not None, conditioning_rows_sha256=digest.hexdigest(),
        conditioning_model_binding='supplied operator rows hashed; their originating model and target donor-mask match remain a caller contract',
        full_time_sequences_retained=True, fixed_screen_covariance_substituted=False,
        covered_residuals_used_as_noise=False, independent_path_count=None,
        matches_visible_source_ids=True, opacity_decision=None,
        limitation='Control-path nuisance and conditional-operator transportability are unverified assumptions; geometric matching is not a confidence bound.')
    return controls, report
