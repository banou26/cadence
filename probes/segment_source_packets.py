"""Original-source screen trajectories for a restricted joint coefficient trial.

No query frames, error maps, fixture truth or nuisance predictions are inputs.
Covered frozen coefficients remain estimates, never certified grain donors.
"""
from collections import Counter

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes.v15_scene_pipeline import observation_hash


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name+' must be a positive integer')
    return value


def _translation(observation):
    matrix = observation.local_to_screen
    if (not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('whole-pixel original source translations required')
    return matrix[:2, 2].astype(np.int64)


def _drawings(base, proposal, selected, identities, shape):
    if any(set(value) != set(identities) for value in (base, proposal, selected)):
        raise ValueError('all original artwork identities required')
    keys, maps = [], {}
    for identity in identities:
        old, new = base[identity], proposal[identity]
        for row in (old, new):
            for field, dimensions in (('premultiplied', (*shape, 3)), ('alpha', shape)):
                value = np.asarray(row[field])
                maximum = 255 if field == 'premultiplied' else 1
                if (value.shape != dimensions or value.dtype != np.float32
                        or not np.isfinite(value).all() or np.any(value < 0) or np.any(value > maximum)):
                    raise ValueError('finite float32 canonical code colors and alpha required')
            if row['supported'].shape != shape or row['supported'].dtype != bool:
                raise ValueError('canonical boolean support required')
        mask = np.asarray(selected[identity])
        if mask.shape != shape or mask.dtype != bool or np.any(mask & ~old['supported']):
            raise ValueError('selected canonical texels must already be supported')
        if not np.array_equal(old['supported'], new['supported']):
            raise ValueError('profile proposal must preserve original support')
        for field in ('premultiplied', 'alpha'):
            if old[field][~mask].tobytes() != new[field][~mask].tobytes():
                raise ValueError('proposal changes unselected canonical coefficients')
        y, x = np.nonzero(mask)
        mapping = np.full(shape, -1, np.int32)
        mapping[y, x] = np.arange(len(keys), len(keys)+len(x))
        keys.extend((identity, int(yy), int(xx)) for yy, xx in zip(y, x))
        maps[identity] = mapping
    return tuple(keys), maps


def extract_segment_sources(case, *, expected_hashes, base, proposal, selected,
                            outside_known, maximum_bytes=512*1024**2):
    """Replay all original sources twice and retain the full affected-screen rows.

    ``case`` exposes only source IDs, drawing IDs, screen/local shapes and
    ``source_observation``. ``base``/``proposal`` map artwork IDs to float32
    premultiplied/alpha arrays and boolean support. Selected masks are frozen
    source-derived proposals, not quality-selected coordinates. The returned
    screen union contains every visible selected source occurrence, with all
    source times kept at each screen location. No sampling occurs on overflow.

    Invisible and uncertified exterior rows are unavailable. Visible exterior
    rows are null only when explicitly authorized by ``outside_known``. Inside
    rows retain the frozen baseline estimate even if its support is unknown;
    those rows are counted explicitly, not treated as known clean observations.
    """
    maximum_bytes = _positive(maximum_bytes, 'maximum_bytes')
    identities, source_ids = tuple(case.drawing_ids), tuple(case.source_ids)
    shape, screen_shape = tuple(case.local_shape), tuple(case.screen_shape)
    if (not identities or len(set(identities)) != len(identities)
            or any(not isinstance(i, str) or not i for i in identities)
            or not source_ids or len(source_ids) > 128 or len(set(source_ids)) != len(source_ids)
            or any(type(i) is not int or i < 0 for i in source_ids)
            or list(source_ids) != sorted(source_ids)
            or len(shape) != 2 or len(screen_shape) != 2
            or any(type(n) is not int or n < 1 for n in (*shape, *screen_shape))
            or np.prod(shape) > 4_194_304 or np.prod(screen_shape) > 4_194_304
            or set(expected_hashes) != {str(i) for i in source_ids}
            or set(outside_known) != set(identities)
            or any(type(flag) is not bool for flag in outside_known.values())):
        raise ValueError('bounded original source/identity/shape and exterior contracts required')
    keys, maps = _drawings(base, proposal, selected, identities, shape)
    h, w = screen_shape
    paths, translations, artwork = [], [], []
    selected_counts = np.zeros(len(keys), np.int64)

    def original(source_id):
        obs = case.source_observation(source_id)
        if not isinstance(obs, CompositeObservation):
            obs = CompositeObservation(**vars(obs))
        if (obs.source_id != source_id
                or obs.drawing_id not in identities or obs.image.shape[:2] != screen_shape
                or observation_hash(obs) != expected_hashes[str(source_id)]):
            raise ValueError('original source fingerprint or identity changed')
        return obs

    for source_id in source_ids:
        obs = original(source_id)
        shift = _translation(obs)
        translations.append(shift)
        artwork.append(obs.drawing_id)
        y, x = np.nonzero(selected[obs.drawing_id])
        sx, sy = x+shift[0], y+shift[1]
        indices = np.flatnonzero((sx >= 0) & (sy >= 0) & (sx < w) & (sy < h))
        indices = indices[obs.unoccluded[sy[indices], sx[indices]]]
        paths.append(sy[indices]*w+sx[indices])
        selected_counts[maps[obs.drawing_id][y[indices], x[indices]]] += 1
    pixels = np.unique(np.concatenate(paths))
    sx, sy = pixels % w, pixels // w
    n, t = len(pixels), len(source_ids)
    # Reduce difference rounding; rendering must still copy exact endpoints.
    retained_bytes = n*t*(3*3*4+3*8+4+8+4+3)+n*2*8+t*3*8+len(keys)*8
    if retained_bytes > maximum_bytes:
        raise ValueError('complete affected-screen source stack exceeds maximum_bytes; no subsampling allowed')
    arrays = dict(screen_xy=np.column_stack((sx, sy)), source_ids=np.asarray(source_ids, np.int64),
        translations=np.asarray(translations, np.int64), variable_ids=np.full((n, t), -1, np.int32),
        visible=np.zeros((n, t), bool), known_null=np.zeros((n, t), bool),
        fixed_supported=np.zeros((n, t), bool), fixed_alpha=np.zeros((n, t), np.float32),
        original=np.zeros((n, t, 3), np.float32), background=np.zeros((n, t, 3), np.float32),
        fixed_premultiplied=np.zeros((n, t, 3), np.float32),
        delta_premultiplied=np.zeros((n, t, 3), np.float64), delta_alpha=np.zeros((n, t), np.float64),
        selected_counts=selected_counts)
    if sum(value.nbytes for value in arrays.values()) != retained_bytes:
        raise AssertionError('packet allocation estimate differs from materialized arrays')
    observed_counts = np.zeros(len(keys), np.int64)
    counts = Counter()
    for column, source_id in enumerate(source_ids):
        obs = original(source_id)
        shift = _translation(obs)
        if not np.array_equal(shift, translations[column]) or obs.drawing_id != artwork[column]:
            raise ValueError('source geometry or drawing identity changed during extraction')
        x, y = sx-shift[0], sy-shift[1]
        inside = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
        unoccluded = obs.unoccluded[sy, sx]
        visible = unoccluded & (inside | outside_known[obs.drawing_id])
        arrays['visible'][:, column] = visible
        arrays['known_null'][:, column] = visible & ~inside
        arrays['original'][:, column] = obs.image[sy, sx]
        arrays['background'][:, column] = obs.background[sy, sx]
        rows = np.flatnonzero(inside)
        old, new = base[obs.drawing_id], proposal[obs.drawing_id]
        local = y[rows], x[rows]
        arrays['fixed_premultiplied'][rows, column] = old['premultiplied'][local]
        arrays['fixed_alpha'][rows, column] = old['alpha'][local]
        arrays['fixed_supported'][rows, column] = old['supported'][local]
        covered_rows = rows[visible[rows]]
        variable_ids = maps[obs.drawing_id][y[covered_rows], x[covered_rows]]
        arrays['variable_ids'][covered_rows, column] = variable_ids
        active_rows = covered_rows[variable_ids >= 0]
        active_ids = variable_ids[variable_ids >= 0]
        local_active = y[active_rows], x[active_rows]
        arrays['delta_premultiplied'][active_rows, column] = (
            new['premultiplied'][local_active].astype(np.float64)-old['premultiplied'][local_active])
        arrays['delta_alpha'][active_rows, column] = (
            new['alpha'][local_active].astype(np.float64)-old['alpha'][local_active])
        np.add.at(observed_counts, active_ids, 1)
        counts.update(visible_covered=int((visible & inside).sum()),
            certified_null=int((visible & ~inside).sum()), unavailable=int((~visible).sum()),
            frozen_unsupported_covered=int((visible & inside & ~arrays['fixed_supported'][:, column]).sum()),
            selected_visible=len(active_ids))
    if not np.array_equal(observed_counts, selected_counts):
        raise ValueError('affected-screen union lost or duplicated selected original observations')
    return dict(arrays=arrays, variable_keys=keys, drawing_ids=tuple(artwork), report=dict(
        original_sources_verified_twice=len(source_ids), original_source_hashes=dict(expected_hashes),
        selected_variables=len(keys), selected_unobserved_variables=int((selected_counts == 0).sum()),
        affected_screen_locations=n, retained_bytes=sum(value.nbytes for value in arrays.values()),
        counts=dict(counts), all_affected_screen_source_times_retained=True,
        geometry_background_visibility_and_exterior_contract_supplied=True,
        covered_frozen_estimates_are_not_known_grain=True,
        frozen_unsupported_rows_retained_as_model_assumptions=True,
        omitted_screen_blocks='no selected visible source occurrence; objective constant in segment variables',
        query_or_error_map_access=False))
