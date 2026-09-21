"""A pooling-only control with the legacy source and translations held fixed."""
import cv2
import numpy as np

import extract
from state_geometry import GeometryRefusal, GeometryResult, _identity, _visible_slices, pool_in_source


def _new_alpha_stats(frame, rgb, added, x, y, shows):
    overlap = _visible_slices(frame.shape[:2], added.shape, x, y)
    if overlap is None:
        return {'visible': 0, 'wrong': 0}
    target, source = overlap
    visible = added[source]
    if not visible.any():
        return {'visible': 0, 'wrong': 0}
    gap = np.abs(frame[target].astype(np.float32) - rgb[source].astype(np.float32)) / 257
    return {'visible': int(visible.sum()),
            'wrong': int((gap.max(axis=2)[visible] > shows).sum())}


def _unbounded_pool(entries, seats, source_origin):
    """Keep offscreen proposals until their whole added component can be refused."""
    hx, hy = source_origin
    columns, rows = [], []
    for index, x, y, _, _, mask in entries:
        py, px = np.nonzero(mask)
        seat_x, seat_y = seats[index]
        columns.append(px + x - seat_x + hx)
        rows.append(py + y - seat_y + hy)
    xs, ys = np.concatenate(columns), np.concatenate(rows)
    left, top = int(xs.min()), int(ys.min())
    right, bottom = int(xs.max()) + 1, int(ys.max()) + 1
    alpha = np.zeros((bottom - top, right - left), bool)
    alpha[ys - top, xs - left] = True
    return (left, top), alpha


def _validated_components(frames, home, added, origin, seats, legacy_origin, run, shows):
    """Admit complete added components only if every original supports their RGB."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(added.astype(np.uint8), connectivity=8)
    accepted = np.zeros(added.shape, bool)
    height, width = frames.shape[1:3]
    x, y = origin
    hx, hy = legacy_origin
    components = []
    for label in range(1, count):
        left, top, wide, tall, pixels = [int(v) for v in stats[label]]
        cy, cx = np.nonzero(labels[top:top + tall, left:left + wide] == label)
        cy, cx = cy + top, cx + left
        sx, sy = cx + x, cy + y
        source_visible = (sx >= 0) & (sy >= 0) & (sx < width) & (sy < height)
        reasons, observations, worst = set(), {}, None
        for index in run:
            tx, ty = sx + seats[index][0] - hx, sy + seats[index][1] - hy
            target_visible = (tx >= 0) & (ty >= 0) & (tx < width) & (ty < height)
            visible = source_visible & target_visible
            missing = int((~visible).sum())
            if missing:
                reasons.add('offscreen_support')
            gap = np.abs(frames[index, ty[visible], tx[visible]].astype(np.float32)
                         - frames[home, sy[visible], sx[visible]].astype(np.float32)).max(axis=1) / 257
            wrong = int((gap > shows).sum())
            maximum = float(gap.max()) if len(gap) else None
            if wrong:
                reasons.add('source_identity')
            if maximum is not None:
                worst = maximum if worst is None else max(worst, maximum)
            observations[index] = {'visible_pixels': int(visible.sum()), 'offscreen_pixels': missing,
                                   'wrong_pixels': wrong, 'worst_source_error': maximum}
        keep = not reasons
        if keep:
            accepted[cy, cx] = True
        components.append({'component': label, 'pixels': pixels, 'accepted': keep,
                           'reasons': sorted(reasons), 'worst_source_error': worst,
                           'source_observations': observations})
    report = {
        'enabled': True, 'connectivity': 8, 'shows': shows,
        'proposed_components': len(components), 'proposed_pixels': int(added.sum()),
        'accepted_components': sum(row['accepted'] for row in components),
        'accepted_pixels': int(accepted.sum()),
        'rejected_components': sum(not row['accepted'] for row in components),
        'rejected_pixels': int((added & ~accepted).sum()),
        'worst_source_error': max((row['worst_source_error'] for row in components
                                   if row['worst_source_error'] is not None), default=None),
        'components': components,
    }
    return accepted, report


def _fixed_run(frames, entries, run, spots, shows, max_wrong, retain_prior_alpha,
               validate_added_components):
    shape = frames.shape[1:3]
    pooled = extract.union_over_hold(entries, [run], spots, shape)
    at = {entry[0]: entry for entry in pooled}
    home = extract.home_of(run, at, frames)
    _, hx, hy, hw, hh, old_alpha = at[home]
    old_rgb = frames[home, hy:hy + hh, hx:hx + hw]
    seats, old_identity = {}, {}
    for index in run:
        px, py, residual = extract.fit(frames[index], old_rgb, old_alpha,
                                      at[index][1], at[index][2])
        if (not np.isfinite(residual) or px < 0 or py < 0
                or px + hw > shape[1] or py + hh > shape[0]):
            raise GeometryRefusal('legacy state has no whole-frame placement',
                                  original_home=home, frame=index)
        seats[index] = (px, py)
        old_identity[index] = _identity(frames[index], old_rgb, old_alpha, px, py, shows)

    raw_at = {entry[0]: entry for entry in entries}
    try:
        raw_entries = [raw_at[index] for index in run]
        origin, alpha = (_unbounded_pool(raw_entries, seats, (hx, hy)) if validate_added_components
                         else pool_in_source(raw_entries, seats, (hx, hy), shape))
    except GeometryRefusal as error:
        error.details['original_home'] = home
        raise
    if retain_prior_alpha:
        # A missing raw detection is not evidence against already-held coverage.
        # Unite both positive masks in the unchanged original's coordinates.
        raw_x, raw_y = origin
        raw_h, raw_w = alpha.shape
        left, top = min(hx, raw_x), min(hy, raw_y)
        right, bottom = max(hx + hw, raw_x + raw_w), max(hy + hh, raw_y + raw_h)
        joined = np.zeros((bottom - top, right - left), bool)
        joined[hy - top:hy - top + hh, hx - left:hx - left + hw] |= old_alpha
        joined[raw_y - top:raw_y - top + raw_h, raw_x - left:raw_x - left + raw_w] |= alpha
        origin, alpha = (left, top), joined
    component_validation = {'enabled': False}
    if validate_added_components:
        prior = np.zeros(alpha.shape, bool)
        prior[hy - origin[1]:hy - origin[1] + hh,
              hx - origin[0]:hx - origin[0] + hw] = old_alpha
        accepted, component_validation = _validated_components(
            frames, home, alpha & ~prior, origin, seats, (hx, hy), run, shows)
        alpha = prior | accepted
        # Rejected offscreen proposals have no source RGB. Crop only their now-empty
        # exterior; all legacy source coordinates and physical translations survive.
        left, top = max(0, origin[0]), max(0, origin[1])
        right = min(shape[1], origin[0] + alpha.shape[1])
        bottom = min(shape[0], origin[1] + alpha.shape[0])
        alpha = alpha[top - origin[1]:bottom - origin[1], left - origin[0]:right - origin[0]]
        origin = (left, top)
    x, y = origin
    h, w = alpha.shape
    rgb = frames[home, y:y + h, x:x + w].copy()
    old_source_mask = np.zeros(shape, bool)
    old_source_mask[hy:hy + hh, hx:hx + hw] = old_alpha
    overlap = alpha & old_source_mask[y:y + h, x:x + w]
    added = alpha & ~old_source_mask[y:y + h, x:x + w]
    shift_x, shift_y = x - hx, y - hy
    placements, identity, added_stats = {}, {}, {}
    for index in run:
        old_x, old_y = seats[index]
        px, py = old_x + shift_x, old_y + shift_y
        evidence = _identity(frames[index], rgb, alpha, px, py, shows)
        newly_included = _new_alpha_stats(frames[index], rgb, added, px, py, shows)
        if evidence['wrong'] > max_wrong:
            raise GeometryRefusal('expanded alpha changes drawing at fixed placement',
                                  original_home=home, frame=index,
                                  wrong=evidence['wrong'], budget=max_wrong,
                                  old_wrong=old_identity[index]['wrong'],
                                  new_alpha_wrong=newly_included['wrong'],
                                  visible=evidence['visible'])
        placements[index], identity[index], added_stats[index] = (px, py), evidence, newly_included
    diagnostic = {
        'run': list(run), 'home': home, 'original_home': home,
        'original_source_origin': [hx, hy], 'source_origin': list(origin),
        'crop_origin_delta': [shift_x, shift_y],
        'physical_translation_unchanged': True,
        'retain_prior_alpha': retain_prior_alpha,
        'validate_added_components': validate_added_components,
        'added_component_validation': component_validation,
        'legacy_placements': {index: list(seats[index]) for index in run},
        'old_alpha_pixels': int(old_alpha.sum()), 'new_alpha_pixels': int(alpha.sum()),
        'added_alpha_pixels': int(added.sum()),
        'removed_alpha_pixels': int(old_alpha.sum() - overlap.sum()),
        'old_identity': old_identity, 'identity': identity, 'new_alpha_identity': added_stats,
    }
    return rgb, alpha, placements, diagnostic


def states_in_fixed_coordinates(frames, entries, runs, spots, *,
                                shows=extract.SHOWS, max_wrong=extract.WRONG,
                                retain_prior_alpha=False, validate_added_components=False):
    """Re-pool raw masks without changing a legacy selected source or translation.

    The legacy camera union is used ONLY to reproduce home selection and integer
    fits. Output alpha comes from raw masks inverse-mapped by those exact fits.
    Identity failure or missing source data refuses the whole supplied run. The
    caller may split within established boundaries; this control never does so.
    With retain_prior_alpha, missing raw detections cannot erase inherited alpha;
    both silhouettes are positive evidence on the same unchanged source drawing.
    Optional added-component validation accepts an entire new 8-connected component
    only when all its pixels remain visible and within ``shows`` source RGB codes
    in every run member. It requires prior-alpha retention and never refits.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint16:
        raise ValueError('frames must be N,H,W,3 uint16 originals')
    spots = np.asarray(spots, dtype=np.float64)
    if spots.shape != (len(frames), 2) or not np.isfinite(spots).all():
        raise ValueError('spots must contain one finite camera position per original')
    if shows < 0 or max_wrong < 0:
        raise ValueError('identity budgets must be nonnegative')
    if validate_added_components and not retain_prior_alpha:
        raise ValueError('added component validation requires retain_prior_alpha')
    height, width = frames.shape[1:3]
    at = {}
    for entry in entries:
        index, x, y, w, h, alpha = entry
        if (index in at or index < 0 or index >= len(frames) or x < 0 or y < 0
                or x + w > width or y + h > height or alpha.shape != (h, w)
                or alpha.dtype != bool or not alpha.any()):
            raise ValueError('entries must be unique nonempty source-bounded boolean masks')
        at[index] = entry
    membership = [index for run in runs for index in run]
    if len(set(membership)) != len(membership) or any(index not in at for index in membership):
        raise ValueError('runs must contain unique frame IDs with raw entries')
    result = GeometryResult()
    for run in runs:
        if not run:
            raise ValueError('empty run')
        if len(run) == 1:
            index, x, y, w, h, alpha = at[run[0]]
            rgb = frames[index, y:y + h, x:x + w].copy()
            seats = {index: (x, y)}
            diagnostic = {'run': list(run), 'home': index, 'original_home': index,
                          'original_source_origin': [x, y], 'source_origin': [x, y],
                          'crop_origin_delta': [0, 0], 'physical_translation_unchanged': True,
                          'retain_prior_alpha': retain_prior_alpha,
                          'validate_added_components': validate_added_components,
                          'added_component_validation': ({'enabled': True, 'connectivity': 8,
                              'shows': shows, 'proposed_components': 0, 'proposed_pixels': 0,
                              'accepted_components': 0, 'accepted_pixels': 0,
                              'rejected_components': 0, 'rejected_pixels': 0,
                              'worst_source_error': None, 'components': []}
                              if validate_added_components else {'enabled': False}),
                          'legacy_placements': {index: [x, y]},
                          'old_alpha_pixels': int(alpha.sum()), 'new_alpha_pixels': int(alpha.sum()),
                          'added_alpha_pixels': 0, 'removed_alpha_pixels': 0,
                          'old_identity': {}, 'identity': {index: {'mean_error': 0.,
                              'wrong': 0, 'visible': int(alpha.sum())}},
                          'new_alpha_identity': {index: {'visible': 0, 'wrong': 0}}}
        else:
            try:
                rgb, alpha, seats, diagnostic = _fixed_run(frames, entries, run, spots,
                                                          shows, max_wrong, retain_prior_alpha,
                                                          validate_added_components)
            except GeometryRefusal as error:
                result.refusals.append({'run': list(run), 'attempts': [
                    {'reason': error.reason, **error.details}]})
                continue
        number = len(result.states)
        result.states.append((rgb, alpha.astype(np.uint8)))
        for index in run:
            px, py = seats[index]
            result.placements.append({'frame': index, 'state': number, 'x': px, 'y': py,
                                      'error': round(diagnostic['identity'][index]['mean_error'], 3)})
        result.diagnostics.append(diagnostic)
    result.placements.sort(key=lambda item: item['frame'])
    return result
