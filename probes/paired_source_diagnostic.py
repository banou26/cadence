"""Joint-context source-pair diagnostics, never a rendered coefficient update.

Side zero is the canonical query texel at the target screen position; side one
is the different canonical texel at that same screen position in the held source.
Geometry, original visibility and any fold-specific noise correction are caller
inputs. This module neither registers pixels nor estimates grain or selects a
winning hypothesis. A supplied corrected signal is not certified clean.
"""
from collections import Counter

import numpy as np

from probes.source_context_diagnostic import _fit_batches, _statistics


SIDE_NAMES = ('query', 'donor')
COMBINATIONS = {'OO': ('opaque', 'opaque'), 'FO': ('profile', 'opaque'),
                'OF': ('opaque', 'profile'), 'FF': ('profile', 'profile')}
CURVATURE_CUTOFF = 1e-18


def _indices(values, count, length, name):
    value = np.asarray(values)
    if (value.shape != (count,) or value.dtype.kind not in 'iu'
            or (value < 0).any() or (value >= length).any()):
        raise ValueError(name+' must be one valid integer observation index per pair')
    return value.astype(np.int64)


def _validate_geometry(background, visible, source_ids, drawing_ids, source_indices, target_indices):
    b, valid = np.asarray(background), np.asarray(visible)
    if (b.ndim != 4 or b.shape[1] != 2 or b.shape[-1] != 3 or b.shape[2] < 2
            or b.dtype.kind not in 'fiu' or not np.isfinite(b).all()
            or ((b < 0) | (b > 255)).any() or valid.shape != b.shape[:-1] or valid.dtype != bool):
        raise ValueError('finite bounded N,2,T,3 background and original boolean N,2,T visibility required')
    n, _, times, _ = b.shape
    ids, identities = np.asarray(source_ids), np.asarray(drawing_ids)
    if (ids.shape != (times,) or ids.dtype.kind not in 'iu' or (ids < 0).any()
            or (ids > np.iinfo(np.int64).max).any()
            or not np.all(ids[:-1] < ids[1:])):
        raise ValueError('chronological distinct nonnegative int64-range source IDs required')
    if (identities.shape != (times,) or identities.dtype.kind != 'U'
            or any(not value.strip() for value in identities.tolist())):
        raise ValueError('one nonempty string drawing identity per original source required')
    source = _indices(source_indices, n, times, 'source_indices')
    target = _indices(target_indices, n, times, 'target_indices')
    ids = ids.astype(np.int64)
    if (not np.all(target > source) or not np.all(ids[target]-ids[source] == 1)
            or np.any(identities[source] != identities[target])):
        raise ValueError('adjacent chronological original sources with the same artwork required')
    same_art = identities[None, :] == identities[target, None]
    if np.any(valid & ~same_art[:, None, :]):
        raise ValueError('visible source equations must belong to the pair drawing identity')
    return b.astype(np.float64), valid, ids, identities, source, target


def _exclusion(b, visible, source, target):
    count = len(b)
    excluded = np.zeros((count, b.shape[2]), bool)
    available = np.ones(count, bool)
    reasons = []
    for row, (s, t) in enumerate(zip(source, target)):
        missing = []
        for side, index, label in ((0, t, 'query_target'), (1, s, 'donor_source'),
                                  (1, t, 'donor_target_context')):
            if not visible[row, side, index]:
                missing.append('missing_'+label+'_observation')
        reasons.append(missing)
        if missing:
            available[row] = False
            continue
        matches = np.all(b[row] == b[row, :, t, None, :], axis=-1)
        excluded[row] = np.any(matches & visible[row], axis=0)
    return dict(held_excluded=excluded, source_evidence_available=available,
                unavailable_reasons=reasons)


def compute_held_exclusion(background, visible, *, source_ids, drawing_ids,
                           source_indices, target_indices):
    """Compute the joint original-background holdout before nuisance correction.

Return boolean ``held_excluded`` (N,T), ``source_evidence_available`` (N), and
per-row reason lists. H is the union of each canonical texel's exact target-time
background context, restricted to original same-art visibility. Missing query
target, held donor, or donor-at-target context makes the row unavailable with an
all-false placeholder H. That placeholder must not be used as a training fold.
"""
    b, valid, _, _, source, target = _validate_geometry(background, visible,
        source_ids, drawing_ids, source_indices, target_indices)
    return _exclusion(b, valid, source, target)


def _sse(residual, precision):
    values = np.asarray(residual, np.float64).reshape(-1, 3)
    result = float(np.einsum('ni,ij,nj->', values, precision, values))
    if not np.isfinite(result) or result < 0:
        raise ValueError('paired source quadratic exceeded finite nonnegative arithmetic')
    return result


def _prediction(fit, background, model):
    return fit['opaque'].copy() if model == 'opaque' else fit['p']+(1-fit['alpha'])*background


def _prediction_radius(fit, background, prediction, precision, model):
    if model == 'opaque':
        squared = 2*fit['opaque_gap_bound']/fit['count']
    else:
        delta = background/255-fit['mean_b']
        leverage = 1/fit['count']+float(delta@precision@delta)/fit['variance_b']
        squared = 2*fit['gap_bound']*leverage
    # Training convex gaps bound displacement in the prediction metric. The
    # Schur-complement leverage carries that bound to this held background.
    formation = 32*np.finfo(float).eps*(np.abs(prediction)+background+1)
    radius = float(255*np.sqrt(max(0., squared))
                   +np.sqrt(_sse(formation, np.abs(precision))))
    if not np.isfinite(radius):
        raise ValueError('paired source prediction allowance is not finite')
    return radius


def _side_result(fit, background, corrected, visible, excluded, correction_available,
                 endpoint, precision):
    train, held = visible & ~excluded, visible & excluded
    held_complete = bool(correction_available[held].all())
    result = {}
    for model in ('opaque', 'profile'):
        train_prediction = (np.broadcast_to(fit['opaque'], (int(train.sum()), 3))
            if model == 'opaque' else fit['p']+(1-fit['alpha'])*background[train])
        held_prediction = (np.broadcast_to(fit['opaque'], (int(held.sum()), 3))
            if model == 'opaque' else fit['p']+(1-fit['alpha'])*background[held])
        prediction = _prediction(fit, background[endpoint], model)
        result[model] = dict(alpha=1. if model == 'opaque' else fit['alpha'],
            premultiplied_bgr=fit['opaque' if model == 'opaque' else 'p'].tolist(),
            training_sse=_sse(train_prediction-corrected[train], precision),
            held_sse=_sse(held_prediction-corrected[held], precision) if held_complete else None,
            endpoint_prediction_bgr=prediction.tolist(),
            endpoint_residual_bgr=(prediction-corrected[endpoint]).tolist(),
            endpoint_sse=_sse(prediction-corrected[endpoint], precision),
            endpoint_prediction_metric_radius=_prediction_radius(fit, background[endpoint], prediction, precision, model))
    return dict(fits=result, held_corrected_complete=held_complete,
        held_corrected_count=int(np.count_nonzero(held & correction_available)),
        endpoint_in_training=bool(train[endpoint]),
        normalized_convex_gap=fit['normalized_convex_gap'])


def _paired_scores(side_results, observed_difference, precision):
    combinations = {}
    eps = np.finfo(float).eps
    for name, (query_model, donor_model) in COMBINATIONS.items():
        query = side_results['query']['fits'][query_model]
        donor = side_results['donor']['fits'][donor_model]
        qp = np.asarray(query['endpoint_prediction_bgr'])
        sp = np.asarray(donor['endpoint_prediction_bgr'])
        predicted = qp-sp
        residual = observed_difference-predicted
        cost = _sse(residual, precision)
        radius = query['endpoint_prediction_metric_radius']+donor['endpoint_prediction_metric_radius']
        formation = 64*eps*(np.abs(observed_difference)+np.abs(qp)+np.abs(sp)+1)
        radius += np.sqrt(_sse(formation, np.abs(precision)))
        roundoff = 256*eps*max(1., _sse(np.abs(residual), np.abs(precision)))
        allowance = 2*np.sqrt(max(0., cost))*radius+radius**2+roundoff
        if not np.isfinite(allowance):
            raise ValueError('paired source cost allowance is not finite')
        combinations[name] = dict(paired_sse=cost, residual_bgr=residual.tolist(),
            predicted_difference_bgr=predicted.tolist(), arithmetic_allowance=float(allowance))
    for result in combinations.values():
        result['difference_from_OO'] = result['paired_sse']-combinations['OO']['paired_sse']
        result['difference_arithmetic_allowance'] = (result['arithmetic_allowance']
            +combinations['OO']['arithmetic_allowance'])
    changes = {}
    for side in SIDE_NAMES:
        fits = side_results[side]['fits']
        changes[side] = (np.asarray(fits['profile']['endpoint_prediction_bgr'])
            -np.asarray(fits['opaque']['endpoint_prediction_bgr']))
    direct = -2*float(changes['query']@precision@changes['donor'])
    from_losses = sum(sign*combinations[name]['paired_sse']
                      for name, sign in (('FF', 1), ('OO', 1), ('FO', -1), ('OF', -1)))
    dot_roundoff = 256*eps*max(1., float(np.abs(changes['query'])@np.abs(precision)@np.abs(changes['donor'])))
    allowance = float(sum(row['arithmetic_allowance'] for row in combinations.values())+dot_roundoff)
    if abs(direct-from_losses) > allowance:
        raise ValueError('paired interaction identity exceeds its numerical allowance')
    sign = 'positive' if direct > allowance else 'negative' if direct < -allowance else 'unresolved'
    return combinations, dict(value=direct, value_from_losses=from_losses,
        arithmetic_allowance=allowance, sign=sign,
        formula='L_FF+L_OO-L_FO-L_OF=-2*delta_query.T@W@delta_donor',
        submodularity_assumed=False)


def analyze_paired_sources(background, corrected, visible, precision, *, source_ids,
                           drawing_ids, source_indices, target_indices,
                           held_excluded=None, correction_available=None):
    """Refit local O/F hypotheses under joint context exclusion and score all four.

Inputs B/corrected are N,2,T,3 and original visibility is boolean N,2,T. Index
vectors have length N; source IDs and drawing IDs describe the T original times.
``corrected`` must already reflect this row's fold-specific nuisance operation,
or be explicitly interpreted by the caller as an uncorrected noisy proxy. Values
outside 0..255 are accepted and never clipped. No correction is inferred here.

Optional boolean ``held_excluded`` (N,T) must exactly match recomputed H.
``correction_available`` (N,2,T) defaults to all true as a caller contract, not a
clean-signal assertion. Missing corrections on original training observations or
the two scored endpoints make the pair unavailable. Other excluded observations
need no correction for paired scoring; their whole-held-set SSE becomes null.

Return JSON-ready ``points`` with availability, per-side train/held/endpoint
losses, OO/FO/OF/FF paired losses and signed interaction. Numerical allowances
include existing solver convex gaps and prediction leverage, not noise variance
or calibrated confidence. No minimum-loss winner, update or native gate is returned.
"""
    b, valid, ids, identities, source, target = _validate_geometry(background, visible,
        source_ids, drawing_ids, source_indices, target_indices)
    image, w = np.asarray(corrected), np.asarray(precision)
    if (image.shape != b.shape or image.dtype.kind not in 'fiu' or not np.isfinite(image).all()):
        raise ValueError('finite N,2,T,3 corrected source values required')
    if (w.shape != (3, 3) or w.dtype.kind not in 'fiu' or not np.isfinite(w).all()
            or not np.allclose(w, w.T, rtol=1e-12, atol=1e-12)
            or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('finite symmetric positive-definite BGR precision required')
    image, w = image.astype(np.float64), w.astype(np.float64)
    availability = np.ones(valid.shape, bool) if correction_available is None else np.asarray(correction_available)
    if availability.shape != valid.shape or availability.dtype != bool:
        raise ValueError('boolean N,2,T correction availability required')
    exclusion = _exclusion(b, valid, source, target)
    excluded = exclusion['held_excluded']
    if held_excluded is not None:
        supplied = np.asarray(held_excluded)
        if supplied.shape != excluded.shape or supplied.dtype != bool or not np.array_equal(supplied, excluded):
            raise ValueError('supplied nuisance fold differs from joint original-background context exclusion')
    points, jobs, job_rows = [], [], []
    for row, (s, t) in enumerate(zip(source, target)):
        reasons = list(exclusion['unavailable_reasons'][row])
        point = dict(pair_index=row, source_index=int(s), target_index=int(t),
            source_id=int(ids[s]), target_id=int(ids[t]), drawing_id=str(identities[t]),
            excluded_source_ids=ids[excluded[row]].tolist(),
            status='unavailable', unavailable_reasons=reasons, sides={}, combinations=None, interaction=None)
        points.append(point)
        if reasons:
            continue
        side_jobs = []
        for side, name in enumerate(SIDE_NAMES):
            train, held = valid[row, side] & ~excluded[row], valid[row, side] & excluded[row]
            backgrounds = b[row, side, train]
            endpoint = t if side == 0 else s
            contexts = len(np.unique(backgrounds, axis=0))
            stat = _statistics(backgrounds, image[row, side, train], w) if train.any() else None
            point['sides'][name] = dict(original_visible_count=int(valid[row, side].sum()),
                training_source_ids=ids[train].tolist(), held_source_ids=ids[held].tolist(),
                training_count=int(train.sum()), training_context_count=contexts,
                normalized_background_variance=stat[3] if stat is not None else None,
                endpoint_source_id=int(ids[endpoint]), endpoint_in_training=bool(train[endpoint]))
            if not train.any():
                reasons.append(name+'_no_training_observations')
            elif contexts < 2:
                reasons.append(name+'_training_rank_loss')
            elif stat[3] <= CURVATURE_CUTOFF:
                reasons.append(name+'_training_numerically_unresolved')
            if not availability[row, side, train].all():
                reasons.append(name+'_training_correction_unavailable')
            if not availability[row, side, endpoint]:
                reasons.append(name+'_endpoint_correction_unavailable')
            side_jobs.append(stat)
        if reasons:
            continue
        job_rows.append((row, len(jobs)))
        jobs.extend(side_jobs)
    fitted = _fit_batches(jobs, w)
    for row, start in job_rows:
        point = points[row]
        for side, name in enumerate(SIDE_NAMES):
            result = _side_result(fitted[start+side], b[row, side], image[row, side],
                valid[row, side], excluded[row], availability[row, side],
                target[row] if side == 0 else source[row], w)
            point['sides'][name].update(result)
        difference = image[row, 0, target[row]]-image[row, 1, source[row]]
        combinations, interaction = _paired_scores(point['sides'], difference, w)
        point.update(status='available', corrected_observed_difference_bgr=difference.tolist(),
                     combinations=combinations, interaction=interaction)
    counts = Counter(reason for point in points for reason in point['unavailable_reasons'])
    return dict(schema='joint_context_paired_source_diagnostic_v1', points=points,
        summary=dict(pairs=len(points), available=sum(p['status'] == 'available' for p in points),
            unavailable=sum(p['status'] != 'available' for p in points),
            unavailable_reasons=dict(sorted(counts.items())), fitted_local_profiles=len(fitted)),
        hypothesis_order=list(COMBINATIONS), winner_selected=False, output_modified=False,
        correction_available_defaulted=correction_available is None,
        limitations=['Fixed-screen query/donor registration and independent original visibility are caller contracts.',
            'Fold-specific corrected RGB and nuisance donor exclusions must be independently verified by the caller.',
            'Source-context exclusion does not establish independent noise or a correct opacity interpretation.',
            'The held donor endpoint can remain a training sample; it is not labeled an independent validation target.',
            'Numerical allowances concern solver and arithmetic displacement, not noise or statistical confidence.',
            'Arithmetic inflation is conservative but is not an interval-arithmetic proof.',
            'This is local hypothesis diagnosis, not cross-validation of the full spatial renderer.',
            'Adjacent same-art source pairs do not cover every midpoint offset or redraw-transition interval.'])
