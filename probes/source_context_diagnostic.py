"""Source-only, exact-background holdouts for archived profile decisions.

The outputs describe conditional predictive stability, not opacity certainty or
independent samples. The supplied nuisance prediction and BGR precision remain
fixed across folds. No renderer, candidate gate, or fixture truth is consulted.
"""
from collections import Counter

import numpy as np

from cadence.covariance_integer_drawing import _solve_blocks
from cadence.occupancy_graph import _opaque_colors


def _validate(background, corrected, visible, precision, source_ids):
    b, image, valid, w = map(np.asarray, (background, corrected, visible, precision))
    if (b.ndim != 3 or b.shape[-1] != 3 or image.shape != b.shape
            or valid.shape != b.shape[:2] or valid.dtype != bool
            or b.dtype.kind not in 'fiu' or image.dtype.kind not in 'fiu'
            or not np.isfinite(b).all() or not np.isfinite(image).all()
            or np.any((b < 0) | (b > 255))):
        raise ValueError('finite N,T,3 background/corrected arrays and boolean visibility required')
    if (w.shape != (3, 3) or w.dtype.kind not in 'fiu' or not np.isfinite(w).all()
            or not np.allclose(w, w.T, rtol=1e-12, atol=1e-12)
            or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('finite symmetric positive-definite BGR precision required')
    ids = np.arange(b.shape[1], dtype=np.int64) if source_ids is None else np.asarray(source_ids)
    if (ids.shape != (b.shape[1],) or ids.dtype.kind not in 'iu'
            or len(np.unique(ids)) != len(ids) or (ids < 0).any()):
        raise ValueError('unique nonnegative integer source IDs required')
    if len(ids) > 1 and not np.all(ids[:-1] < ids[1:]):
        raise ValueError('chronological increasing source IDs required')
    if not valid.any(axis=1).all():
        raise ValueError('each selected texel requires an original visible observation')
    return b.astype(np.float64), image.astype(np.float64), valid, w.astype(np.float64), ids


def _statistics(background, image, precision):
    b, d = background/255, (image-background)/255
    mean_b, mean_d = b.mean(axis=0), d.mean(axis=0)
    cb, cd = b-mean_b, d-mean_d
    return (len(b), mean_b, mean_d,
        float(np.einsum('ni,ij,nj->', cb, precision, cb)),
        float(np.einsum('ni,ij,nj->', cd, precision, cd)),
        float(np.einsum('ni,ij,nj->', cb, precision, cd)))


def _fit_batches(statistics, precision):
    fitted = []
    for start in range(0, len(statistics), 4096):
        values = statistics[start:start+4096]
        n, b, d, vb, vd, bd = (np.asarray([row[k] for row in values]) for k in range(6))
        zeros = np.zeros(len(n))
        alpha, p, loss = _solve_blocks(n, b, d, vb, vd, bd, zeros, zeros, precision)
        opaque = _opaque_colors(b+d, precision)
        residual = p-alpha[:, None]*b-d
        gp = n[:, None]*(residual@precision)
        ga = -np.sum(gp*b, axis=1)+alpha*vb+bd
        vertex_min = np.minimum(0, ga+np.minimum(gp, 0).sum(axis=1))
        gap = np.maximum(np.sum(gp*p, axis=1)+ga*alpha-vertex_min, 0)/n
        opaque_gradient = n[:, None]*((opaque-b-d)@precision)
        opaque_gap = np.maximum(np.sum(opaque_gradient*opaque, axis=1)
            -np.minimum(opaque_gradient, 0).sum(axis=1), 0)
        scale = n*np.square(1+np.abs(b).sum(axis=1)+np.abs(d).sum(axis=1))
        scale += np.abs(vb)+np.abs(vd)+2*np.abs(bd)
        gap_roundoff = 512*np.finfo(np.float64).eps*np.maximum(1., scale)*max(1., np.abs(precision).sum())
        if not np.isfinite(gap).all() or (gap > 1e-8).any():
            raise ValueError('physical source fit failed the existing convex stationarity tolerance')
        for index in range(len(n)):
            fitted.append(dict(alpha=float(alpha[index]), p=255*p[index],
                opaque=255*opaque[index], train_sse=float(loss[index]*255**2),
                normalized_convex_gap=float(gap[index]), count=int(n[index]),
                mean_b=b[index], variance_b=float(vb[index]),
                gap_bound=float(gap[index]*n[index]+gap_roundoff[index]),
                opaque_gap_bound=float(opaque_gap[index]+gap_roundoff[index])))
    return fitted


def _sse(residual, precision):
    return float(np.einsum('ni,ij,nj->', residual, precision, residual))


def _arithmetic_allowance(first, second, held_b, held_image, fitted, precision):
    scale = np.einsum('ni,ij,nj->', np.abs(first), np.abs(precision), np.abs(first))
    scale += np.einsum('ni,ij,nj->', np.abs(second), np.abs(precision), np.abs(second))
    cost_roundoff = 256*np.finfo(np.float64).eps*max(1., scale)
    delta = held_b/255-fitted['mean_b']
    leverage = 1/fitted['count']+np.einsum('ni,ij,nj->n', delta, precision, delta)/fitted['variance_b']
    # Convex gap bounds training prediction displacement. The Schur complement
    # maps it to held-background displacement, including weak-contrast leverage.
    profile_radius = 255*np.sqrt(2*fitted['gap_bound']*leverage.sum())
    opaque_radius = 255*np.sqrt(2*fitted['opaque_gap_bound']*len(held_b)/fitted['count'])
    eps = np.finfo(np.float64).eps
    for label, residual, radius in (('p', first, profile_radius), ('opaque', second, opaque_radius)):
        formation = 32*eps*(np.abs(fitted[label])+held_b+np.abs(held_image)+1)
        radius += np.sqrt(np.einsum('ni,ij,nj->', formation, np.abs(precision), formation))
        cost_roundoff += 2*np.sqrt(max(0., _sse(residual, precision)))*radius+radius**2
    return float(cost_roundoff)


def _rank_three_family(background, fitted_color, held_b, held_image, precision):
    # With one training background, every optimal prediction z shares the same
    # physical family P=z-(1-alpha)B. Alpha=1 is always in that family.
    low = 0.
    for b, z in zip(background, fitted_color):
        if z > b and b < 255:
            low = max(low, (z-b)/(255-b))
        elif z < b and b > 0:
            low = max(low, (b-z)/b)
    low = float(np.clip(low, 0, 1))
    difference = held_b-background
    residual = fitted_color-held_image
    curvature = _sse(difference, precision)
    linear = float(np.einsum('ni,ij,nj->', residual, precision, difference))
    upper_t = 1-low
    minimizer = float(np.clip(-linear/curvature, 0, upper_t)) if curvature > 0 else 0.
    endpoint = [_sse(residual+t*difference, precision) for t in (0., upper_t)]
    minimum = _sse(residual+minimizer*difference, precision)
    return dict(alpha_interval=[low, 1.], held_sse_range=[minimum, max(endpoint)],
        held_prediction_maximum_channel_width=float(np.max(np.abs(upper_t*difference))))


def analyze_source_contexts(background, corrected, visible, precision, *, source_ids=None):
    """Analyze all supplied texels without selecting them by output error.

    Inputs are N,T,3 BGR code arrays, N,T visibility and one fixed SPD metric.
    Exact numeric BGR equality defines contexts; no quantization or tolerance is
    applied. Every context is held out as a complete group. Matched opaque and
    physical fractional fits use only the remaining corrected observations.
    Rank-three folds report the optimal alpha family, not an arbitrary alpha.

    Returned strict preferences use only held-context SSE and convex-gap plus
    floating-point allowance, not perceptual thresholds or significance claims.
    Persistent grain correlated with background can pass every holdout.
    """
    b, image, valid, w, ids = _validate(background, corrected, visible, precision, source_ids)
    points, jobs, job_indices = [], [], []
    for index in range(len(b)):
        selected = valid[index]
        bg, corrected_i, source = b[index, selected], image[index, selected], ids[selected]
        unique, groups, counts = np.unique(bg, axis=0, return_inverse=True, return_counts=True)
        centered = bg-bg.mean(axis=0)
        excitation = np.einsum('ni,ij,nj->n', centered, w, centered)
        total = float(excitation.sum())
        group_excitation = np.bincount(groups, weights=excitation, minlength=len(unique))
        point = dict(source_ids=source.tolist(), observed_count=len(bg), exact_context_count=len(unique),
            excitation_code_squared=total,
            maximum_view_excitation_fraction=float(excitation.max()/total) if total > 0 else None,
            maximum_context_excitation_fraction=float(group_excitation.max()/total) if total > 0 else None,
            view_excitation_participation=float(total**2/np.square(excitation).sum()) if total > 0 else None,
            context_excitation_participation=float(total**2/np.square(group_excitation).sum()) if total > 0 else None,
            contexts=[])
        points.append(point)
        full_index = len(jobs)
        jobs.append(_statistics(bg, corrected_i, w))
        point_jobs = []
        for group in range(len(unique)):
            held = groups == group
            fold = dict(background_bgr=unique[group].tolist(), source_ids=source[held].tolist(),
                held_count=int(counts[group]), training_count=int((~held).sum()),
                training_context_count=len(unique)-1, rank_loss=len(unique) <= 2,
                excitation_fraction=float(group_excitation[group]/total) if total > 0 else None)
            point['contexts'].append(fold)
            train_index = None
            if (~held).any():
                train_index = len(jobs)
                jobs.append(_statistics(bg[~held], corrected_i[~held], w))
            point_jobs.append((train_index, held))
        job_indices.append((full_index, point_jobs, bg, corrected_i))
    fitted = _fit_batches(jobs, w)
    for point, (full_index, point_jobs, bg, corrected_i) in zip(points, job_indices):
        full = fitted[full_index]
        full_prediction = full['p']+(1-full['alpha'])*bg
        full_residual = full_prediction-corrected_i
        full_resolved = point['exact_context_count'] > 1 and full['variance_b'] > 1e-18
        point.update(full_alpha=full['alpha'] if full_resolved else None,
            full_premultiplied_bgr=full['p'].tolist() if full_resolved else None,
            full_numerically_resolved=full_resolved,
            full_source_sse=_sse(full_residual, w), full_opaque_premultiplied_bgr=full['opaque'].tolist(),
            full_opaque_source_sse=_sse(full['opaque']-corrected_i, w))
        alpha_values, prediction_changes, deltas = [], [], []
        for fold, (train_index, held) in zip(point['contexts'], point_jobs):
            fold.update(profile_alpha=None, profile_premultiplied_bgr=None, profile_held_sse=None,
                opaque_held_sse=None, profile_minus_opaque_held_sse=None, arithmetic_allowance=None,
                profile_strictly_predictive=False, profile_held_prediction_change_maximum=None,
                rank_loss_optimal_family=None, numerically_resolved=False)
            if train_index is None:
                continue
            fit = fitted[train_index]
            held_b, held_image = bg[held], corrected_i[held]
            opaque_residual = fit['opaque']-held_image
            opaque_sse = _sse(opaque_residual, w)
            fold.update(opaque_held_sse=opaque_sse, opaque_premultiplied_bgr=fit['opaque'].tolist(),
                profile_training_sse=fit['train_sse'], normalized_convex_gap=fit['normalized_convex_gap'],
                normalized_background_variance=fit['variance_b'],
                numerically_resolved=not fold['rank_loss'] and fit['variance_b'] > 1e-18)
            if fold['rank_loss']:
                family = _rank_three_family(bg[~held][0], fit['opaque'], held_b, held_image, w)
                family['profile_minus_opaque_held_sse_range'] = [value-opaque_sse for value in family['held_sse_range']]
                fold['rank_loss_optimal_family'] = family
                continue
            if not fold['numerically_resolved']:
                continue
            prediction = fit['p']+(1-fit['alpha'])*held_b
            residual = prediction-held_image
            profile_sse = _sse(residual, w)
            delta = profile_sse-opaque_sse
            allowance = _arithmetic_allowance(residual, opaque_residual, held_b, held_image, fit, w)
            change = float(np.max(np.abs(prediction-full_prediction[held])))
            fold.update(profile_alpha=fit['alpha'], profile_premultiplied_bgr=fit['p'].tolist(),
                profile_held_sse=profile_sse, profile_minus_opaque_held_sse=delta,
                arithmetic_allowance=allowance, profile_strictly_predictive=delta < -allowance,
                profile_held_prediction_change_maximum=change)
            alpha_values.append(fit['alpha'])
            prediction_changes.append(change)
            deltas.append(delta)
        informative = all(row['numerically_resolved'] for row in point['contexts'])
        prefer = all(row['profile_strictly_predictive'] for row in point['contexts'])
        point.update(rank_loss_fold_count=sum(row['rank_loss'] for row in point['contexts']),
            full_rank_fold_count=sum(not row['rank_loss'] for row in point['contexts']),
            numerically_resolved_fold_count=len(alpha_values),
            leave_context_alpha_range=[min(alpha_values), max(alpha_values)] if alpha_values else None,
            leave_context_maximum_alpha_change=max(abs(value-full['alpha']) for value in alpha_values) if alpha_values else None,
            leave_context_maximum_prediction_change=max(prediction_changes) if prediction_changes else None,
            identifiable_fold_sse_difference_range=[min(deltas), max(deltas)] if deltas else None,
            all_contexts_informative=informative, all_contexts_prefer_profile=prefer,
            all_contexts_strictly_predictive=informative and prefer)
    summary = dict(texels=len(points), source_observations=int(valid.sum()),
        exact_context_count_histogram=dict(sorted(Counter(str(row['exact_context_count']) for row in points).items(), key=lambda item: int(item[0]))),
        contexts=sum(len(row['contexts']) for row in points),
        rank_loss_folds=sum(row['rank_loss_fold_count'] for row in points),
        texels_with_rank_loss=sum(row['rank_loss_fold_count'] > 0 for row in points),
        all_contexts_strictly_predictive=sum(row['all_contexts_strictly_predictive'] for row in points),
        maximum_normalized_convex_gap=max((row['normalized_convex_gap'] for row in fitted), default=0.))
    return dict(points=points, summary=summary,
        limitations=['Exact background equality is not statistical independence.',
            'Nuisance predictions and covariance remain fixed rather than cross-fitted in each context fold.',
            'Persistent background-correlated grain can pass every held-context comparison.',
            'Rank-loss alpha families contain the opaque endpoint; no unique fractional prediction is claimed.',
            'Normalized background variance must exceed the existing solver curvature cutoff 1e-18.',
            'Strict SSE allowance includes convex-gap and floating-point arithmetic displacement, not noise confidence.',
            'Arithmetic inflation is a conservative numerical allowance, not an interval-arithmetic proof.',
            'No novel-background error, opacity truth, source motion or renderer quality is evaluated.'])
