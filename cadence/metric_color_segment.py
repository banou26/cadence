"""Covariance-aware donor uncertainty for the frozen local palette prior.

Only the uncertainty propagated from a donor to a recipient changes. The
original box eligibility, finite palette, alpha-profile solver and emitted
source-cost caps are reused unchanged. This is not a probabilistic confidence
bound or a claim that the supplied local palette contains all artwork colors.
"""
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from .conditioned_drawing import ConditionedDrawingResult
from .covariance_integer_drawing import _quadratic, _solve_blocks
from .foreground_cohort import _color_envelopes, _half_sse_gap
from .inverse_drawing import _readonly
from .local_color_segment import (LocalColorSegmentConfig, LocalColorSegmentResult,
    _palette_hypotheses, fit_segment_profile, segment_quadratic)


def metric_color_radius(alpha, foreground, count, mean_b, variance_b, precision, expanded_allowance):
    """Bound foreground W-norm distance from a feasible source-quadratic center.

Use E = original full-SSE allowance + 2 * center half-SSE Frank-Wolfe gap.
Writing u=deltaP-Bbar*deltaAlpha, every feasible donor in that source-cost set
obeys n||u||_W^2 + Vb*deltaAlpha^2 <= E. The numerator of F-Fhat is
u+(Bbar-Fhat)*deltaAlpha, whose squared operator norm is
1/n + ||Bbar-Fhat||_W^2/Vb. Divide by alpha_hat-sqrt(E/Vb) only when positive.
No independent-observation or stochastic coverage assumption is used.
"""
    alpha, count, variance_b, energy = (np.asarray(value, float)
        for value in (alpha, count, variance_b, expanded_allowance))
    foreground, mean_b, w = (np.asarray(value, float) for value in (foreground, mean_b, precision))
    if (alpha.ndim != 1 or any(value.shape != alpha.shape for value in (count, variance_b, energy))
            or foreground.shape != (len(alpha), 3) or mean_b.shape != foreground.shape
            or w.shape != (3, 3) or not all(np.isfinite(value).all()
                for value in (alpha, count, variance_b, energy, foreground, mean_b, w))
            or (alpha < 0).any() or (alpha > 1).any() or (count < 0).any()
            or (variance_b < 0).any() or (energy < 0).any()
            or not np.allclose(w, w.T, rtol=1e-12, atol=1e-14)
            or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('finite compatible donor arrays, physical alpha and positive-definite precision required')
    result = np.full(alpha.shape, np.inf)
    measured = (count > 0) & (variance_b > 0)
    lower = np.full(alpha.shape, -np.inf)
    lower[measured] = alpha[measured]-np.sqrt(energy[measured]/variance_b[measured])
    valid = measured & (lower > 0)
    distance = np.maximum(_quadratic(foreground[valid]-mean_b[valid], w), 0)
    result[valid] = np.sqrt(energy[valid])*np.sqrt(1/count[valid]+distance/variance_b[valid])/lower[valid]
    return result


def box_metric_radius(radii, precision):
    """The old box-vertex bound, without the recipient sqrt(count) factor."""
    radii, w = np.asarray(radii, float), np.asarray(precision, float)
    if (radii.ndim != 2 or radii.shape[1] != 3 or np.isnan(radii).any() or (radii < 0).any()
            or w.shape != (3, 3) or not np.isfinite(w).all()
            or not np.allclose(w, w.T, rtol=1e-12, atol=1e-14)
            or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('nonnegative color boxes and positive-definite precision required')
    finite = np.isfinite(radii).all(axis=1)
    result = np.full(len(radii), np.inf)
    signs = np.asarray(list(product((-1., 1.), repeat=3)))
    vertices = radii[finite, None]*signs
    squared = _quadratic(vertices.reshape(-1, 3), w).reshape(-1, len(signs))
    result[finite] = np.sqrt(np.maximum(squared.max(axis=1), 0))
    return result


def fit_metric_color_segment(conditioned, config=None):
    settings = LocalColorSegmentConfig() if config is None else config
    if not isinstance(conditioned, ConditionedDrawingResult) or not isinstance(settings, LocalColorSegmentConfig):
        raise ValueError('frozen conditioned evidence and local color-segment settings required')
    baseline, stats = conditioned.baseline, conditioned.stats
    shape, size = baseline.alpha.shape, baseline.alpha.size
    if len(shape) != 2 or size > settings.maximum_pixels or not baseline.report['solver']['converged']:
        raise ValueError('bounded canvas and converged conditioned independent baseline required')
    count = np.asarray(stats['count']).ravel()
    energy = np.asarray(stats['noise_energy_sum']).ravel()
    if (not np.array_equal(count.reshape(shape), baseline.observation_count) or not np.isfinite(energy).all()
            or energy.shape != count.shape or (energy < 0).any()):
        raise ValueError('matching original counts and finite conditional marginal energies required')
    report = dict(config=asdict(settings), sources=deepcopy(stats['sources']),
        source_scope='frozen corrected I-B equations; supplied B, visibility and integer same-art coordinates',
        explicit_local_palette_prior=True, donor_opacity_supplied=False, neighboring_alpha_copied=False,
        alpha_averaged=False, original_support_promoted=False, source_images_changed=False,
        original_independent_solver=deepcopy(baseline.report['solver']),
        uncertainty_scope='minimum of deterministic donor ellipsoid and box W-norm bounds; not calibrated confidence',
        uncertainty_revision='joint color/alpha donor ellipsoid only; unchanged donor gates, palette and emission caps',
        native_promoted=False)
    if not energy.any():
        return LocalColorSegmentResult(baseline, baseline, {}, dict(report, active=False,
            reason='zero marginal noise energy: original independent object/arrays reused'))
    w = np.asarray(stats['precision'], float)
    b, d = stats['mean_b'].reshape(-1, 3)*255, stats['mean_d'].reshape(-1, 3)*255
    vb, vd, bd = (stats[key].ravel()*255**2 for key in ('variance_b', 'variance_d', 'covariance'))
    zero = np.zeros(size)
    alpha, p, loss = _solve_blocks(count, b/255, d/255, vb/255**2, vd/255**2, bd/255**2, zero, zero, w)
    p, loss = p*255, loss*255**2
    foreground = np.divide(p, alpha[:, None], out=np.zeros_like(p), where=alpha[:, None] > 0)
    allowance = settings.allowance_factor*energy
    gap = _half_sse_gap(alpha, p, count, b, d, vb, bd, w)
    donor_lower, radii = _color_envelopes(alpha, foreground, count, b, vb, w, allowance+2*gap)
    metric_radii = metric_color_radius(alpha, foreground, count, b, vb, w, allowance+2*gap)
    box_radii = box_metric_radius(radii, w)
    selected_radii = np.minimum(metric_radii, box_radii)
    supported = baseline.supported.ravel()
    donor = (supported & (count >= settings.minimum_views) & (donor_lower > settings.donor_alpha_lower)
             & np.all(radii <= settings.maximum_color_radius, axis=1))
    source_alpha_radius = np.sqrt(np.divide(allowance+2*gap, vb, out=np.full(size, np.inf), where=vb > 0))
    stored_a = baseline.alpha.ravel().astype(float)
    stored_p = baseline.premultiplied.reshape(-1, 3).astype(float)
    def source_cost(a, color):
        residual = color-a[:, None]*b-d
        return np.maximum(count*_quadratic(residual, w)+a*a*vb+2*a*bd+vd, 0)
    baseline_cost = source_cost(stored_a, stored_p)
    magnitude = count*(255**2+_quadratic(b, w)+_quadratic(d, w))+vb+vd+2*np.abs(bd)
    arithmetic = 256*np.finfo(float).eps*np.maximum(1, magnitude)
    ceiling = baseline_cost+allowance+arithmetic
    transparent_cost = count*_quadratic(d, w)+vd
    out_a, out_p = baseline.alpha.copy().ravel(), baseline.premultiplied.copy().reshape(-1, 3)
    codes = dict(unsupported=0, insufficient_views=1, null_compatible=2, strong_opaque_retained=3,
                 no_local_palette=4, no_compatible_hypothesis=5, ambiguous_alpha=6,
                 unresolved_numerics=7, no_emittable_center=8, accepted=9, rejected_stored_cost=10)
    reasons = np.zeros(size, np.uint8)
    intervals = np.full((size, 2), np.nan)
    donor_counts = np.zeros(size, np.int32)
    records = []
    yy, xx = np.divmod(np.arange(size), shape[1])
    for index in np.flatnonzero(supported):
        if count[index] < settings.minimum_views:
            reasons[index] = codes['insufficient_views']; continue
        if transparent_cost[index] <= ceiling[index]:
            reasons[index] = codes['null_compatible']; continue
        if alpha[index]-source_alpha_radius[index] >= settings.preserve_opaque_lower:
            reasons[index] = codes['strong_opaque_retained']; continue
        nearby = np.flatnonzero(donor & (abs(yy-yy[index]) <= settings.radius)
                               & (abs(xx-xx[index]) <= settings.radius) & (np.arange(size) != index))
        distance = (yy[nearby]-yy[index])**2+(xx[nearby]-xx[index])**2
        nearby = nearby[np.lexsort((nearby, distance))][:settings.maximum_donors]
        donor_counts[index] = len(nearby)
        hypotheses = _palette_hypotheses(nearby, foreground, radii, settings)
        if not hypotheses:
            reasons[index] = codes['no_local_palette']; continue
        compatible, unresolved = [], False
        for first, second, witness in hypotheses:
            quadratic = segment_quadratic(count[index], b[index], d[index], vb[index], vd[index], bd[index],
                                          w, foreground[first], foreground[second])
            uncertainty = float(np.sqrt(count[index])*max(selected_radii[first], selected_radii[second]))
            expanded = (np.sqrt(ceiling[index])+uncertainty)**2
            fit = fit_segment_profile(quadratic, expanded, tolerance=settings.solver_tolerance)
            if fit['status'] == 'unresolved_solver':
                unresolved = True
            if fit['status'] == 'compatible':
                fit.update(donors=[first, second], bridge=witness, uncertainty_norm=uncertainty,
                           expanded_audit_ceiling=expanded)
                compatible.append(fit)
        if unresolved:
            reasons[index] = codes['unresolved_numerics']; continue
        if not compatible:
            reasons[index] = codes['no_compatible_hypothesis']; continue
        interval = np.array([min(item['interval'][0] for item in compatible), max(item['interval'][1] for item in compatible)])
        intervals[index] = interval
        if np.ptp(interval) > settings.maximum_alpha_width:
            reasons[index] = codes['ambiguous_alpha']; continue
        emittable = [item for item in compatible if item['cost'] <= ceiling[index]]
        if not emittable:
            reasons[index] = codes['no_emittable_center']; continue
        selected = min(emittable, key=lambda item: item['cost'])
        a, beta = selected['point']
        first, second = selected['donors']
        proposed = a*foreground[first]+beta*(foreground[second]-foreground[first])
        aa = np.asarray(a, out_a.dtype)
        limit = np.asarray(float(aa)*255, out_p.dtype)
        if float(limit) > float(aa)*255:
            limit = np.nextafter(limit, -np.inf)
        pp = np.clip(np.asarray(proposed, out_p.dtype), 0, limit)
        residual = pp.astype(float)-float(aa)*b[index]-d[index]
        emitted = max(0., float(count[index]*residual@w@residual+float(aa)**2*vb[index]+2*float(aa)*bd[index]+vd[index]))
        if emitted > ceiling[index]:
            reasons[index] = codes['rejected_stored_cost']; continue
        out_a[index], out_p[index] = aa, pp
        reasons[index] = codes['accepted']
        records.append(dict(index=int(index), donors=selected['donors'], bridge=selected['bridge'],
            alpha=float(aa), alpha_interval=interval.tolist(), foreground_segment_beta=float(beta),
            source_cost=emitted, source_ceiling=float(ceiling[index]),
            donor_uncertainty_norm=selected['uncertainty_norm'], expanded_audit_ceiling=selected['expanded_audit_ceiling'],
            solver_vertex_gap=selected['gap']))
    emitted_cost = source_cost(out_a.astype(float), out_p.astype(float))
    if np.any(emitted_cost[supported] > ceiling[supported]):
        raise RuntimeError('emitted color-segment candidate exceeds its original source cap')
    changed = (out_a != baseline.alpha.ravel()) | (out_p != baseline.premultiplied.reshape(-1, 3)).any(axis=1)
    report.update(active=bool(changed.any()), donor_count=int(donor.sum()), changed_pixels=int(changed.sum()),
        reason_codes=codes, reason_counts={name: int((reasons == code).sum()) for name, code in codes.items()},
        accepted=records, all_emitted_source_caps_passed=True,
        metric_tighter_donor_count=int((donor & (metric_radii < box_radii)).sum()),
        maximum_donor_box_to_selected_ratio=float(np.max(np.divide(box_radii[donor], selected_radii[donor],
            out=np.ones(int(donor.sum())), where=selected_radii[donor] > 0))) if donor.any() else None,
        limitations=['The finite nearby palette is supplied by source-derived anchors, not a complete set of possible artwork colors.',
            'An intermediate source color supports a segment hypothesis but does not prove shared material.',
            'A hidden or camouflaged palette change absent from anchors can still receive a wrong narrow within-palette alpha interval.',
            'Source-color envelopes use deterministic cost allowances, not stochastic confidence or independent sample counts.',
            'No image or neighboring alpha is averaged; selected local foreground colors remain an explicit prior.',
            'Unknown, null-compatible, strong-opaque, ambiguous and unsupported hypotheses retain the independent baseline, including its errors.'])
    drawing_report = deepcopy(baseline.report)
    drawing_report['metric_color_segment_prior'] = report
    drawing = replace(baseline, alpha=_readonly(out_a.reshape(shape)), premultiplied=_readonly(out_p.reshape(*shape, 3)), report=drawing_report)
    diagnostics = dict(donor_metric_radius=_readonly(metric_radii.reshape(shape)),
        donor_box_metric_radius=_readonly(box_radii.reshape(shape)),
        donor_selected_metric_radius=_readonly(selected_radii.reshape(shape)),
        donor=_readonly(donor.reshape(shape)), donor_lower_alpha=_readonly(donor_lower.reshape(shape)),
        donor_color_radius=_readonly(radii.reshape(*shape, 3)), donor_foreground=_readonly(foreground.reshape(*shape, 3)),
        reasons=_readonly(reasons.reshape(shape)), alpha_interval=_readonly(intervals.reshape(*shape, 2)),
        local_donor_count=_readonly(donor_counts.reshape(shape)), baseline_cost=_readonly(baseline_cost.reshape(shape)),
        allowance=_readonly(allowance.reshape(shape)), arithmetic_allowance=_readonly(arithmetic.reshape(shape)),
        source_ceiling=_readonly(ceiling.reshape(shape)), emitted_source_cost=_readonly(emitted_cost.reshape(shape)),
        changed=_readonly(changed.reshape(shape)))
    return LocalColorSegmentResult(drawing, baseline, diagnostics, report)
