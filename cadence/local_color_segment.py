"""Bounded source-derived foreground-segment prior for independent pixel alpha.

Local palette membership is an assumption. A source-supported color segment
does not prove that a recipient belongs to that palette; missing or camouflaged
palette changes remain possible. Original supported null and strong-opaque
pixels are retained. No neighboring alpha values are averaged or copied.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .conditioned_drawing import ConditionedDrawingResult
from .covariance_integer_drawing import _quadratic, _solve_blocks
from .foreground_cohort import _color_envelopes, _half_sse_gap
from .inverse_drawing import _readonly


@dataclass(frozen=True)
class LocalColorSegmentConfig:
    radius: int = 3
    maximum_donors: int = 8
    minimum_views: int = 4
    maximum_pixels: int = 4096
    allowance_factor: float = .25
    donor_alpha_lower: float = .5
    maximum_color_radius: float = 4.
    maximum_alpha_width: float = .05
    preserve_opaque_lower: float = .95
    bridge_minimum_fraction: float = .2
    solver_tolerance: float = 1e-8

    def __post_init__(self):
        for key in ('radius', 'maximum_donors', 'minimum_views', 'maximum_pixels'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer neighborhood and work limits required')
            object.__setattr__(self, key, int(value))
        for key in ('allowance_factor', 'donor_alpha_lower', 'maximum_color_radius',
                    'maximum_alpha_width', 'preserve_opaque_lower', 'bridge_minimum_fraction', 'solver_tolerance'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value <= 0:
                raise ValueError('positive finite cost, color, alpha and numerical limits required')
            object.__setattr__(self, key, float(value))
        if (not 0 < self.donor_alpha_lower < 1 or not 0 < self.preserve_opaque_lower < 1
                or not 0 < self.maximum_alpha_width < 1 or not 0 < self.bridge_minimum_fraction < .5):
            raise ValueError('alpha and bridge fractions must lie strictly inside their domains')


@dataclass(frozen=True)
class LocalColorSegmentResult:
    drawing: object
    baseline: object
    diagnostics: dict
    report: dict


def segment_quadratic(count, mean_b, mean_d, variance_b, variance_d, covariance, precision, first, second):
    """Full source code-SSE for P=a*F0+beta*(F1-F0), 0<=beta<=a<=1."""
    u, v = first-mean_b, second-first
    hessian = np.array([[count*u@precision@u+variance_b, count*u@precision@v],
                        [count*u@precision@v, count*v@precision@v]])
    linear = np.array([-count*u@precision@mean_d+covariance, -count*v@precision@mean_d])
    constant = float(count*mean_d@precision@mean_d+variance_d)
    return hessian, linear, constant


def _value(point, quadratic):
    hessian, linear, constant = quadratic
    return max(0., float(point@hessian@point+2*linear@point+constant))


def _alpha_profile(alpha, quadratic):
    hessian, linear, _ = quadratic
    beta = np.clip(-(hessian[0, 1]*alpha+linear[1])/hessian[1, 1], 0, alpha) if hessian[1, 1] > 0 else 0.
    point = np.array([alpha, beta])
    return _value(point, quadratic), point


def fit_segment_profile(quadratic, ceiling, *, tolerance=1e-8):
    """Convex triangle fit with a vertex gap and full alpha sublevel interval.

Costs are internally scaled from code-SSE to normalized units for optimization.
The interval uses the complete segment, never only the selected foreground.
"""
    hessian, linear, _ = quadratic
    if (hessian.shape != (2, 2) or linear.shape != (2,) or not np.isfinite(hessian).all()
            or not np.isfinite(linear).all() or not np.isfinite(quadratic[2]) or not np.isfinite(ceiling)
            or ceiling < 0 or not np.allclose(hessian, hessian.T)
            or np.linalg.eigvalsh(hessian).min() < -1e-9*max(1., np.linalg.norm(hessian))):
        raise ValueError('finite convex two-variable source quadratic and nonnegative ceiling required')
    vertices = np.array([[0., 0.], [1., 0.], [1., 1.]])
    if hessian[1, 1] == 0:
        alpha = np.clip(-linear[0]/hessian[0, 0], 0, 1) if hessian[0, 0] > 0 else 0.
        point = np.array([alpha, 0.])
        iterations = 0
    else:
        result = minimize(lambda z: _value(z, quadratic)/255**2, [.5, .25],
            jac=lambda z: 2*(hessian@z+linear)/255**2, method='SLSQP',
            bounds=[(0, 1), (0, 1)], constraints=[LinearConstraint([[-1., 1.]], -np.inf, 0)],
            options=dict(ftol=1e-14, maxiter=200))
        point = np.array([np.clip(result.x[0], 0, 1), np.clip(result.x[1], 0, np.clip(result.x[0], 0, 1))])
        alternatives = [point, *vertices]
        point = min(alternatives, key=lambda z: _value(z, quadratic))
        iterations = int(result.nit)
    loss = _value(point, quadratic)
    gradient = 2*(hessian@point+linear)
    gap = max(0., float(gradient@point-np.min(vertices@gradient)))
    converged = gap <= tolerance*255**2
    if loss-gap > ceiling:
        return dict(status='incompatible', cost=loss, gap=gap, point=point, iterations=iterations)
    if not converged or loss > ceiling:
        return dict(status='unresolved_solver', cost=loss, gap=gap, point=point, iterations=iterations,
                    interval=np.array([0., 1.]))
    lower, upper = 0., 1.
    if _alpha_profile(0, quadratic)[0] > ceiling:
        outside, inside = 0., float(point[0])
        for _ in range(48):
            middle = (outside+inside)/2
            if _alpha_profile(middle, quadratic)[0] > ceiling:
                outside = middle
            else:
                inside = middle
        lower = outside
    if _alpha_profile(1, quadratic)[0] > ceiling:
        inside, outside = float(point[0]), 1.
        for _ in range(48):
            middle = (inside+outside)/2
            if _alpha_profile(middle, quadratic)[0] > ceiling:
                outside = middle
            else:
                inside = middle
        upper = outside
    return dict(status='compatible', cost=loss, gap=gap, point=point, iterations=iterations,
                interval=np.array([lower, upper]))


def _palette_hypotheses(indices, colors, radii, config):
    result = [(int(index), int(index), None) for index in indices]
    for first, second in combinations(indices, 2):
        difference = colors[second]-colors[first]
        length = float(difference@difference)
        if length <= 1e-12:
            continue
        for witness in indices:
            if witness in (first, second):
                continue
            fraction = float((colors[witness]-colors[first])@difference/length)
            if not config.bridge_minimum_fraction < fraction < 1-config.bridge_minimum_fraction:
                continue
            envelope = radii[witness]+(1-fraction)*radii[first]+fraction*radii[second]
            if np.all(np.abs(colors[witness]-(colors[first]+fraction*difference)) <= envelope):
                result.append((int(first), int(second), int(witness)))
                break
    return result


def donor_uncertainty_energy(count, precision, first_radius, second_radius):
    """Worst source residual norm from convex interpolation of donor boxes.

An endpoint box's PSD quadratic maximum is at a box vertex; convexity of the
norm bounds the whole interpolated segment by the larger endpoint norm.
Alpha<=1 gives this deliberately conservative alpha-independent bound.
"""
    signs = np.asarray(list(product((-1., 1.), repeat=3)))
    maximum = max(float(_quadratic(signs*radius, precision).max()) for radius in (first_radius, second_radius))
    return float(np.sqrt(max(0., count*maximum)))


def fit_local_color_segment(conditioned, config=None):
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
        uncertainty_scope='deterministic source-cost color envelopes and a norm bound, not calibrated confidence',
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
            uncertainty = donor_uncertainty_energy(count[index], w, radii[first], radii[second])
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
        limitations=['The finite nearby palette is supplied by source-derived anchors, not a complete set of possible artwork colors.',
            'An intermediate source color supports a segment hypothesis but does not prove shared material.',
            'A hidden or camouflaged palette change absent from anchors can still receive a wrong narrow within-palette alpha interval.',
            'Source-color envelopes use deterministic cost allowances, not stochastic confidence or independent sample counts.',
            'No image or neighboring alpha is averaged; selected local foreground colors remain an explicit prior.',
            'Unknown, null-compatible, strong-opaque, ambiguous and unsupported hypotheses retain the independent baseline, including its errors.'])
    drawing_report = deepcopy(baseline.report)
    drawing_report['local_color_segment_prior'] = report
    drawing = replace(baseline, alpha=_readonly(out_a.reshape(shape)), premultiplied=_readonly(out_p.reshape(*shape, 3)), report=drawing_report)
    diagnostics = dict(donor=_readonly(donor.reshape(shape)), donor_lower_alpha=_readonly(donor_lower.reshape(shape)),
        donor_color_radius=_readonly(radii.reshape(*shape, 3)), donor_foreground=_readonly(foreground.reshape(*shape, 3)),
        reasons=_readonly(reasons.reshape(shape)), alpha_interval=_readonly(intervals.reshape(*shape, 2)),
        local_donor_count=_readonly(donor_counts.reshape(shape)), baseline_cost=_readonly(baseline_cost.reshape(shape)),
        allowance=_readonly(allowance.reshape(shape)), arithmetic_allowance=_readonly(arithmetic.reshape(shape)),
        source_ceiling=_readonly(ceiling.reshape(shape)), emitted_source_cost=_readonly(emitted_cost.reshape(shape)),
        changed=_readonly(changed.reshape(shape)))
    return LocalColorSegmentResult(drawing, baseline, diagnostics, report)
