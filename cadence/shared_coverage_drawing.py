"""Experimental source-affinity coverage prior with independent texel colors.

Centered simultaneous spatial differences allow an arbitrary constant color
difference across an edge. They do not prove equal coverage: an uninformative
pair can also have a small residual. Every alpha remains continuous and every
texel retains a separate physical premultiplied color and source-cost cap.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np
from scipy.optimize import minimize

from .covariance_integer_drawing import _quadratic, _solve_blocks
from .integer_drawing import _translation
from .inverse_drawing import InverseDrawing, _readonly
from .occupancy_graph import OccupancyConfig, collect_occupancy_statistics


@dataclass(frozen=True)
class SharedCoverageConfig:
    allowance_factor: float = .25
    edge_energy_factor: float = .25
    edge_contrast_factor: float = 2.
    minimum_joint_views: int = 3
    maximum_pixels: int = 16384
    iterations: int = 1000
    tolerance: float = 1e-7

    def __post_init__(self):
        for key in ('allowance_factor', 'edge_energy_factor', 'edge_contrast_factor', 'tolerance'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError('positive finite prior factors and numerical tolerance required')
            object.__setattr__(self, key, float(value))
        for key in ('minimum_joint_views', 'maximum_pixels', 'iterations'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer coverage and work limits required')
            object.__setattr__(self, key, int(value))


@dataclass(frozen=True)
class SharedCoverageResult:
    drawing: InverseDrawing
    diagnostics: dict
    report: dict


def collect_shared_coverage_statistics(observation_factory, baseline, calibration, config=None):
    """Stream once and reuse the original covariance/source-contract checks."""
    settings = SharedCoverageConfig() if config is None else config
    if not isinstance(settings, SharedCoverageConfig) or not isinstance(baseline, InverseDrawing):
        raise ValueError('shared coverage configuration and original drawing required')
    if not callable(observation_factory):
        raise ValueError('replayable original observation factory required')
    shape = baseline.alpha.shape
    if len(shape) != 2 or baseline.alpha.size > settings.maximum_pixels:
        raise ValueError('bounded two-dimensional canvas required')
    precision = np.asarray(baseline.report.get('covariance_metric', {}).get('precision'))
    shapes = ((shape[0], max(shape[1]-1, 0)), (max(shape[0]-1, 0), shape[1]))
    pairs = []
    for pair_shape in shapes:
        pair = {key: np.zeros(pair_shape) for key in ('xx', 'yy', 'xy', 'zz', 'xz')}
        pair.update(count=np.zeros(pair_shape, np.int64),
                    **{key: np.zeros((*pair_shape, 3)) for key in ('mean_x', 'mean_y', 'mean_z')})
        pairs.append(pair)

    def accumulated():
        for obs in observation_factory():
            # The shared collector validates and consumes this exact observation
            # before execution returns here; no second unbound replay is used.
            yield obs
            dx, dy = _translation(obs.local_to_screen)
            h, w = obs.image.shape[:2]
            x0, x1, y0, y1 = max(0, -dx), min(shape[1], w-dx), max(0, -dy), min(shape[0], h-dy)
            if x0 >= x1 or y0 >= y1:
                continue
            screen = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
            visible = obs.unoccluded[screen]
            b = obs.background[screen].astype(float)/255
            d = obs.image[screen].astype(float)/255-b
            for axis, pair in enumerate(pairs):
                first, second = ((np.s_[:, :-1], np.s_[:, 1:]) if axis == 0
                                 else (np.s_[:-1, :], np.s_[1:, :]))
                slot = np.s_[y0:y1, x0:x1-1] if axis == 0 else np.s_[y0:y1-1, x0:x1]
                valid = visible[first] & visible[second]
                values = (b[first][valid]-b[second][valid], d[first][valid]-d[second][valid],
                          b[first][valid]+b[second][valid])
                count = pair['count'][slot][valid]+1
                delta, centered = [], []
                for key, value in zip(('mean_x', 'mean_y', 'mean_z'), values):
                    previous = pair[key][slot][valid]
                    change = value-previous
                    current = previous+change/count[:, None]
                    delta.append(change)
                    centered.append(value-current)
                    pair[key][slot][valid] = current
                for key, a, b_index in (('xx', 0, 0), ('yy', 1, 1), ('xy', 0, 1),
                                        ('zz', 2, 2), ('xz', 0, 2)):
                    pair[key][slot][valid] += np.einsum('ni,ij,nj->n', delta[a], precision, centered[b_index])
                pair['count'][slot][valid] = count

    stats = collect_occupancy_statistics(accumulated, baseline, calibration,
        OccupancyConfig(maximum_pixels=settings.maximum_pixels))
    for original, centered in zip(stats['pairs'], pairs):
        if not np.array_equal(original['count'], centered['count']):
            raise RuntimeError('centered affinity did not use exactly the validated joint observations')
    stats['centered_pairs'] = pairs
    return stats


def _profile_context(stats):
    w = stats['precision']
    faces = []
    for pattern in product((0, 1, 2), repeat=3):
        free = np.flatnonzero(np.asarray(pattern) == 1)
        projection = np.linalg.solve(w[np.ix_(free, free)], w[free, :]) if len(free) else None
        faces.append((np.asarray(pattern) == 2, free, projection))
    return dict(count=stats['count'].ravel(), b=stats['mean_b'].reshape(-1, 3),
        d=stats['mean_d'].reshape(-1, 3), vb=stats['variance_b'].ravel(),
        vd=stats['variance_d'].ravel(), bd=stats['covariance'].ravel(), precision=w, faces=faces)


def profile_colors(alpha, context):
    """Exact SPD projection of mean P onto [0, alpha]^3; normalized full SSE."""
    alpha = np.asarray(alpha, float)
    if alpha.shape != context['count'].shape or not np.isfinite(alpha).all() or ((alpha < 0) | (alpha > 1)).any():
        raise ValueError('one finite physical alpha per source-statistic block required')
    target = context['d']+alpha[:, None]*context['b']
    best = np.full(alpha.shape, np.inf)
    colors = np.zeros_like(target)
    upper_active = np.zeros(target.shape, bool)
    for upper, free, projection in context['faces']:
        candidate = alpha[:, None]*upper
        if len(free):
            candidate[:, free] += (target-candidate)@projection.T
        valid = ((candidate >= -1e-12) & (candidate <= alpha[:, None]+1e-12)).all(axis=1)
        candidate = np.clip(candidate, 0, alpha[:, None])
        loss = _quadratic(candidate-target, context['precision'])
        take = valid & (loss < best)
        colors[take], best[take] = candidate[take], loss[take]
        upper_active[take] = upper
    residual = colors-target
    cost = (context['count']*best+alpha*alpha*context['vb']
            + 2*alpha*context['bd']+context['vd'])
    derivative = 2*(context['count']*np.einsum('ni,ij,nj->n', residual, context['precision'],
                                            upper_active-context['b'])
                    + alpha*context['vb']+context['bd'])
    return colors, np.maximum(cost, 0), derivative


def _stored_cost(alpha, colors, context):
    residual = colors-alpha[:, None]*context['b']-context['d']
    return np.maximum(context['count']*_quadratic(residual, context['precision'])
        + alpha*alpha*context['vb']+2*alpha*context['bd']+context['vd'], 0)


def build_shared_coverage_problem(stats, baseline, config=None):
    settings = SharedCoverageConfig() if config is None else config
    context = _profile_context(stats)
    n, w = context['count'], context['precision']
    zero = np.zeros(n.shape)
    alpha, _, minimum = _solve_blocks(n, context['b'], context['d'], context['vb'], context['vd'],
                                     context['bd'], zero, zero, w)
    source_cost = _stored_cost(baseline.alpha.ravel().astype(float),
                              baseline.premultiplied.reshape(-1, 3).astype(float)/255, context)
    allowance = settings.allowance_factor*n*stats['noise_energy']/255**2
    magnitude = (n*(1+_quadratic(context['b'], w)+_quadratic(context['d'], w))
                 + context['vb']+context['vd']+2*np.abs(context['bd']))
    arithmetic = 256*np.finfo(float).eps*np.maximum(1, magnitude)
    # The bound contains the supplied baseline's actual stored-array cost, so a
    # rejected float32 emission can always return that original texel exactly.
    ceiling = source_cost+allowance+arithmetic
    if (minimum > ceiling).any():
        raise ValueError('original baseline is inconsistent with the independently solved source equations')
    lower, upper = np.zeros(n.shape), np.ones(n.shape)
    for low_side in (True, False):
        left, right = (np.zeros_like(alpha), alpha.copy()) if low_side else (alpha.copy(), np.ones_like(alpha))
        endpoint = left if low_side else right
        endpoint_ok = profile_colors(endpoint, context)[1] <= ceiling
        for _ in range(45):
            middle = (left+right)/2
            feasible = profile_colors(middle, context)[1] <= ceiling
            if low_side:
                right = np.where(feasible, middle, right)
                left = np.where(feasible, left, middle)
            else:
                left = np.where(feasible, middle, left)
                right = np.where(feasible, right, middle)
        if low_side:
            lower = np.where(endpoint_ok, 0, right)
        else:
            upper = np.where(endpoint_ok, 1, left)
    active = baseline.supported.ravel()
    lower[~active] = upper[~active] = baseline.alpha.ravel()[~active]
    weights, diagnostics = [], []
    grid = active.reshape(stats['shape'])
    for axis, pair in enumerate(stats['centered_pairs']):
        xx, yy = np.maximum(pair['xx'], 0), np.maximum(pair['yy'], 0)
        common_alpha = np.clip(np.divide(-pair['xy'], xx, out=np.zeros_like(xx), where=xx > 0), 0, 1)
        loss = np.maximum(yy+2*common_alpha*pair['xy']+common_alpha**2*xx, 0)*255**2
        energy = pair['count']*stats['noise_energy']
        exponent = np.divide(loss, settings.edge_contrast_factor*energy,
                             out=np.zeros_like(loss), where=energy > 0)
        weight = settings.edge_energy_factor*energy*np.exp(-exponent)
        both = grid[:, :-1] & grid[:, 1:] if axis == 0 else grid[:-1] & grid[1:]
        weight[~both | (pair['count'] < settings.minimum_joint_views)] = 0
        tolerance = 64*np.finfo(float).eps*np.maximum(xx, np.maximum(pair['zz'], 0))
        reduction = np.divide(pair['xz']**2, xx, out=np.zeros_like(xx), where=xx > tolerance)
        information = np.maximum(pair['zz']-reduction, 0)*255**2/4
        weights.append(weight)
        diagnostics.append(dict(common_alpha=common_alpha, centered_sse=loss,
            difference_information=information, joint_views=pair['count']))
    return dict(context=context, lower=lower, upper=upper, initial=np.clip(alpha, lower, upper),
        active=active, shape=stats['shape'], weights=weights, edges=diagnostics,
        baseline_cost=source_cost*255**2, minimum_cost=minimum*255**2,
        allowance=allowance*255**2, arithmetic_allowance=arithmetic*255**2,
        cost_ceiling=ceiling*255**2)


def coverage_objective(alpha, problem):
    """Full code-SSE plus the declared quadratic coverage energy and gradient."""
    _, loss, gradient = profile_colors(alpha, problem['context'])
    active = problem['active']
    value = float(loss[active].sum()*255**2)
    gradient = gradient*255**2
    gradient[~active] = 0
    field = alpha.reshape(problem['shape'])
    grad = gradient.reshape(problem['shape'])
    for axis, weight in enumerate(problem['weights']):
        difference = field[:, :-1]-field[:, 1:] if axis == 0 else field[:-1]-field[1:]
        value += float(np.sum(weight*difference**2))
        change = 2*weight*difference
        if axis == 0:
            grad[:, :-1] += change
            grad[:, 1:] -= change
        else:
            grad[:-1] += change
            grad[1:] -= change
    return value, gradient


def _diagnostics(problem, shape, emitted_cost, changed, restored):
    result = {key: _readonly(problem[key].reshape(shape)) for key in (
        'lower', 'upper', 'baseline_cost', 'minimum_cost', 'allowance', 'arithmetic_allowance', 'cost_ceiling')}
    result.update(emitted_source_cost=_readonly(emitted_cost.reshape(shape)),
                  changed=_readonly(changed.reshape(shape)),
                  quantization_restored=_readonly(restored.reshape(shape)))
    for axis, name in enumerate(('horizontal', 'vertical')):
        result[name+'_weight'] = _readonly(problem['weights'][axis])
        for key, value in problem['edges'][axis].items():
            result[name+'_'+key] = _readonly(value)
    return result


def fit_shared_coverage_drawing(observation_factory, baseline, calibration, config=None):
    settings = SharedCoverageConfig() if config is None else config
    stats = collect_shared_coverage_statistics(observation_factory, baseline, calibration, settings)
    report = dict(config=asdict(settings), sources=stats['sources'], calibration=stats['calibration'],
        precision=stats['precision'].tolist(), noise_energy_code_squared=stats['noise_energy'],
        explicit_prior=True, colors_coupled=False, support_promoted=False, cross_drawing_borrowing=False,
        source_filtering=False, grain_restored=False, statistical_confidence_claimed=False,
        edge_model='temporally centered spatial D difference = constant deltaP - common alpha * B difference',
        edge_scale='fixed 2*n_joint*trace(W*C) at defaults, not estimated pair-noise covariance',
        baseline_binding='validated IDs, counts and precision; source fingerprints recorded for caller archive binding')
    if stats['noise_energy'] == 0:
        return SharedCoverageResult(baseline, {}, dict(report, active=False,
            reason='zero calibrated covariance: exact original baseline object and solver reused'))
    if not baseline.supported.any():
        return SharedCoverageResult(baseline, {}, dict(report, active=False,
            reason='no originally supported texel; no prior inference or support promotion'))
    problem = build_shared_coverage_problem(stats, baseline, settings)
    if not any(np.any(weight > 0) for weight in problem['weights']):
        unchanged = np.zeros(baseline.alpha.size, bool)
        diagnostics = _diagnostics(problem, stats['shape'], problem['baseline_cost'], unchanged, unchanged)
        return SharedCoverageResult(baseline, diagnostics, dict(report, active=False,
            reason='no positive source-affinity edge: exact original baseline object and solver reused'))
    initial = problem['initial']
    initial_value, _ = coverage_objective(initial, problem)
    result = minimize(lambda a: coverage_objective(a, problem), initial, jac=True, method='L-BFGS-B',
        bounds=list(zip(problem['lower'], problem['upper'])),
        options=dict(maxiter=settings.iterations, gtol=settings.tolerance, ftol=1e-15, maxls=40))
    alpha = np.clip(result.x, problem['lower'], problem['upper'])
    final_value, gradient = coverage_objective(alpha, problem)
    if final_value > initial_value+1e-10*max(1., initial_value):
        raise RuntimeError('profiled optimizer increased the declared convex objective')
    projected = alpha-np.clip(alpha-gradient, problem['lower'], problem['upper'])
    residual = float(np.max(np.abs(projected), initial=0))
    colors = profile_colors(alpha, problem['context'])[0]*255
    output_alpha, output_colors = baseline.alpha.copy().ravel(), baseline.premultiplied.copy().reshape(-1, 3)
    active = problem['active']
    output_alpha[active], output_colors[active] = alpha[active], colors[active]
    exact_limit = output_alpha.astype(float)*255
    stored_limit = exact_limit.astype(output_colors.dtype)
    too_high = stored_limit.astype(float) > exact_limit
    stored_limit[too_high] = np.nextafter(stored_limit[too_high], -np.inf)
    output_colors[active] = np.clip(output_colors[active], 0, stored_limit[active, None])
    emitted_cost = _stored_cost(output_alpha.astype(float), output_colors.astype(float)/255,
                                problem['context'])*255**2
    restore = active & (emitted_cost > problem['cost_ceiling'])
    output_alpha[restore], output_colors[restore] = baseline.alpha.ravel()[restore], baseline.premultiplied.reshape(-1, 3)[restore]
    emitted_cost = _stored_cost(output_alpha.astype(float), output_colors.astype(float)/255,
                                problem['context'])*255**2
    if (emitted_cost[active] > problem['cost_ceiling'][active]).any():
        raise RuntimeError('emitted drawing exceeds its original per-texel source cost cap')
    changed = (output_alpha != baseline.alpha.ravel()) | (output_colors != baseline.premultiplied.reshape(-1, 3)).any(axis=1)
    solver = dict(method='SciPy L-BFGS-B on convex profiled physical GLS plus quadratic coverage graph',
        iterations=int(result.nit), scipy_success=bool(result.success), message=str(result.message),
        projected_gradient_in_alpha_coordinates=residual, tolerance=settings.tolerance,
        converged=bool(residual <= settings.tolerance), initial_energy=initial_value, final_float64_energy=final_value,
        certificate_scope='float64 constrained solve, not material identity or quantized emitted optimum',
        post_quantization_restored_pixels=int(restore.sum()))
    report.update(active=True, solver=solver, changed_pixels=int(changed.sum()),
        positive_edges=int(sum(np.count_nonzero(weight) for weight in problem['weights'])),
        maximum_emitted_source_cost_excess=float(np.max(emitted_cost-problem['baseline_cost'], initial=0)),
        all_emitted_source_cost_caps_passed=True,
        limitations=[
            'Low centered pair residual does not prove shared coverage, particularly when difference information is weak.',
            'A gray or low-opacity camouflaged detail can satisfy every source cap yet be overwritten by this prior.',
            'Strong thin or partial controls do not certify preservation of weak or unseen detail.',
            'Colors remain independent; sharing alpha still changes both attenuation and fitted premultiplied color.',
            'The graph is derived from original equations but its spatial preference is an explicit prior.',
            'Counts are actual views, not independent sample counts; pair covariance is not inferred.',
            'Baseline support/rank and its solver report remain unchanged and do not certify the prior result.'])
    drawing_report = deepcopy(baseline.report)
    drawing_report['shared_coverage_prior'] = report
    drawing = replace(baseline, alpha=_readonly(output_alpha.reshape(stats['shape'])),
                      premultiplied=_readonly(output_colors.reshape(*stats['shape'], 3)), report=drawing_report)
    diagnostics = _diagnostics(problem, stats['shape'], emitted_cost, changed, restore)
    return SharedCoverageResult(drawing, diagnostics, report)
