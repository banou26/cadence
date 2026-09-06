"""Refit original RGB after an explicitly supplied source-only nuisance mean.

No image is clipped or overwritten. The original GLS metric and data support
are retained; conditional marginal noise energies affect only the declared
occupancy-prior budgets. Cross-time independence is never inferred from counts.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import numpy as np

from .covariance_integer_drawing import CovarianceIntegerConfig, _precision, _quadratic, _solve_blocks
from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, InverseDrawing, _readonly
from .occupancy_graph import OccupancyConfig, _fingerprint, _opaque_colors, solve_occupancy_costs


@dataclass(frozen=True)
class ConditionedDrawingResult:
    drawing: InverseDrawing
    baseline: InverseDrawing
    stats: dict
    state: np.ndarray
    diagnostics: dict
    report: dict


def _collect(factory, baseline, calibration, config):
    if not callable(factory) or not isinstance(baseline, InverseDrawing):
        raise ValueError('packet factory and original InverseDrawing required')
    shape = baseline.alpha.shape
    if len(shape) != 2 or baseline.alpha.size > config.maximum_pixels:
        raise ValueError('bounded canonical canvas required')
    metric = baseline.report.get('covariance_metric')
    if not metric or baseline.report.get('supplied_opacity_equations', 0):
        raise ValueError('unseeded original covariance baseline required')
    if not baseline.report.get('solver', {}).get('converged', False):
        raise ValueError('converged original baseline required')
    settings = CovarianceIntegerConfig(**metric['config'])
    w, _ = _precision(calibration, settings)
    if not np.array_equal(w, np.asarray(metric['precision'])):
        raise ValueError('calibration must reproduce the original GLS precision')
    ids = baseline.report['source_ids']
    if not set(ids).issubset(set(calibration.diagnostics.get('source_ids', []))):
        raise ValueError('original source IDs must be covered by calibration')
    n = np.zeros(shape, np.int64)
    b, d = np.zeros((*shape, 3)), np.zeros((*shape, 3))
    vb, vd, bd, noise = (np.zeros(shape) for _ in range(4))
    pair_shapes = ((shape[0], max(0, shape[1]-1)), (max(0, shape[0]-1), shape[1]))
    pairs = [dict(count=np.zeros(s, np.int64), bb=np.zeros(s), dd=np.zeros(s),
                  bd=np.zeros(s), noise_energy=np.zeros(s)) for s in pair_shapes]
    records, max_mean, out_of_range = [], 0., 0
    packet_precision_bound = True
    for index, packet in enumerate(factory()):
        obs = getattr(packet, 'original', None)
        if (not isinstance(obs, CompositeObservation) or index >= len(ids)
                or obs.source_id != ids[index] or obs.drawing_id != baseline.drawing_id):
            raise ValueError('original chronological drawing/source-ID packets required')
        if obs.known_opaque.any() or obs.known_transparent.any():
            raise ValueError('conditioned occupancy excludes supplied opacity seeds')
        mean = np.asarray(getattr(packet, 'mean', None))
        energy = np.asarray(getattr(packet, 'noise_energy', None))
        if (mean.shape != obs.image.shape or energy.shape != obs.image.shape[:2]
                or not np.issubdtype(mean.dtype, np.number) or not np.issubdtype(energy.dtype, np.number)
                or np.iscomplexobj(mean) or np.iscomplexobj(energy)
                or not np.isfinite(mean).all() or not np.isfinite(energy).all() or (energy < 0).any()):
            raise ValueError('finite screen-shaped mean and nonnegative conditional noise energy required')
        provided_precision = getattr(packet, 'precision', None)
        if provided_precision is None:
            packet_precision_bound = False
        elif not np.array_equal(np.asarray(provided_precision), w):
            raise ValueError('packet conditional energy uses a different GLS precision')
        records.append(dict(source_id=int(obs.source_id), sha256=_fingerprint(obs)))
        dx, dy = _translation(obs.local_to_screen)
        sh, sw = obs.image.shape[:2]
        x0, x1, y0, y1 = max(0, -dx), min(shape[1], sw-dx), max(0, -dy), min(shape[0], sh-dy)
        if x0 >= x1 or y0 >= y1:
            continue
        local, screen = np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        visible = obs.unoccluded[screen]
        below = obs.background[screen].astype(np.float64)/255
        corrected = obs.image[screen].astype(np.float64)-mean[screen].astype(np.float64)
        delta = corrected/255-below
        marginal = energy[screen].astype(np.float64)
        if visible.any():
            max_mean = max(max_mean, float(np.abs(mean[screen][visible]).max()))
            out_of_range += int(np.count_nonzero((corrected[visible] < 0) | (corrected[visible] > 255)))
        nn = n[local][visible]+1
        db, dd = below[visible]-b[local][visible], delta[visible]-d[local][visible]
        new_b, new_d = b[local][visible]+db/nn[:, None], d[local][visible]+dd/nn[:, None]
        vb[local][visible] += np.einsum('ni,ij,nj->n', db, w, below[visible]-new_b)
        vd[local][visible] += np.einsum('ni,ij,nj->n', dd, w, delta[visible]-new_d)
        bd[local][visible] += np.einsum('ni,ij,nj->n', db, w, delta[visible]-new_d)
        n[local][visible], b[local][visible], d[local][visible] = nn, new_b, new_d
        noise[local][visible] += marginal[visible]
        for axis, pair in enumerate(pairs):
            first, second = ((np.s_[:, :-1], np.s_[:, 1:]) if axis == 0
                             else (np.s_[:-1, :], np.s_[1:, :]))
            slot = np.s_[y0:y1, x0:x1-1] if axis == 0 else np.s_[y0:y1-1, x0:x1]
            valid = visible[first] & visible[second]
            pb, pd = below[first][valid]-below[second][valid], delta[first][valid]-delta[second][valid]
            pair['count'][slot][valid] += 1
            pair['bb'][slot][valid] += _quadratic(pb, w)
            pair['dd'][slot][valid] += _quadratic(pd, w)
            pair['bd'][slot][valid] += np.einsum('ni,ij,nj->n', pb, w, pd)
            pair['noise_energy'][slot][valid] += .5*(marginal[first][valid]+marginal[second][valid])
    if len(records) != len(ids) or not np.array_equal(n, baseline.observation_count):
        raise ValueError('packet stream/visibility does not reproduce original counts')
    return dict(shape=shape, count=n, mean_b=b, mean_d=d, variance_b=np.maximum(vb, 0),
        variance_d=np.maximum(vd, 0), covariance=bd, precision=w, settings=settings,
        noise_energy_sum=noise, pairs=pairs, sources=records,
        maximum_absolute_prediction=max_mean, corrected_code_values_outside_range=out_of_range,
        packet_precision_bound=packet_precision_bound)


def _independent_fit(stats, baseline):
    n = stats['count'].ravel()
    b, d = stats['mean_b'].reshape(-1, 3), stats['mean_d'].reshape(-1, 3)
    vb, vd, bd = (stats[key].ravel() for key in ('variance_b', 'variance_d', 'covariance'))
    w, zeros = stats['precision'], np.zeros(len(n))
    alpha, colors, loss = _solve_blocks(n, b, d, vb, vd, bd, zeros, zeros, w)
    residual = colors-alpha[:, None]*b-d
    gp = n[:, None]*(residual@w)
    ga = -np.sum(gp*b, axis=1)+alpha*vb+bd
    vertex_min = np.minimum(0, ga+np.minimum(gp, 0).sum(axis=1))
    gap = np.maximum(np.sum(gp*colors, axis=1)+ga*alpha-vertex_min, 0)
    maximum_gap = float((gap/np.maximum(n, 1)).max())
    report = deepcopy(baseline.report)
    report['original_data_solver'] = deepcopy(baseline.report['solver'])
    report['solver'] = dict(method='27 physical color-face GLS enumeration after supplied nuisance mean',
        converged=maximum_gap <= stats['settings'].stationarity_tolerance, iterations=27,
        stationarity_method='Frank-Wolfe convex optimality gap / max(original view count, 1)',
        stationarity_maximum=maximum_gap, stationarity_tolerance=stats['settings'].stationarity_tolerance,
        global_optimality_gap_bound=float(gap.sum()), certificate_objective='half weighted corrected equation squared error',
        certificate_before_float32_storage=True, equation_squared_error=float(loss.sum()),
        equation_rms=float(np.sqrt(loss.sum()/max(1, report['equations']))), equation_maximum=None,
        equation_units='normalized 0..1 corrected BGR residuals with unchanged trace-three SPD metric',
        retained_source_images=0, final_spatial_regularization=0.)
    shape = stats['shape']
    result = replace(baseline, premultiplied=_readonly((255*colors).reshape(*shape, 3), np.float32),
                     alpha=_readonly(alpha.reshape(shape), np.float32), report=report)
    return result, loss.reshape(shape)


def _costs(stats, baseline, continuous_sse, config):
    shape, w = stats['shape'], stats['precision']
    n = stats['count'].ravel()
    b, d = stats['mean_b'].reshape(-1, 3), stats['mean_d'].reshape(-1, 3)
    vb, vd, bd = (stats[key].ravel() for key in ('variance_b', 'variance_d', 'covariance'))
    opaque = _opaque_colors(b+d, w)
    endpoint = np.maximum(np.stack((n*_quadratic(d, w)+vd,
        n*_quadratic(opaque-b-d, w)+vb+2*bd+vd), axis=-1), 0)*255**2
    continuous = continuous_sse.ravel()*255**2
    allowance = config.endpoint_energy_factor*stats['noise_energy_sum'].ravel()
    scale = 255**2*(n*(1+_quadratic(b, w)+_quadratic(d, w))+vb+vd+2*np.abs(bd))
    roundoff = 256*np.finfo(float).eps*np.maximum(1, scale)
    excess = np.maximum(endpoint-continuous[:, None], 0)
    admissible = excess <= allowance[:, None]+roundoff[:, None]
    active = baseline.supported.ravel() & admissible.any(axis=1)
    admissible &= active[:, None]
    weights, profiles = [], []
    for axis, pair in enumerate(stats['pairs']):
        alpha = np.zeros(pair['bb'].shape)
        np.divide(-pair['bd'], pair['bb'], out=alpha, where=pair['bb'] > 0)
        alpha = np.clip(alpha, 0, 1)
        profile = np.maximum(pair['dd']+2*alpha*pair['bd']+alpha*alpha*pair['bb'], 0)*255**2
        energy = pair['noise_energy']
        contrast = np.zeros_like(profile)
        np.divide(profile, config.boundary_contrast_factor*energy, out=contrast, where=energy > 0)
        weight = config.boundary_energy_factor*energy*np.exp(-contrast)
        grid = active.reshape(shape)
        both = grid[:, :-1] & grid[:, 1:] if axis == 0 else grid[:-1] & grid[1:]
        weight[~both | (pair['count'] < config.minimum_edge_views)] = 0
        weights.append(weight)
        profiles.append(profile)
    return dict(shape=shape, unary=excess.reshape(*shape, 2), admissible=admissible.reshape(*shape, 2),
        active=active.reshape(shape), weights=weights, opaque_colors=(255*opaque).reshape(*shape, 3),
        endpoint_sse=endpoint.reshape(*shape, 2), continuous_sse=continuous.reshape(shape),
        allowance=allowance.reshape(shape), arithmetic_allowance=roundoff.reshape(shape), pair_profile_sse=profiles)


def fit_conditioned_drawing(factory, baseline, calibration, config=None):
    """Fit corrected GLS plus the fixed occupancy prior from prediction packets.

``packet.noise_energy`` is trace(W Cov(residual)) in code-squared units, using
the ORIGINAL precision. An optional ``packet.precision`` is checked exactly.
Without it, metric compatibility is an explicit caller contract, not verified.
Pair budgets average neighboring marginal energies on simultaneously visible
views; they are declared prior scales, not measured difference covariances.
"""
    config = OccupancyConfig() if config is None else config
    if not isinstance(config, OccupancyConfig):
        raise ValueError('OccupancyConfig required')
    stats = _collect(factory, baseline, calibration, config)
    report = dict(config=asdict(config), sources=stats['sources'], calibration=calibration.summary(),
        precision=stats['precision'].tolist(), packet_precision_bound=stats['packet_precision_bound'],
        corrected_code_values_outside_range=stats['corrected_code_values_outside_range'],
        maximum_absolute_prediction=stats['maximum_absolute_prediction'],
        source_images_unchanged=True, corrected_images_clipped=False, support_promoted=False,
        support_count_information_preserved=True, independent_sample_count=None, grain_restored=False,
        state_codes={'unknown': -1, 'transparent_prior': 0, 'opaque_prior': 1, 'continuous_retained': 2},
        conditional_noise_energy_sum=float(stats['noise_energy_sum'].sum()),
        endpoint_budget='endpoint_energy_factor * sum of conditional marginal trace(W Cov) over visible sources',
        boundary_budget='boundary_energy_factor * sum of mean neighboring marginal energies on jointly visible sources',
        boundary_covariance_measured=False,
        semantics='conditional nuisance model and declared occupancy prior, not measured or certified opacity')
    state = np.where(baseline.supported, 2, -1).astype(np.int8)
    if stats['maximum_absolute_prediction'] == 0 and not stats['noise_energy_sum'].any():
        report.update(active=False, reason='zero prediction and conditional covariance: original object/arrays reused')
        return ConditionedDrawingResult(baseline, baseline, stats, _readonly(state), {}, report)
    independent, loss = _independent_fit(stats, baseline)
    independent.report['screen_grain_conditioning'] = deepcopy(report)
    if not independent.report['solver']['converged']:
        raise RuntimeError('conditioned GLS did not satisfy its convex optimality certificate')
    costs = _costs(stats, independent, loss, config)
    binary, solver = solve_occupancy_costs(costs)
    state[baseline.supported] = binary[baseline.supported]
    alpha, colors = independent.alpha.copy(), independent.premultiplied.copy()
    transparent, opaque = state == 0, state == 1
    alpha[transparent], colors[transparent] = 0, 0
    alpha[opaque], colors[opaque] = 1, costs['opaque_colors'][opaque]
    report.update(active=True, solver=solver, independent_solver=independent.report['solver'],
        prior_transparent_pixels=int(transparent.sum()), prior_opaque_pixels=int(opaque.sum()),
        continuous_retained_pixels=int((state == 2).sum()),
        changed_pixels=int(np.count_nonzero((alpha != baseline.alpha) | np.any(colors != baseline.premultiplied, axis=-1))))
    final_report = deepcopy(independent.report)
    final_report['occupancy_prior'] = deepcopy(report)
    drawing = replace(independent, alpha=_readonly(alpha), premultiplied=_readonly(colors), report=final_report)
    diagnostics = {key: _readonly(costs[key]) for key in ('unary', 'admissible', 'active',
        'endpoint_sse', 'continuous_sse', 'allowance', 'arithmetic_allowance')}
    diagnostics['noise_energy_sum'] = _readonly(stats['noise_energy_sum'])
    diagnostics['state'] = _readonly(state)
    for axis, name in enumerate(('horizontal', 'vertical')):
        diagnostics[name+'_weight'] = _readonly(costs['weights'][axis])
        diagnostics[name+'_pair_sse'] = _readonly(costs['pair_profile_sse'][axis])
        diagnostics[name+'_joint_views'] = _readonly(stats['pairs'][axis]['count'])
        diagnostics[name+'_noise_energy_sum'] = _readonly(stats['pairs'][axis]['noise_energy'])
    return ConditionedDrawingResult(drawing, independent, stats, _readonly(state), diagnostics, report)
