"""A declared binary shape prior, not measured opacity or automatic segmentation.

Training RGB, supplied backgrounds and integer registration determine every
cost. Strongly fractional/unsupported texels remain outside the binary graph.
The exact cut minimizes this finite prior energy, not reconstruction error on
unseen backgrounds. Source-camouflaged artwork remains fundamentally ambiguous.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import product

import maxflow
import numpy as np

from .covariance_integer_drawing import CovarianceIntegerConfig, _precision, _quadratic, _solve_blocks
from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, InverseDrawing, _readonly


@dataclass(frozen=True)
class OccupancyConfig:
    endpoint_energy_factor: float = .25
    boundary_energy_factor: float = .25
    boundary_contrast_factor: float = 2.
    minimum_edge_views: int = 3
    maximum_pixels: int = 1_000_000

    def __post_init__(self):
        for name in ('endpoint_energy_factor', 'boundary_energy_factor', 'boundary_contrast_factor'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError('positive finite prior factors required')
            object.__setattr__(self, name, float(value))
        for name in ('minimum_edge_views', 'maximum_pixels'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer coverage and canvas limits required')
            object.__setattr__(self, name, int(value))


@dataclass(frozen=True)
class OccupancyResult:
    drawing: InverseDrawing
    state: np.ndarray
    diagnostics: dict
    report: dict


def _fingerprint(observation):
    digest = hashlib.sha256()
    for value in (observation.image, observation.background, observation.unoccluded,
                  observation.local_to_screen, observation.known_opaque, observation.known_transparent):
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode('ascii'))
        digest.update(array.tobytes())
    digest.update(repr((observation.source_id, observation.drawing_id, observation.time)).encode('utf8'))
    return digest.hexdigest()


def collect_occupancy_statistics(observation_factory, baseline, calibration, config=None):
    """Stream original observations once; all arrays use normalized RGB units.

    Four-neighbor statistics require simultaneous visibility in each contributing
    source. Missing joint observations never imply weak boundary contrast.
    """
    config = OccupancyConfig() if config is None else config
    if not callable(observation_factory) or not isinstance(baseline, InverseDrawing) or not isinstance(config, OccupancyConfig):
        raise ValueError('factory, original InverseDrawing and OccupancyConfig required')
    shape = baseline.alpha.shape
    if baseline.alpha.ndim != 2 or baseline.alpha.size > config.maximum_pixels:
        raise ValueError('bounded two-dimensional canonical canvas required')
    metric = baseline.report.get('covariance_metric')
    if not metric or baseline.report.get('supplied_opacity_equations', 0):
        raise ValueError('unseeded covariance baseline metadata required')
    precision, _ = _precision(calibration, CovarianceIntegerConfig(**metric['config']))
    if not np.array_equal(precision, np.asarray(metric['precision'])):
        raise ValueError('calibration must reproduce the original baseline precision')
    if not baseline.report['solver'].get('converged', False):
        raise ValueError('converged independent baseline required')
    ids = baseline.report['source_ids']
    calibrated = calibration.diagnostics.get('source_ids')
    if calibrated is None or not set(ids).issubset(set(calibrated)):
        raise ValueError('explicit calibration source-ID coverage required')
    n = np.zeros(shape, np.int64)
    mean_b, mean_d = np.zeros((*shape, 3)), np.zeros((*shape, 3))
    vb, vd, bd = (np.zeros(shape) for _ in range(3))
    pair_shapes = ((shape[0], max(0, shape[1]-1)), (max(0, shape[0]-1), shape[1]))
    pairs = [dict(count=np.zeros(s, np.int64), bb=np.zeros(s), dd=np.zeros(s), bd=np.zeros(s))
             for s in pair_shapes]
    records = []
    for index, obs in enumerate(observation_factory()):
        if (not isinstance(obs, CompositeObservation) or index >= len(ids) or obs.source_id != ids[index]
                or obs.drawing_id != baseline.drawing_id):
            raise ValueError('original chronological drawing/source-ID stream required')
        if obs.known_opaque.any() or obs.known_transparent.any():
            raise ValueError('occupancy prototype excludes supplied opacity seeds')
        dx, dy = _translation(obs.local_to_screen)
        h, w = obs.image.shape[:2]
        x0, x1, y0, y1 = max(0, -dx), min(shape[1], w-dx), max(0, -dy), min(shape[0], h-dy)
        records.append(dict(source_id=int(obs.source_id), sha256=_fingerprint(obs)))
        if x0 >= x1 or y0 >= y1:
            continue
        local, screen = np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        visible = obs.unoccluded[screen]
        b = obs.background[screen].astype(np.float64)/255
        d = obs.image[screen].astype(np.float64)/255-b
        nn = n[local][visible]+1
        old_b, old_d = mean_b[local][visible], mean_d[local][visible]
        db, dd = b[visible]-old_b, d[visible]-old_d
        new_b, new_d = old_b+db/nn[:, None], old_d+dd/nn[:, None]
        vb[local][visible] += np.einsum('ni,ij,nj->n', db, precision, b[visible]-new_b)
        vd[local][visible] += np.einsum('ni,ij,nj->n', dd, precision, d[visible]-new_d)
        bd[local][visible] += np.einsum('ni,ij,nj->n', db, precision, d[visible]-new_d)
        n[local][visible], mean_b[local][visible], mean_d[local][visible] = nn, new_b, new_d
        for axis, pair in enumerate(pairs):
            first, second = ((np.s_[:, :-1], np.s_[:, 1:]) if axis == 0
                             else (np.s_[:-1, :], np.s_[1:, :]))
            slot = np.s_[y0:y1, x0:x1-1] if axis == 0 else np.s_[y0:y1-1, x0:x1]
            valid = visible[first] & visible[second]
            pb, pd = b[first][valid]-b[second][valid], d[first][valid]-d[second][valid]
            pair['count'][slot][valid] += 1
            pair['bb'][slot][valid] += _quadratic(pb, precision)
            pair['dd'][slot][valid] += _quadratic(pd, precision)
            pair['bd'][slot][valid] += np.einsum('ni,ij,nj->n', pb, precision, pd)
    if len(records) != len(ids) or not np.array_equal(n, baseline.observation_count):
        raise ValueError('source stream/visibility does not reproduce baseline observation counts')
    energy = float(np.trace(precision @ calibration.bgr_covariance))
    return dict(shape=shape, count=n, mean_b=mean_b, mean_d=mean_d, variance_b=np.maximum(vb, 0),
        variance_d=np.maximum(vd, 0), covariance=bd, pairs=pairs, precision=precision,
        noise_energy=max(energy, 0.), sources=records, calibration=calibration.summary())


def _opaque_colors(mean_i, precision):
    """Exact SPD projection onto the RGB unit cube, by its 27 color faces."""
    best, colors = np.full(len(mean_i), np.inf), np.zeros_like(mean_i)
    for pattern in product((0, 1, 2), repeat=3):
        free = np.flatnonzero(np.array(pattern) == 1)
        candidate = np.broadcast_to((np.array(pattern) == 2).astype(float), mean_i.shape).copy()
        if len(free):
            projection = np.linalg.solve(precision[np.ix_(free, free)], precision[free, :])
            candidate[:, free] += (mean_i-candidate) @ projection.T
        valid = np.all((candidate >= -1e-12) & (candidate <= 1+1e-12), axis=1)
        candidate = np.clip(candidate, 0, 1)
        loss = _quadratic(candidate-mean_i, precision)
        take = valid & (loss < best)
        best[take], colors[take] = loss[take], candidate[take]
    return colors


def build_occupancy_costs(stats, baseline, config=None):
    """Freeze unaries/admissibility/edges before solving or inspecting any truth.

    Energy units are full weighted source SSE in 0..255 code units. The noise
    allowance and contrast scale are explicit deterministic prior parameters,
    not probability bounds or claims about independent observations.
    """
    config = OccupancyConfig() if config is None else config
    shape, w = stats['shape'], stats['precision']
    n, b, d = stats['count'].ravel(), stats['mean_b'].reshape(-1, 3), stats['mean_d'].reshape(-1, 3)
    vb, vd, bd = (stats[key].ravel() for key in ('variance_b', 'variance_d', 'covariance'))
    zeros = np.zeros(len(n))
    _, _, continuous = _solve_blocks(n, b, d, vb, vd, bd, zeros, zeros, w)
    opaque = _opaque_colors(b+d, w)
    transparent_sse = n*_quadratic(d, w)+vd
    opaque_sse = n*_quadratic(opaque-b-d, w)+vb+2*bd+vd
    endpoint = np.maximum(np.stack((transparent_sse, opaque_sse), axis=-1), 0)*255**2
    continuous = continuous*255**2
    allowance = config.endpoint_energy_factor*n*stats['noise_energy']
    # Cancellation in a quadratic SSE sum needs arithmetic slack, not another
    # noise/quality allowance. This bound scales with source-energy magnitudes.
    scale = 255**2*(n*(1+_quadratic(b, w)+_quadratic(d, w))+vb+vd+2*np.abs(bd))
    roundoff = 256*np.finfo(float).eps*np.maximum(1, scale)
    excess = np.maximum(endpoint-continuous[:, None], 0)
    admissible = excess <= allowance[:, None]+roundoff[:, None]
    active = baseline.supported.ravel() & admissible.any(axis=1)
    admissible &= active[:, None]
    weights, pair_profiles = [], []
    for axis, pair in enumerate(stats['pairs']):
        a = np.zeros(pair['bb'].shape)
        np.divide(-pair['bd'], pair['bb'], out=a, where=pair['bb'] > 0)
        a = np.clip(a, 0, 1)
        profile = np.maximum(pair['dd']+2*a*pair['bd']+a*a*pair['bb'], 0)*255**2
        edge_energy = pair['count']*stats['noise_energy']
        contrast = np.zeros_like(profile)
        np.divide(profile, config.boundary_contrast_factor*edge_energy, out=contrast, where=edge_energy > 0)
        weight = config.boundary_energy_factor*edge_energy*np.exp(-contrast)
        grid = active.reshape(shape)
        both = grid[:, :-1] & grid[:, 1:] if axis == 0 else grid[:-1] & grid[1:]
        weight[~both | (pair['count'] < config.minimum_edge_views)] = 0
        weights.append(weight)
        pair_profiles.append(profile)
    return dict(shape=shape, unary=excess.reshape(*shape, 2), admissible=admissible.reshape(*shape, 2),
        active=active.reshape(shape), supported=baseline.supported, weights=weights,
        opaque_colors=(255*opaque).reshape(*shape, 3), endpoint_sse=endpoint.reshape(*shape, 2),
        continuous_sse=continuous.reshape(shape), allowance=allowance.reshape(shape),
        arithmetic_allowance=roundoff.reshape(shape), pair_profile_sse=pair_profiles)


def solve_occupancy_costs(costs):
    """Exact finite four-neighbor Potts cut; state 2 means not a binary node.

    PyMaxflow terminal convention: source side=0 incurs sink capacity, and
    sink side=1 incurs source capacity. See its GraphFloat.add_grid_tedges API.
    """
    unary = np.asarray(costs['unary'], float)
    allowed = np.asarray(costs['admissible'])
    active = np.asarray(costs['active'])
    shape = active.shape
    if (active.dtype != bool or allowed.dtype != bool or unary.shape != (*shape, 2)
            or allowed.shape != unary.shape or not np.isfinite(unary).all() or (unary < 0).any()
            or not np.array_equal(active, allowed.any(axis=-1)) or len(shape) != 2):
        raise ValueError('finite nonnegative binary costs and consistent boolean domains required')
    weights = [np.asarray(v, float) for v in costs['weights']]
    if (len(weights) != 2 or weights[0].shape != (shape[0], max(0, shape[1]-1))
            or weights[1].shape != (max(0, shape[0]-1), shape[1])
            or any(not np.isfinite(v).all() or (v < 0).any() for v in weights)):
        raise ValueError('finite nonnegative horizontal/vertical Potts weights required')
    if ((weights[0][~(active[:, :-1] & active[:, 1:])] > 0).any()
            or (weights[1][~(active[:-1] & active[1:])] > 0).any()):
        raise ValueError('inactive or unknown nodes cannot have graph edges')
    terminals = unary.copy()
    # A feasible assignment exists at every active node. One forbidden endpoint
    # costs more than that entire feasible energy, without infinite capacities.
    feasible_upper = float(np.where(allowed, unary, 0).max(axis=-1).sum()+sum(v.sum() for v in weights))
    forbidden = 2*max(1., feasible_upper)
    if not np.isfinite(forbidden):
        raise ValueError('graph energy exceeds finite capacity range')
    terminals[~allowed] = forbidden
    terminals[~active] = 0
    graph = maxflow.Graph[float](int(active.size), 2*int(active.size))
    nodes = graph.add_grid_nodes(shape)
    graph.add_grid_tedges(nodes, terminals[..., 1], terminals[..., 0])
    for axis, weight in enumerate(weights):
        padded = np.zeros(shape)
        if axis == 0:
            padded[:, :-1] = weight
            structure = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]])
        else:
            padded[:-1] = weight
            structure = np.array([[0, 0, 0], [0, 0, 0], [0, 1, 0]])
        graph.add_grid_edges(nodes, padded, structure=structure, symmetric=True)
    flow = float(graph.maxflow())
    labels = graph.get_grid_segments(nodes).astype(np.int8)
    if not allowed[active][np.arange(int(active.sum())), labels[active]].all():
        raise RuntimeError('minimum cut selected an inadmissible endpoint')
    data = float(unary[active][np.arange(int(active.sum())), labels[active]].sum())
    boundary = float((weights[0]*(labels[:, :-1] != labels[:, 1:])).sum()
                     +(weights[1]*(labels[:-1] != labels[1:])).sum())
    labels[~active] = 2
    residual = abs(flow-data-boundary)
    tolerance = 1024*np.finfo(float).eps*max(1., feasible_upper)*max(1, active.size)
    if residual > tolerance:
        raise RuntimeError('cut energy does not reproduce direct finite objective')
    return _readonly(labels), dict(method='PyMaxflow exact binary s-t cut', data_excess_sse=data,
        boundary_energy=boundary, total_energy=data+boundary, flow=flow,
        energy_check_residual=residual, energy_check_tolerance=tolerance,
        forbidden_capacity=forbidden, graph_nodes=int(active.sum()),
        positive_edges=int(sum(np.count_nonzero(v) for v in weights)), unique_solution_claimed=False)


def fit_occupancy_drawing(observation_factory, baseline, calibration, config=None):
    config = OccupancyConfig() if config is None else config
    stats = collect_occupancy_statistics(observation_factory, baseline, calibration, config)
    common = dict(config=asdict(config), sources=stats['sources'], calibration=stats['calibration'],
        noise_energy_code_squared=stats['noise_energy'], precision=stats['precision'].tolist(),
        support_promoted=False, source_filtering=False, grain_restored=False,
        semantics='explicit shape prior, not observed or certified opacity',
        state_codes={'unknown': -1, 'transparent_prior': 0, 'opaque_prior': 1, 'continuous_retained': 2})
    state = np.where(baseline.supported, 2, -1).astype(np.int8)
    if stats['noise_energy'] == 0:
        return OccupancyResult(baseline, _readonly(state), {}, dict(common, active=False,
            reason='zero calibrated covariance: original baseline object and arrays unchanged'))
    costs = build_occupancy_costs(stats, baseline, config)
    binary, solver = solve_occupancy_costs(costs)
    state[baseline.supported] = binary[baseline.supported]
    alpha, colors = baseline.alpha.copy(), baseline.premultiplied.copy()
    transparent, opaque = state == 0, state == 1
    alpha[transparent], colors[transparent] = 0, 0
    alpha[opaque], colors[opaque] = 1, costs['opaque_colors'][opaque]
    changed = (alpha != baseline.alpha) | np.any(colors != baseline.premultiplied, axis=-1)
    prior = dict(common, active=True, solver=solver,
        changed_pixels=int(changed.sum()), continuous_retained_pixels=int((state == 2).sum()),
        prior_transparent_pixels=int(transparent.sum()), prior_opaque_pixels=int(opaque.sum()),
        fractional_baseline_snapped_pixels=int((((baseline.alpha > 0) & (baseline.alpha < 1))
                                               & (transparent | opaque)).sum()),
        limitations=['Endpoint-compatible partial alpha may be snapped by the declared shape prior.',
            'Camouflaged thin artwork and unseen redraw changes can satisfy these costs and still be erased.',
            'A common-occupancy color edge is evidence for a prior weight, not a material-identity certificate.',
            'Zero/missing pair evidence produces no graph edge; it does not extend support.',
            'Noise counts are observed views, not effective independent sample counts.',
            'Original baseline rank/support remain unchanged and do not certify prior labels.'])
    report = deepcopy(baseline.report)
    report['occupancy_prior'] = prior
    drawing = replace(baseline, alpha=_readonly(alpha), premultiplied=_readonly(colors), report=report)
    diagnostics = {key: _readonly(costs[key]) for key in ('unary', 'admissible', 'active',
        'endpoint_sse', 'continuous_sse', 'allowance', 'arithmetic_allowance')}
    for axis, name in enumerate(('horizontal', 'vertical')):
        diagnostics[name+'_weight'] = _readonly(costs['weights'][axis])
        diagnostics[name+'_pair_sse'] = _readonly(costs['pair_profile_sse'][axis])
        diagnostics[name+'_joint_views'] = _readonly(stats['pairs'][axis]['count'])
    diagnostics['state'] = _readonly(state)
    return OccupancyResult(drawing, _readonly(state), diagnostics, prior)
