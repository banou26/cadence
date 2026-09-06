"""Declared endpoint/profile complexity charges on frozen conditioned evidence.

The coefficient is not AIC, a measured degree of freedom, an IID correction or
a probability bound. Weak translucent and camouflaged artwork can be snapped
incorrectly. No image, mask, registration, color or alpha is spatially blurred.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import numpy as np

from .conditioned_drawing import ConditionedDrawingResult
from .inverse_drawing import _readonly
from .occupancy_graph import OccupancyConfig, _opaque_colors, solve_occupancy_costs


@dataclass(frozen=True)
class EndpointComplexityConfig:
    complexity_factor: float = 2.

    def __post_init__(self):
        value = self.complexity_factor
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value < 0):
            raise ValueError('finite nonnegative declared complexity factor required')
        object.__setattr__(self, 'complexity_factor', float(value))


def fit_endpoint_complexity_prior(conditioned, config=None):
    """Exact binary cut with two fixed profile charges, no new data fitting.

Let h=k*sum(conditional marginal noise energy)/observed count. The model scores
are J0=C0, J1=C1+h and Jcontinuous=Ccontinuous+2h. The equal charges represent
declared color-profile and extra alpha-profile penalties, not parameter counts.
Endpoint domains compare Jendpoint to Jcontinuous plus the existing occupancy
allowance. Consequently the raw transparent/opaque excess caps expand by 2h/h.
Weights use unchanged pair profiles and scales on the newly active domain.
"""
    settings = EndpointComplexityConfig() if config is None else config
    if not isinstance(conditioned, ConditionedDrawingResult) or not isinstance(settings, EndpointComplexityConfig):
        raise ValueError('frozen ConditionedDrawingResult and EndpointComplexityConfig required')
    if settings.complexity_factor == 0:
        return conditioned
    stats, baseline = conditioned.stats, conditioned.baseline
    if not np.any(stats['noise_energy_sum']):
        return conditioned
    prior = OccupancyConfig(**conditioned.report['config'])
    shape = baseline.alpha.shape
    count, energy = np.asarray(stats['count']), np.asarray(stats['noise_energy_sum'])
    if (count.shape != shape or energy.shape != shape or not np.array_equal(count, baseline.observation_count)
            or not np.isfinite(energy).all() or (energy < 0).any() or (energy[count == 0] != 0).any()):
        raise ValueError('finite conditional energies and original data counts required')
    old = conditioned.diagnostics
    endpoint = np.asarray(old['endpoint_sse'])
    continuous = np.asarray(old['continuous_sse'])
    allowance = np.asarray(old['allowance'])
    if (endpoint.shape != (*shape, 2) or continuous.shape != shape or allowance.shape != shape
            or any(not np.isfinite(a).all() or (a < 0).any() for a in (endpoint, continuous, allowance))
            or not np.array_equal(allowance, prior.endpoint_energy_factor*energy)):
        raise ValueError('frozen conditioned endpoint/profile costs and unchanged allowance required')
    average = np.zeros(shape)
    np.divide(energy, count, out=average, where=count > 0)
    charge = settings.complexity_factor*average
    scores = endpoint.copy()
    scores[..., 1] += charge
    profile_score = continuous+2*charge
    offset = np.minimum(scores.min(axis=-1), profile_score)
    unaries = np.maximum(scores-offset[..., None], 0)
    arithmetic = np.asarray(old['arithmetic_allowance'])+64*np.finfo(float).eps*np.maximum(
        1., np.maximum(scores.max(axis=-1), profile_score))
    admissible = scores <= profile_score[..., None]+allowance[..., None]+arithmetic[..., None]
    active = baseline.supported & admissible.any(axis=-1)
    admissible &= active[..., None]
    weights = []
    for axis, name in enumerate(('horizontal', 'vertical')):
        pair = stats['pairs'][axis]
        profile = np.asarray(old[name+'_pair_sse'])
        joint_energy = pair['noise_energy']
        contrast = np.zeros_like(profile)
        np.divide(profile, prior.boundary_contrast_factor*joint_energy, out=contrast, where=joint_energy > 0)
        weight = prior.boundary_energy_factor*joint_energy*np.exp(-contrast)
        both = active[:, :-1] & active[:, 1:] if axis == 0 else active[:-1] & active[1:]
        weight[~both | (pair['count'] < prior.minimum_edge_views)] = 0
        weights.append(weight)
    costs = dict(unary=unaries, admissible=admissible, active=active, weights=weights)
    binary, solver = solve_occupancy_costs(costs)
    state = np.where(baseline.supported, binary, -1).astype(np.int8)
    transparent, opaque = state == 0, state == 1
    alpha, colors = baseline.alpha.copy(), baseline.premultiplied.copy()
    alpha[transparent], colors[transparent] = 0, 0
    opaque_colors = 255*_opaque_colors((stats['mean_b']+stats['mean_d']).reshape(-1, 3), stats['precision'])
    alpha[opaque], colors[opaque] = 1, opaque_colors.reshape(*shape, 3)[opaque]
    raw_excess = np.maximum(endpoint-continuous[..., None], 0)
    effective = allowance[..., None]+np.stack((2*charge, charge), axis=-1)
    selected = active.nonzero()
    selected_labels = state[selected]
    raw_selected = raw_excess[selected][np.arange(len(selected_labels)), selected_labels]
    caps_selected = effective[selected][np.arange(len(selected_labels)), selected_labels]
    if np.any(raw_selected > caps_selected+arithmetic[selected]):
        raise RuntimeError('selected endpoint violates its declared raw source-cost cap')
    promoted = admissible & ~old['admissible']
    new_nodes = active & ~old['active']
    raw_data = float(endpoint[selected][np.arange(len(selected_labels)), selected_labels].sum())
    selected_charge = float(charge[opaque].sum())
    complexity = dict(config=asdict(settings), active=True,
        score_equations={'transparent': 'C0', 'opaque': 'C1 + k * mean_marginal_energy',
                         'continuous': 'Ccontinuous + 2 * k * mean_marginal_energy'},
        mean_energy='sum of supplied conditional marginal trace(W Cov) / original observed count',
        profile_charge_semantics='declared color-profile and extra alpha-profile regularizers, not estimated degrees of freedom',
        raw_transparent_cap='original allowance + 2*k*mean_energy + arithmetic slack',
        raw_opaque_cap='original allowance + k*mean_energy + arithmetic slack',
        new_active_nodes=int(new_nodes.sum()),
        newly_admissible_transparent=int(promoted[..., 0].sum()), newly_admissible_opaque=int(promoted[..., 1].sum()),
        selected_outside_original_domain=int(np.count_nonzero(active & ~np.take_along_axis(
            old['admissible'], np.maximum(np.minimum(state, 1), 0)[..., None], axis=-1)[..., 0])),
        selected_raw_source_sse=raw_data, selected_raw_excess_sse=float(raw_selected.sum()),
        selected_raw_excess_maximum=float(raw_selected.max(initial=0)),
        selected_raw_excess_above_old_allowance=float(np.maximum(raw_selected-allowance[selected], 0).sum()),
        selected_complexity_charge=selected_charge, subtracted_unary_offset=float(offset[active].sum()),
        raw_plus_prior_and_boundary_energy=raw_data+selected_charge+solver['boundary_energy'],
        prior_transparent_pixels=int(transparent.sum()), prior_opaque_pixels=int(opaque.sum()),
        continuous_retained_pixels=int((state == 2).sum()),
        changed_from_conditioned_occupancy=int(np.count_nonzero((alpha != conditioned.drawing.alpha)
            | np.any(colors != conditioned.drawing.premultiplied, axis=-1))),
        source_evidence_recomputed=False, conditioned_independent_fit_unchanged=True,
        support_count_information_preserved=True, opacity_certainty_claimed=False,
        iid_samples_assumed=False, calibrated_probability_bound=False,
        limitations=['Weak fractional alpha may be snapped despite genuine translucency.',
            'Weak isolated or source-camouflaged opaque artwork may be erased.',
            'A per-view average marginal energy is a declared prior scale, not a correction for correlated temporal fitting optimism.',
            'Expanded endpoint domains deliberately permit additional raw source error; every cap remains explicit.',
            'An exact finite graph optimum does not establish physical opacity or novel-background reconstruction quality.'])
    report = deepcopy(conditioned.report)
    report['conditioned_occupancy_report'] = deepcopy(conditioned.report)
    report['endpoint_complexity_prior'] = complexity
    report.update(solver=solver, prior_transparent_pixels=int(transparent.sum()),
        prior_opaque_pixels=int(opaque.sum()), continuous_retained_pixels=int((state == 2).sum()),
        changed_pixels=complexity['changed_from_conditioned_occupancy'],
        changed_pixels_reference='frozen conditioned occupancy before this additional prior')
    drawing_report = deepcopy(baseline.report)
    drawing_report['occupancy_prior'] = deepcopy(report)
    drawing = replace(baseline, alpha=_readonly(alpha), premultiplied=_readonly(colors), report=drawing_report)
    diagnostics = dict(old)
    diagnostics.update({k: _readonly(v) for k, v in dict(unary=unaries, admissible=admissible, active=active,
        arithmetic_allowance=arithmetic, state=state, complexity_charge=charge,
        penalized_endpoint_sse=scores, penalized_continuous_sse=profile_score,
        unary_offset=offset, raw_endpoint_excess=raw_excess, effective_endpoint_allowance=effective).items()})
    for name, weight in zip(('horizontal', 'vertical'), weights):
        diagnostics[name+'_weight'] = _readonly(weight)
    return replace(conditioned, drawing=drawing, state=_readonly(state), diagnostics=diagnostics, report=report)
