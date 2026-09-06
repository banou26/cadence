"""Bounded empirical null-domain expansion, not certified material removal.

Only caller-selected pixels with available matched-null controls can acquire a
new transparent endpoint. Original endpoint costs, opaque permissions and pair
scales remain unchanged. Two identically bounded graph cuts isolate changes
caused by the new null permissions; only transparent outcomes are emitted.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib

import numpy as np

from .inverse_drawing import InverseDrawing, _readonly
from .occupancy_graph import OccupancyConfig, solve_occupancy_costs


@dataclass(frozen=True)
class NullDomainResult:
    drawing: InverseDrawing
    state: np.ndarray
    diagnostics: dict
    report: dict


def _hash(value):
    array = np.ascontiguousarray(value)
    prefix = repr((array.shape, array.dtype.str)).encode('ascii')
    return hashlib.sha256(prefix+array.tobytes()).hexdigest()


def _numeric(value, shape, name, *, nonnegative=False):
    array = np.asarray(value)
    if (array.shape != shape or array.dtype.kind not in 'iuf' or not np.isfinite(array).all()
            or (nonnegative and (array < 0).any())):
        raise ValueError('finite compatible '+name+' required')
    return array


def _boolean(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype != bool:
        raise ValueError('compatible boolean '+name+' required')
    return array


def _weights(diagnostics, shape, settings, original_active, observation_count):
    potential, fingerprints = [], {}
    for axis, name in enumerate(('horizontal', 'vertical')):
        pair_shape = (shape[0], max(0, shape[1]-1)) if axis == 0 else (max(0, shape[0]-1), shape[1])
        profile = _numeric(diagnostics[name+'_pair_sse'], pair_shape, 'pair profile', nonnegative=True)
        energy = _numeric(diagnostics[name+'_noise_energy_sum'], pair_shape, 'pair energy', nonnegative=True)
        count = _numeric(diagnostics[name+'_joint_views'], pair_shape, 'pair count', nonnegative=True)
        original = _numeric(diagnostics[name+'_weight'], pair_shape, 'original pair weight', nonnegative=True)
        if count.dtype.kind not in 'iu':
            raise ValueError('integer pair counts required')
        maximum_count = (np.minimum(observation_count[:, :-1], observation_count[:, 1:]) if axis == 0
            else np.minimum(observation_count[:-1], observation_count[1:]))
        if (count > maximum_count).any():
            raise ValueError('joint source counts exceed original endpoint observation counts')
        contrast = np.zeros(pair_shape)
        np.divide(profile, settings.boundary_contrast_factor*energy, out=contrast, where=energy > 0)
        weight = settings.boundary_energy_factor*energy*np.exp(-contrast)
        weight[count < settings.minimum_edge_views] = 0
        both = (original_active[:, :-1] & original_active[:, 1:] if axis == 0
            else original_active[:-1] & original_active[1:])
        reproduced = np.where(both, weight, 0)
        if not np.array_equal(reproduced, original):
            raise ValueError('original pair weights do not reproduce the supplied original config')
        potential.append(weight)
        for suffix, value in (('pair_sse', profile), ('noise_energy_sum', energy),
                              ('joint_views', count), ('weight', original)):
            fingerprints[name+'_'+suffix] = _hash(value)
    return potential, fingerprints


def _bounded_weights(potential, active):
    return [np.where(active[:, :-1] & active[:, 1:], potential[0], 0),
            np.where(active[:-1] & active[1:], potential[1], 0)]


def fit_null_domain_graph(incoming_drawing, incoming_state, original_diagnostics,
                          empirical_caps, available, candidate_mask, *, config=None):
    """Apply null-only differences between controlled original/expanded cuts.

Empirical caps are raw original-W source SSE gains above the continuous fit,
NOT probabilities or confidence bounds. Their matching-control and validation
provenance is an external caller contract. No controls are estimated here.

Latest exact-alpha 0/1 nonmutable pixels supply fixed graph labels. State 3,
unsupported pixels and unchanged continuous pixels have no binary surrogate,
so their incident edges are absent in BOTH cuts. A newly admitted continuous
candidate with a forbidden opaque endpoint is explicitly null-only, not a
hidden keep-versus-null objective. Weak/camouflaged art can therefore be erased.
"""
    settings = OccupancyConfig() if config is None else config
    if not isinstance(incoming_drawing, InverseDrawing) or not isinstance(settings, OccupancyConfig):
        raise ValueError('InverseDrawing and original OccupancyConfig required')
    drawing = incoming_drawing
    shape = np.shape(drawing.alpha)
    if len(shape) != 2 or min(shape) < 1 or np.prod(shape) > settings.maximum_pixels:
        raise ValueError('bounded nonempty canonical canvas required')
    alpha = _numeric(drawing.alpha, shape, 'incoming alpha', nonnegative=True)
    color = _numeric(drawing.premultiplied, (*shape, 3), 'incoming premultiplied color', nonnegative=True)
    supported = _boolean(drawing.supported, shape, 'original support')
    count = _numeric(drawing.observation_count, shape, 'observation count', nonnegative=True)
    information = _numeric(drawing.information_ratio, shape, 'information ratio', nonnegative=True)
    state = np.asarray(incoming_state)
    if (state.shape != shape or state.dtype.kind not in 'iu' or not np.isin(state, [-1, 0, 1, 2, 3]).all()
            or count.dtype.kind not in 'iu' or (supported & (count == 0)).any() or (alpha > 1).any()
            or (color > 255*alpha.astype(float)[..., None]+8*np.finfo(np.float32).eps*255).any()
            or (color[alpha == 0] != 0).any() or ((state == 0) & (alpha != 0)).any()
            or ((state == 1) & (alpha != 1)).any()):
        raise ValueError('physical incoming arrays, state codes and nonempty supported observations required')
    candidate = _boolean(candidate_mask, shape, 'fixed candidate census')
    present = _boolean(available, shape, 'available empirical controls')
    caps = np.asarray(empirical_caps)
    if (caps.shape != shape or caps.dtype.kind not in 'iuf' or not np.isfinite(caps[present]).all()
            or (caps[present] < 0).any()):
        raise ValueError('finite nonnegative available empirical source-cost caps required')
    original = original_diagnostics
    if not isinstance(original, dict):
        raise ValueError('original complexity diagnostics required')
    required = {'unary', 'admissible', 'active', 'endpoint_sse', 'continuous_sse',
                'effective_endpoint_allowance', 'arithmetic_allowance'}
    required.update(name+'_'+suffix for name in ('horizontal', 'vertical')
        for suffix in ('pair_sse', 'noise_energy_sum', 'joint_views', 'weight'))
    if not required.issubset(original):
        raise ValueError('complete original endpoint and pair diagnostics required')
    unary = _numeric(original['unary'], (*shape, 2), 'original endpoint unaries', nonnegative=True)
    allowed = _boolean(original['admissible'], (*shape, 2), 'original endpoint domains')
    active = _boolean(original['active'], shape, 'original graph nodes')
    endpoint = _numeric(original['endpoint_sse'], (*shape, 2), 'original endpoint source costs', nonnegative=True)
    continuous = _numeric(original['continuous_sse'], shape, 'original continuous source cost', nonnegative=True)
    old_caps = _numeric(original['effective_endpoint_allowance'], (*shape, 2), 'original raw endpoint caps', nonnegative=True)
    arithmetic = _numeric(original['arithmetic_allowance'], shape, 'archived arithmetic allowance', nonnegative=True)
    if not np.array_equal(active, allowed.any(axis=-1)) or (active & ~supported).any():
        raise ValueError('original support and endpoint domains disagree')
    potential, pair_fingerprints = _weights(original, shape, settings, active, count)
    gain = np.maximum(endpoint[..., 0]-continuous, 0)
    effective = old_caps[..., 0].copy()
    effective[present] = np.maximum(effective[present], caps[present])
    mutable = candidate & present & supported & (state != 3) & (alpha != 0)
    admitted = mutable & ~allowed[..., 0] & (effective > old_caps[..., 0]) & (gain <= effective+arithmetic)
    fixed = supported & ~mutable & (state != 3) & ((alpha == 0) | (alpha == 1))
    control_allowed = np.zeros((*shape, 2), bool)
    control_allowed[mutable] = allowed[mutable]
    control_allowed[..., 0][fixed & (alpha == 0)] = True
    control_allowed[..., 1][fixed & (alpha == 1)] = True
    expanded_allowed = control_allowed.copy()
    expanded_allowed[..., 0][admitted] = True
    fingerprints = {name: _hash(value) for name, value in dict(alpha=alpha, premultiplied=color,
        supported=supported, observation_count=count, information_ratio=information, incoming_state=state,
        candidate_mask=candidate, available=present, empirical_caps=caps, original_unary=unary,
        original_admissible=allowed, original_active=active, endpoint_sse=endpoint,
        continuous_sse=continuous, original_endpoint_caps=old_caps, arithmetic_allowance=arithmetic).items()}
    fingerprints.update(pair_fingerprints)
    report = dict(config=asdict(settings), input_sha256=fingerprints,
        candidate_pixels=int(candidate.sum()), available_candidate_pixels=int((candidate & present).sum()),
        mutable_pixels=int(mutable.sum()), newly_admitted_null_pixels=int(admitted.sum()),
        protected_state3_pixels=int(np.count_nonzero(state == 3)), protected_exact_transparent_pixels=int(np.count_nonzero(alpha == 0)),
        fixed_boundary_pixels=int(fixed.sum()), excluded_nonbinary_pixels=int((~mutable & ~fixed).sum()),
        mutable_opaque_domains_changed=False, original_unaries_changed=False, pair_scales_changed=False,
        fixed_boundary_original_domain_overrides=int(np.count_nonzero(fixed
            & np.any(control_allowed != allowed, axis=-1))),
        opaque_domain_preservation_scope='mutable candidates only; fixed context deliberately uses incoming exact endpoint labels',
        empirical_cap_role='externally supplied empirical null-plausibility prior, not a confidence bound',
        matched_control_validation_checked_here=False, opacity_certainty_claimed=False,
        noncandidate_art_changed=False, support_count_information_preserved=True,
        created_opaque_or_painted_pixels=0, original_raw_null_cap_preserved_as_minimum=True,
        limitations=['Weak, camouflaged or noise-compatible genuine artwork may be erased by an admitted null endpoint.',
            'Newly active candidates with no original opaque endpoint are forced null within this binary model.',
            'State 3, unsupported and fixed continuous artwork have no incident binary graph edges.',
            'The expanded cut is an exact binary prior optimum, not a global continuous-alpha optimizer.',
            'Only cut changes attributable to new null permissions are emitted; the emitted array is not claimed to minimize the full graph.',
            'Empirical controls may be spatially and temporally dependent; no independent-sample or universal coverage claim is made.'])
    diagnostics = dict(state=state, null_gain=gain, old_null_cap=old_caps[..., 0], effective_null_cap=effective,
        empirical_caps=caps, available=present, candidate_mask=candidate, mutable=mutable,
        newly_admitted_null=admitted, fixed_boundary=fixed, original_unary=unary,
        control_admissible=control_allowed, expanded_admissible=expanded_allowed)
    if not admitted.any():
        report.update(status='no_null_domain_expansion_identity', changed_pixels=0,
            control_solver=None, expanded_solver=None, graph_cuts_run=0)
        diagnostics['changed'] = np.zeros(shape, bool)
        return NullDomainResult(drawing, incoming_state,
            {key: _readonly(value) for key, value in diagnostics.items()}, report)
    controls = []
    for name, domains in (('control', control_allowed), ('expanded', expanded_allowed)):
        nodes = domains.any(axis=-1)
        weights = _bounded_weights(potential, nodes)
        labels, solver = solve_occupancy_costs(dict(unary=unary, admissible=domains, active=nodes, weights=weights))
        controls.append(labels)
        report[name+'_solver'] = solver
        diagnostics[name+'_state'] = labels
        diagnostics[name+'_horizontal_weight'], diagnostics[name+'_vertical_weight'] = weights
    control, expanded = controls
    changed = mutable & (expanded == 0) & (control != 0)
    if np.any(gain[changed] > effective[changed]+arithmetic[changed]):
        raise RuntimeError('emitted null exceeds its explicit raw source-cost cap')
    new_state = state.copy()
    new_state[changed] = 0
    if changed.any():
        new_alpha, new_color = alpha.copy(), color.copy()
        new_alpha[changed], new_color[changed] = 0, 0
        old_cost = np.where(alpha == 1, endpoint[..., 1], continuous)
        report.update(archived_changed_previous_source_cost=float(old_cost[changed].sum()),
            changed_null_source_cost=float(endpoint[..., 0][changed].sum()),
            archived_changed_source_cost_increase=float((endpoint[..., 0]-old_cost)[changed].sum()),
            changed_raw_null_gain_sum=float(gain[changed].sum()), changed_raw_null_gain_maximum=float(gain[changed].max()),
            changed_above_old_null_cap=int(np.count_nonzero(changed & (gain > old_caps[..., 0]+arithmetic))))
    report.update(status='empirical_null_domain_trial', graph_cuts_run=2, changed_pixels=int(changed.sum()),
        control_cut_difference_from_incoming_endpoint_state=int(np.count_nonzero(
            ((alpha == 0) | (alpha == 1)) & supported & (state != 3) & (control != (alpha == 1)))),
        graph_control_energy=report['control_solver']['total_energy'],
        graph_expanded_energy=report['expanded_solver']['total_energy'])
    diagnostics.update(changed=changed, state=new_state)
    if changed.any():
        drawing_report = deepcopy(drawing.report)
        drawing_report['null_domain_graph'] = deepcopy(report)
        output = replace(drawing, alpha=_readonly(new_alpha), premultiplied=_readonly(new_color), report=drawing_report)
        output_state = _readonly(new_state)
    else:
        output, output_state = drawing, incoming_state
    return NullDomainResult(output, output_state,
        {key: _readonly(value) for key, value in diagnostics.items()}, report)
