"""One-way opaque-to-stored-profile expansion of a frozen source/prior model.

This restores an existing conditioned estimate, not neighboring artwork or a
new alpha fit. Lower declared energy does not certify the latent drawing.
"""
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from .inverse_drawing import InverseDrawing, _readonly
from .occupancy_graph import solve_occupancy_costs


@dataclass(frozen=True)
class ProfileRecoveryResult:
    drawing: InverseDrawing
    state: np.ndarray
    diagnostics: dict
    report: dict


def rounding_radius(values):
    """Conservative half-width of the original float32 rounding cell."""
    values = np.asarray(values)
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('finite float32 archived coefficients required')
    x = values.astype(np.float64)
    upper = np.nextafter(values, np.float32(np.inf)).astype(np.float64)-x
    lower = x-np.nextafter(values, np.float32(-np.inf)).astype(np.float64)
    return .5*np.maximum(upper, lower)


def source_storage_allowance(independent, continuous_sse, precision):
    """Upper bound on stored-coefficient SSE increase, not a measured residual.

For each source B in [0,255]^3, coefficient rounding changes predicted RGB by
at most rP+255*rAlpha componentwise. Apply the spectral W bound and triangle
inequality to the pre-storage residual stack, retaining temporal correlation.
"""
    w = np.asarray(precision)
    if (w.shape != (3, 3) or w.dtype.kind not in 'fiu' or not np.isfinite(w).all()
            or not np.allclose(w, w.T, rtol=0, atol=1e-12)):
        raise ValueError('finite symmetric3x3 source precision required')
    eigenvalues = np.linalg.eigvalsh((w+w.T)/2)
    if eigenvalues[0] <= 0:
        raise ValueError('positive-definite source precision required')
    loss = np.asarray(continuous_sse)
    if loss.shape != independent.alpha.shape or not np.isfinite(loss).all() or (loss < 0).any():
        raise ValueError('finite nonnegative pre-storage source SSE required')
    radius = rounding_radius(independent.premultiplied)+255*rounding_radius(independent.alpha)[..., None]
    delta = np.sqrt(independent.observation_count.astype(np.float64)*eigenvalues[-1]*np.sum(radius*radius, axis=-1))
    bound = 2*np.sqrt(loss)*delta+delta*delta
    if not np.isfinite(bound).all():
        raise ValueError('storage allowance exceeds finite range')
    return bound


def _validate_drawing(drawing):
    if not isinstance(drawing, InverseDrawing):
        raise ValueError('InverseDrawing required')
    a, p = np.asarray(drawing.alpha), np.asarray(drawing.premultiplied)
    if (a.ndim != 2 or min(a.shape) < 1 or p.shape != (*a.shape, 3)
            or a.dtype != np.float32 or p.dtype != np.float32
            or not np.isfinite(a).all() or not np.isfinite(p).all()
            or (a < 0).any() or (a > 1).any() or (p < 0).any() or (p > 255).any()):
        raise ValueError('bounded float32 canonical alpha and premultiplied BGR required')
    tolerance = rounding_radius(p)+255*rounding_radius(a)[..., None]
    if np.any(p.astype(float)-255*a.astype(float)[..., None] > tolerance):
        raise ValueError('premultiplied colors violate physical bounds beyond storage rounding')
    for name in ('supported', 'observation_count', 'information_ratio'):
        values = np.asarray(getattr(drawing, name))
        if values.shape != a.shape or not np.isfinite(values).all():
            raise ValueError('canonical metadata shape/finite mismatch')
    if (drawing.supported.dtype != bool or drawing.observation_count.dtype.kind not in 'iu'
            or (drawing.observation_count < 0).any() or (drawing.information_ratio < 0).any()
            or np.any(drawing.supported & (drawing.observation_count == 0))):
        raise ValueError('invalid support/count/information metadata')


def _same_pixels(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return np.zeros(a.shape[:2], bool)
    bytes_equal = (np.ascontiguousarray(a).view(np.uint8).reshape(*a.shape[:2], -1)
                   == np.ascontiguousarray(b).view(np.uint8).reshape(*b.shape[:2], -1))
    return bytes_equal.all(axis=-1)


def expansion_costs(alpha, profile_alpha, eligible, keep, profile, horizontal, vertical):
    """Exact binary representation of source scores plus weighted alpha TV."""
    unary = np.stack((keep, profile), axis=-1).astype(np.float64).copy()
    moves = []
    for axis, weights in enumerate((horizontal, vertical)):
        first, second = (np.s_[:, :-1], np.s_[:, 1:]) if axis == 0 else (np.s_[:-1], np.s_[1:])
        ei, ej = eligible[first], eligible[second]
        ai, aj = profile_alpha[first], profile_alpha[second]
        both = ei & ej
        capacity = np.where(both, weights*(1-np.maximum(ai, aj)), 0)
        if (capacity < 0).any():
            raise ValueError('opaque-to-profile move is not submodular')
        unary[..., 1][first] += np.where(both, weights*np.maximum(aj-ai, 0), 0)
        unary[..., 1][second] += np.where(both, weights*np.maximum(ai-aj, 0), 0)
        for own, other, active in ((first, second, ei & ~ej), (second, first, ej & ~ei)):
            unary[..., 0][own] += np.where(active, weights*np.abs(1-alpha[other]), 0)
            unary[..., 1][own] += np.where(active, weights*np.abs(profile_alpha[own]-alpha[other]), 0)
        moves.append(capacity)
    unary[~eligible] = 0
    offset = unary.min(axis=-1)
    unary -= offset[..., None]
    return dict(unary=unary, admissible=np.repeat(eligible[..., None], 2, axis=-1), active=eligible,
                weights=moves), offset


def direct_energy(alpha, eligible, selected, keep, profile, horizontal, vertical):
    data = float(np.where(selected, profile, keep)[eligible].sum(dtype=np.float64))
    boundary = float((horizontal*np.abs(alpha[:, :-1]-alpha[:, 1:])).sum(dtype=np.float64)
        +(vertical*np.abs(alpha[:-1]-alpha[1:])).sum(dtype=np.float64))
    return data+boundary


def recover_continuous_profile(current, independent, complexity, diagnostics, current_state, *, precision,
                               zero_noise_confirmed=False, zero_noise_provenance=None):
    if not isinstance(zero_noise_confirmed, bool):
        raise ValueError('explicit boolean zero-noise declaration required')
    if zero_noise_confirmed and (not isinstance(zero_noise_provenance, str) or not zero_noise_provenance.strip()):
        raise ValueError('zero-noise bypass requires bound calibration provenance')
    for drawing in (current, independent, complexity):
        _validate_drawing(drawing)
        if drawing.drawing_id != current.drawing_id or drawing.outside_known != current.outside_known:
            raise ValueError('drawing identity/exterior declarations differ')
        for name in ('supported', 'observation_count', 'information_ratio'):
            a, b = getattr(drawing, name), getattr(current, name)
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise ValueError('source support/count/information changed')
    shape = current.alpha.shape
    state, old_state = np.asarray(current_state), np.asarray(diagnostics['state'])
    if (state.shape != shape or old_state.shape != shape or state.dtype != np.int8 or old_state.dtype != np.int8
            or not np.isin(state, [-1, 0, 1, 2, 3, 4]).all() or not np.isin(old_state, [-1, 0, 1, 2]).all()
            or np.any((state == -1) != ~current.supported) or np.any((old_state == -1) != ~current.supported)
            or np.any((state == 1) & (current.alpha != 1))
            or np.any((state == 0) & (current.alpha != 0))
            or np.any((old_state == 1) & (complexity.alpha != 1))
            or np.any((old_state == 0) & (complexity.alpha != 0))):
        raise ValueError('invalid current or archived complexity state')
    if zero_noise_confirmed:
        for drawing in (independent, complexity):
            if not (_same_pixels(current.alpha, drawing.alpha).all()
                    and _same_pixels(current.premultiplied, drawing.premultiplied).all()):
                raise ValueError('zero-noise bypass requires byte-identical archived drawings')
        source_storage_allowance(independent, np.zeros(shape), precision)
        report = dict(method='explicit calibrated zero-noise byte-exact bypass',
            zero_noise_confirmed=True, zero_noise_provenance=zero_noise_provenance,
            eligible_pixels=0, recovered_pixels=0, source_oracle_used=False,
            preserved_source_support_count_information=True, preserved_downstream_changes=True,
            emitted_profile_bytes_unchanged=True, initial_declared_energy=None,
            final_declared_energy=None, declared_energy_reduction=0.,
            state_codes={'recovered_fixed_profile': 4})
        return ProfileRecoveryResult(current, _readonly(state),
            {'state': _readonly(state), 'eligible': _readonly(np.zeros(shape, bool)),
             'selected': _readonly(np.zeros(shape, bool))}, report)
    endpoints = np.asarray(diagnostics['penalized_endpoint_sse'])
    if endpoints.shape != (*shape, 2):
        raise ValueError('two frozen endpoint scores per canonical pixel required')
    keep = endpoints[..., 1]
    profile = np.asarray(diagnostics['penalized_continuous_sse'])
    noise, arithmetic = np.asarray(diagnostics['noise_energy_sum']), np.asarray(diagnostics['arithmetic_allowance'])
    for values in (keep, profile, noise, arithmetic):
        if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('finite nonnegative frozen source scores/allowances required')
    horizontal, vertical = (np.asarray(diagnostics[name], dtype=np.float64) for name in ('horizontal_weight', 'vertical_weight'))
    for weights, expected, visible in ((horizontal, (shape[0], shape[1]-1), current.supported[:, :-1] & current.supported[:, 1:]),
                                      (vertical, (shape[0]-1, shape[1]), current.supported[:-1] & current.supported[1:])):
        if weights.shape != expected or not np.isfinite(weights).all() or (weights < 0).any() or np.any(weights[~visible] != 0):
            raise ValueError('invalid frozen boundary weights or unknown boundary edges')
    unchanged = _same_pixels(current.alpha, complexity.alpha) & _same_pixels(current.premultiplied, complexity.premultiplied)
    eligible = current.supported & (state == 1) & (old_state == 1) & unchanged & (noise > 0)
    eligible &= (independent.alpha > 0) & (independent.alpha < 1)
    storage = source_storage_allowance(independent, diagnostics['continuous_sse'], precision)
    profile = profile.astype(np.float64)+storage+arithmetic
    alpha = current.alpha.astype(np.float64)
    proposal_alpha = independent.alpha.astype(np.float64)
    costs, offset = expansion_costs(alpha, proposal_alpha, eligible, keep, profile, horizontal, vertical)
    initial = direct_energy(alpha, eligible, np.zeros(shape, bool), keep, profile, horizontal, vertical)
    selected = np.zeros(shape, bool)
    solver = {'method': 'no eligible opaque pixels', 'total_energy': 0.}
    if eligible.any():
        labels, solver = solve_occupancy_costs(costs)
        selected = eligible & (labels == 1)
    proposed = np.where(selected, proposal_alpha, alpha)
    candidate = direct_energy(proposed, eligible, selected, keep, profile, horizontal, vertical)
    active_boundary = float((horizontal*(eligible[:, :-1] | eligible[:, 1:])*np.abs(proposed[:, :-1]-proposed[:, 1:])).sum()
        +(vertical*(eligible[:-1] | eligible[1:])*np.abs(proposed[:-1]-proposed[1:])).sum())
    direct_active = float(np.where(selected, profile, keep)[eligible].sum())+active_boundary
    graph_active = float(solver.get('total_energy', 0.))+float(offset[eligible].sum())
    check_tolerance = 2048*np.finfo(float).eps*max(1., abs(direct_active), abs(graph_active))*max(1, int(eligible.sum()))
    if abs(direct_active-graph_active) > check_tolerance:
        raise RuntimeError('binary representation differs from direct alpha-TV energy')
    # An exact full-energy tie never authorizes changing the incoming drawing.
    if candidate >= initial:
        selected[:] = False
        candidate = initial
    state_out = state.copy()
    state_out[selected] = 4
    if selected.any():
        out_alpha, out_p = current.alpha.copy(), current.premultiplied.copy()
        out_alpha[selected] = independent.alpha[selected]
        out_p[selected] = independent.premultiplied[selected]
    else:
        out_alpha, out_p = current.alpha, current.premultiplied
    report = dict(method='one-way opaque-to-stored-conditioned-profile alpha-TV expansion',
        eligible_pixels=int(eligible.sum()), recovered_pixels=int(selected.sum()), source_oracle_used=False,
        initial_declared_energy=initial, final_declared_energy=candidate, declared_energy_reduction=initial-candidate,
        graph_direct_energy_residual=abs(direct_active-graph_active), graph_direct_energy_tolerance=check_tolerance,
        solver=solver, precision=np.asarray(precision).tolist(), source_background_code_bounds=[0, 255],
        profile_storage_allowance_sum=float(storage[selected].sum()), profile_storage_allowance_is_measured_sse=False,
        arithmetic_allowance_sum=float(arithmetic[selected].sum()), state_codes={'recovered_fixed_profile': 4},
        preserved_source_support_count_information=True, preserved_downstream_changes=True,
        emitted_profile_bytes_unchanged=True, no_neighbor_color_or_alpha_averaging=True,
        global_energy_tie_preserves_incoming=True,
        limitations=['Declared energy uses frozen pre-storage source profiles plus explicit conservative rounding allowances.',
            'Weighted absolute alpha differences extend the old binary prior; weights are not refitted.',
            'The independent profile can also be wrong under weak excitation or correlated grain.',
            'This restricted binary expansion is not a global optimum over arbitrary RGBA and does not certify artwork.'])
    output_report = deepcopy(current.report)
    output_report['profile_recovery'] = report
    drawing = replace(current, alpha=_readonly(out_alpha), premultiplied=_readonly(out_p), report=output_report) if selected.any() else current
    diagnostic = {key: _readonly(value) for key, value in dict(eligible=eligible, selected=selected, state=state_out,
        unary_keep=costs['unary'][..., 0], unary_profile=costs['unary'][..., 1], source_storage_allowance=storage,
        horizontal_move_weight=costs['weights'][0], vertical_move_weight=costs['weights'][1]).items()}
    return ProfileRecoveryResult(drawing, _readonly(state_out), diagnostic, report)
