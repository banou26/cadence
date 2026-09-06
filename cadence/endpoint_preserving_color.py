"""Preserve exact incoming endpoints still compatible with a color proposal.

This is a declared conservative selection rule, not an opacity measurement.
It does not refit, average alpha, relax a source cap or alter source evidence.
"""
from copy import deepcopy

import numpy as np


REASON = 'endpoint_compatible_abstention'
REASON_CODE = 12
FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def _same_bytes(first, second):
    return (first.shape == second.shape and first.dtype == second.dtype
        and np.ascontiguousarray(first).tobytes() == np.ascontiguousarray(second).tobytes())


def constrain_color_updates(incoming_arrays, incoming_state, proposal_arrays,
                            proposal_diagnostics, proposal_summary):
    """Return copied arrays, diagnostics and filtered tiled-proposal summary.

    Only originally accepted exact-endpoint recipients are eligible for veto.
    Membership uses the closed archived full-union interval with NO epsilon.
    Incoming continuous pixels are never protected by this rule. A veto restores
    incoming premultiplied color, alpha and state together, byte for byte.

    Original interval, source-cost and donor-radius maps remain proposal
    evidence; source-cap claims apply ONLY to the filtered accepted mask.
    The zero-color bypass permits an empty summary only for unchanged input.
    """
    if not all(isinstance(value, dict) for value in
               (incoming_arrays, proposal_arrays, proposal_diagnostics, proposal_summary)):
        raise ValueError('dictionary arrays, diagnostics and summary required')
    if set(incoming_arrays) != set(proposal_arrays) or not set(FIELDS).issubset(incoming_arrays):
        raise ValueError('matching drawing-array keys with original support metadata required')
    for name in incoming_arrays:
        first, second = incoming_arrays[name], proposal_arrays[name]
        if not isinstance(first, np.ndarray) or not isinstance(second, np.ndarray):
            raise ValueError('drawing dictionary values must be arrays')
        if first.shape != second.shape or first.dtype != second.dtype:
            raise ValueError('proposal must preserve original array shapes and dtypes')
        if name not in ('alpha', 'premultiplied') and not _same_bytes(first, second):
            raise ValueError('proposal changed original support or other metadata')
    shape = incoming_arrays['alpha'].shape
    if len(shape) != 2:
        raise ValueError('two-dimensional alpha canvas required')
    for drawing in (incoming_arrays, proposal_arrays):
        alpha, color = drawing['alpha'], drawing['premultiplied']
        if (color.shape != (*shape, 3) or any(drawing[name].shape != shape for name in FIELDS[2:])
                or not np.issubdtype(alpha.dtype, np.floating) or not np.issubdtype(color.dtype, np.floating)
                or not np.isfinite(alpha).all() or not np.isfinite(color).all()
                or (alpha < 0).any() or (alpha > 1).any()):
            raise ValueError('finite float alpha/color arrays on the original canvas required')
    incoming_state = np.asarray(incoming_state)
    state = np.asarray(proposal_diagnostics.get('state', incoming_state))
    if (incoming_state.shape != shape or state.shape != shape or incoming_state.dtype != state.dtype
            or not np.issubdtype(state.dtype, np.integer)):
        raise ValueError('matching integer original and proposal state arrays required')
    arrays, diagnostic, summary = deepcopy(proposal_arrays), deepcopy(proposal_diagnostics), deepcopy(proposal_summary)
    diagnostic['state'] = state.copy()
    policy = dict(rule='preserve incoming exact alpha 0 or 1 inside closed full-union interval',
        epsilon=0, continuous_incoming_protected=False, refitted=False, source_caps_relaxed=False,
        restored_fields=['premultiplied', 'alpha', 'state'],
        retained_interval_cost_radius_maps='original proposal evidence, not recomputed for restored incoming pixels',
        semantics='conservative prior preservation, not certified opacity or unchanged artwork')
    if 'color_segment_accepted' not in diagnostic:
        if summary or not _same_bytes(state, incoming_state) or any(
                not _same_bytes(incoming_arrays[name], proposal_arrays[name]) for name in incoming_arrays):
            raise ValueError('missing color diagnostics require an empty summary and exact unchanged bypass')
        policy.update(original_accepted_pixels=0, endpoint_compatible_pixels=0, retained_accepted_pixels=0)
        summary.update(accepted_pixels=0, changed_pixels=0, accepted=[])
        summary['endpoint_preservation'] = policy
        return arrays, diagnostic, summary
    required = ('color_segment_reasons', 'color_segment_alpha_interval', 'color_segment_changed',
                'color_segment_source_ceiling', 'color_segment_emitted_source_cost')
    if any(name not in diagnostic for name in required):
        raise ValueError('complete original tiled color diagnostics required')
    accepted = np.asarray(diagnostic['color_segment_accepted'])
    reasons = np.asarray(diagnostic['color_segment_reasons'])
    interval = np.asarray(diagnostic['color_segment_alpha_interval'])
    if (accepted.dtype != np.bool_ or accepted.shape != shape or reasons.shape != shape
            or not np.issubdtype(reasons.dtype, np.integer) or interval.shape != (*shape, 2)
            or not np.issubdtype(interval.dtype, np.floating)):
        raise ValueError('boolean accepted mask, integer reasons and float union intervals required')
    for name in required[2:]:
        if np.asarray(diagnostic[name]).shape != shape:
            raise ValueError('proposal diagnostic canvas mismatch')
    missing = np.isnan(interval).all(axis=-1)
    finite = np.isfinite(interval).all(axis=-1)
    bounded = finite & (interval[..., 0] >= 0) & (interval[..., 1] <= 1) & (interval[..., 0] <= interval[..., 1])
    if np.any(~missing & ~bounded) or np.any(accepted & ~bounded):
        raise ValueError('accepted intervals must be finite ordered closed subsets of [0,1]')
    cost = np.asarray(diagnostic['color_segment_emitted_source_cost'])[accepted]
    ceiling = np.asarray(diagnostic['color_segment_source_ceiling'])[accepted]
    if not np.isfinite(cost).all() or not np.isfinite(ceiling).all() or np.any(cost > ceiling):
        raise ValueError('original accepted stored proposals must already satisfy finite source caps')
    codes = summary.get('reason_codes', {})
    code_values = list(codes.values())
    if ('accepted' not in codes or len(set(code_values)) != len(code_values)
            or REASON in codes or REASON_CODE in code_values
            or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in code_values)
            or not np.isin(reasons, code_values).all() or not np.array_equal(accepted, reasons == codes['accepted'])):
        raise ValueError('unmodified unique original reason codes and matching accepted mask required')
    if np.iinfo(reasons.dtype).max < REASON_CODE:
        raise ValueError('reason dtype cannot represent endpoint-preserving abstention')
    if (np.any(state[accepted] != 3) or not _same_bytes(state[~accepted], incoming_state[~accepted])
            or any(not _same_bytes(proposal_arrays[name][~accepted], incoming_arrays[name][~accepted])
                   for name in ('alpha', 'premultiplied'))):
        raise ValueError('original accepted-only proposal merge or state is inconsistent')
    if incoming_arrays['supported'].dtype != np.bool_ or np.any(accepted & ~incoming_arrays['supported']):
        raise ValueError('accepted proposal cannot promote original support')
    records = summary.get('accepted')
    if not isinstance(records, list) or summary.get('accepted_pixels') != int(accepted.sum()):
        raise ValueError('original accepted records and count required')
    indices = []
    for record in records:
        index = record.get('index') if isinstance(record, dict) else None
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise ValueError('accepted record index must be an integer')
        indices.append(int(index))
    if len(set(indices)) != len(indices) or set(indices) != set(np.flatnonzero(accepted)):
        raise ValueError('accepted records must cover the original accepted mask exactly')
    current_alpha = incoming_arrays['alpha']
    endpoints = (current_alpha == 0) | (current_alpha == 1)
    preserved = accepted & endpoints & (interval[..., 0] <= current_alpha) & (current_alpha <= interval[..., 1])
    retained = accepted & ~preserved
    for name in ('alpha', 'premultiplied'):
        arrays[name][preserved] = incoming_arrays[name][preserved]
    diagnostic['state'][preserved] = incoming_state[preserved]
    diagnostic['color_segment_originally_accepted'] = accepted.copy()
    diagnostic['color_segment_endpoint_preserved'] = preserved.copy()
    diagnostic['color_segment_accepted'] = retained.copy()
    diagnostic['color_segment_reasons'][preserved] = REASON_CODE
    changed = (arrays['alpha'] != incoming_arrays['alpha']) | np.any(
        arrays['premultiplied'] != incoming_arrays['premultiplied'], axis=-1)
    diagnostic['color_segment_changed'] = changed
    summary['reason_codes'][REASON] = REASON_CODE
    summary['reason_counts'] = {name: int((diagnostic['color_segment_reasons'] == code).sum())
                               for name, code in summary['reason_codes'].items()}
    summary['accepted'] = [record for record in records if retained.ravel()[record['index']]]
    summary['endpoint_compatible_abstentions'] = [record for record in records if preserved.ravel()[record['index']]]
    summary['accepted_pixels'], summary['changed_pixels'] = int(retained.sum()), int(changed.sum())
    summary['abstentions_byte_exact_to_incoming_prior'] = True
    policy.update(original_accepted_pixels=int(accepted.sum()), endpoint_compatible_pixels=int(preserved.sum()),
        retained_accepted_pixels=int(retained.sum()))
    summary['endpoint_preservation'] = policy
    summary['source_caps_apply_to'] = 'filtered accepted stored proposals only; restored incoming endpoints keep their original separate prior scope'
    return arrays, diagnostic, summary
