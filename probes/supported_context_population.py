"""Pure supported-population classification; availability is not reliability."""
from collections.abc import Mapping

import numpy as np


SIDE_STATES = dict(not_evaluated=0, occluded=1, missing=2, censored=3, observed=4, exterior=5)
REASONS = dict(unsupported=0, disabled_clean=1, disabled_anchor=2, disabled_clean_anchor=3,
    candidate=4, query_occluded=5, held_occluded=6, both_occluded=7,
    query_missing=8, held_missing=9, both_missing=10, query_censored=11,
    held_censored=12, both_censored=13, query_missing_held_censored=14, query_censored_held_missing=15)
CONTEXT_FIELDS = {'bits', 'censored', 'exterior', 'visible', 'background_bits'}
POLICY = dict(schema='supported_context_population_v1', population='explicit accepted screen support',
    candidates='unoccluded non-anchor grain support with both complete contexts',
    source_ids='absolute ordered same-art IDs in [0,63], never renumbered',
    censoring='any censored matching original invalidates that complete observed side',
    held_self_inclusion='missing held member is ineligible; complete source verification remains external',
    exterior='explicit certified visible outside-canvas only, never inferred from empty bits',
    group_order='lexicographic exact uint64 query bits, held bits, query exterior, held exterior',
    member_order='row-major screen indices within stable group membership',
    availability_is_reliability=False, native_admission=False, threshold_selected=False)


def _readonly(value):
    value = np.ascontiguousarray(value)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name+' must be an explicit nonempty provenance or identity')
    return value


def _integer(value, name, lower, upper):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not lower <= int(value) <= upper):
        raise ValueError(name+' must be an integer in the declared range')
    return int(value)


def _pair(value, name, lower, upper):
    try:
        values = tuple(value)
    except TypeError as error:
        raise ValueError(name+' requires two integers') from error
    if len(values) != 2:
        raise ValueError(name+' requires two integers')
    return tuple(_integer(v, name, lower, upper) for v in values)


def _array(value, shape, dtype, name):
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
        raise ValueError(name+' must have the exact declared NumPy shape and dtype')
    return value


def _outside(shape, local_shape, position):
    # Use Python integers before clipping so extreme int64 positions cannot wrap.
    height, width = shape
    local_height, local_width = local_shape
    x, y = position
    left, right = max(0, x), min(width, x+local_width)
    top, bottom = max(0, y), min(height, y+local_height)
    outside = np.ones(shape, bool)
    if left < right and top < bottom:
        outside[top:bottom, left:right] = False
    return outside


def _context(value, shape, local_shape, position, allowed, exterior_confirmed):
    if not isinstance(value, Mapping) or set(value) != CONTEXT_FIELDS:
        raise ValueError('each complete context requires exactly bits/censored/exterior/visible/background_bits')
    bits = _array(value['bits'], shape, np.uint64, 'source bits')
    censored, exterior, visible = (_array(value[k], shape, bool, k)
        for k in ('censored', 'exterior', 'visible'))
    background = _array(value['background_bits'], (*shape, 3), np.uint32, 'background bits')
    colors = np.ascontiguousarray(background).view(np.float32)
    if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 255)):
        raise ValueError('context background words must encode finite float32 values in [0,255]')
    outside = _outside(shape, local_shape, position)
    if (np.any(bits & np.uint64(((1 << 64)-1) ^ allowed))
            or np.any(censored & (bits == 0))
            or np.any((bits != 0) & (~visible | outside))
            or np.any(exterior & ((bits != 0) | censored | ~visible | ~outside))
            or (exterior.any() and not exterior_confirmed)):
        raise ValueError('invalid source-ID, visibility, censoring or certified-exterior context combination')
    state = np.full(shape, SIDE_STATES['missing'], np.uint8)
    state[~visible] = SIDE_STATES['occluded']
    state[(bits != 0) & ~censored] = SIDE_STATES['observed']
    state[censored] = SIDE_STATES['censored']
    state[exterior] = SIDE_STATES['exterior']
    return state


def _pair_reason(query, held):
    if query == 'occluded' or held == 'occluded':
        return 'both_occluded' if query == held else 'query_occluded' if query == 'occluded' else 'held_occluded'
    qavailable, havailable = query in ('observed', 'exterior'), held in ('observed', 'exterior')
    if qavailable and havailable:
        return 'candidate'
    if qavailable:
        return 'held_'+held
    if havailable:
        return 'query_'+query
    return 'both_'+query if query == held else 'query_'+query+'_held_'+held


def classify_supported_population(accepted_supported, query, held, *, case_id, output_index,
        drawing_id, held_source_id, source_ids, query_position, held_position, local_shape,
        clean, anchor, accepted_support_provenance, context_membership_confirmed,
        context_provenance, exterior_confirmed, exterior_provenance):
    """Classify one explicitly bound frame without reading source or target data.

    Context dictionaries summarize every visible exact-B same-art original, not
    a filtered subset. That completeness and source correspondence remain caller
    contracts. Both contexts may be None only for a disabled or zero-support frame.
    No clock, accepted-run version, exterior, noise, or reliability is inferred.
    """
    if (not isinstance(accepted_supported, np.ndarray) or accepted_supported.dtype != bool
            or accepted_supported.ndim != 2 or min(accepted_supported.shape) < 1):
        raise ValueError('explicit nonempty 2D accepted screen-support mask required')
    shape = accepted_supported.shape
    if any(type(value) is not bool for value in (clean, anchor, context_membership_confirmed, exterior_confirmed)):
        raise ValueError('explicit Python boolean clean/anchor/membership/exterior flags required')
    _text(case_id, 'case_id'); _text(drawing_id, 'drawing_id')
    _text(accepted_support_provenance, 'accepted support provenance')
    _text(context_provenance, 'complete same-art context provenance')
    if context_membership_confirmed is not True:
        raise ValueError('independently supplied complete context-membership declaration required')
    if exterior_confirmed:
        _text(exterior_provenance, 'independent exterior provenance')
    elif exterior_provenance is not None:
        raise ValueError('undeclared exterior must have no affirmative provenance')
    output_index = _integer(output_index, 'output_index', 0, (1 << 63)-1)
    held_source_id = _integer(held_source_id, 'held_source_id', 0, 63)
    try:
        source_ids = tuple(_integer(v, 'source_id', 0, 63) for v in source_ids)
    except TypeError as error:
        raise ValueError('complete ordered same-art source roster required') from error
    if (not source_ids or any(a >= b for a, b in zip(source_ids, source_ids[1:]))
            or held_source_id not in source_ids):
        raise ValueError('held ID must belong to the complete strictly ordered same-art source roster')
    query_position = _pair(query_position, 'query position', -(1 << 63), (1 << 63)-1)
    held_position = _pair(held_position, 'held position', -(1 << 63), (1 << 63)-1)
    local_shape = _pair(local_shape, 'local shape', 1, (1 << 63)-1)
    if local_shape[0]*local_shape[1] > (1 << 63)-1:
        raise ValueError('canonical flattened indices must fit int64')
    allowed = sum(1 << sid for sid in source_ids)
    supported_count = int(np.count_nonzero(accepted_supported))
    supplied = query is not None or held is not None
    if query is None or held is None:
        if supplied or (supported_count and not (clean or anchor)):
            raise ValueError('both complete contexts required for active supported grain')
        qstate = np.zeros(shape, np.uint8)
        hstate = np.zeros(shape, np.uint8)
    else:
        qstate = _context(query, shape, local_shape, query_position, allowed, exterior_confirmed)
        hstate = _context(held, shape, local_shape, held_position, allowed, exterior_confirmed)
    held_self_missing = np.zeros(shape, bool)
    if supplied and not (clean or anchor):
        held_self_missing = (held['visible'] & ~_outside(shape, local_shape, held_position)
            & ((held['bits'] & np.uint64(1 << held_source_id)) == 0))
        # Keep any censor evidence, but never promote an incomplete held side.
        hstate[held_self_missing & ~held['censored']] = SIDE_STATES['missing']
    reason = np.zeros(shape, np.uint8)
    if clean or anchor:
        name = 'disabled_clean_anchor' if clean and anchor else 'disabled_clean' if clean else 'disabled_anchor'
        reason[accepted_supported] = REASONS[name]
    elif supported_count:
        table = np.zeros((len(SIDE_STATES), len(SIDE_STATES)), np.uint8)
        for qname, qcode in SIDE_STATES.items():
            for hname, hcode in SIDE_STATES.items():
                if qname != 'not_evaluated' and hname != 'not_evaluated':
                    table[qcode, hcode] = REASONS[_pair_reason(qname, hname)]
        reason[accepted_supported] = table[qstate[accepted_supported], hstate[accepted_supported]]
    screen_index = np.flatnonzero(reason.ravel() == REASONS['candidate']).astype(np.int64)
    if len(screen_index):
        def selected(context, name):
            return context[name].reshape(-1)[screen_index]
        keys = np.column_stack((selected(query, 'bits'), selected(held, 'bits'),
            selected(query, 'exterior'), selected(held, 'exterior'))).astype(np.uint64)
        groups, group_id, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        group_id = group_id.astype(np.int64)
        members = np.argsort(group_id, kind='stable').astype(np.int64)
        pointers = np.concatenate((np.zeros(1, np.int64), np.cumsum(counts, dtype=np.int64)))
        qbackground = query['background_bits'].reshape(-1, 3)[screen_index]
        hbackground = held['background_bits'].reshape(-1, 3)[screen_index]
    else:
        groups = np.empty((0, 4), np.uint64)
        group_id = members = np.empty(0, np.int64)
        pointers = np.zeros(1, np.int64)
        qbackground = hbackground = np.empty((0, 3), np.uint32)
    arrays = dict(reason=reason, query_state=qstate, held_state=hstate, held_self_missing=held_self_missing,
        group_keys=groups, candidate_screen_index=screen_index, candidate_group_id=group_id,
        group_ptr=pointers, group_members=members,
        query_background_bits=qbackground, held_background_bits=hbackground)
    counts = dict(total_pixels=int(accepted_supported.size), accepted_supported=supported_count,
        candidate_occurrences=len(screen_index), groups=len(groups),
        held_self_missing_on_supported=int(np.count_nonzero(accepted_supported & held_self_missing)),
        reasons={name: int(np.count_nonzero(reason == code)) for name, code in REASONS.items()},
        query_states_on_supported={name: int(np.count_nonzero(accepted_supported & (qstate == code)))
            for name, code in SIDE_STATES.items()},
        held_states_on_supported={name: int(np.count_nonzero(accepted_supported & (hstate == code)))
            for name, code in SIDE_STATES.items()})
    contract = dict(case_id=case_id, output_index=output_index, drawing_id=drawing_id,
        held_source_id=held_source_id, source_ids=list(source_ids), query_position=list(query_position),
        held_position=list(held_position), local_shape=list(local_shape), screen_shape=list(shape),
        clean=clean, anchor=anchor, accepted_support_provenance=accepted_support_provenance,
        context_membership_confirmed=context_membership_confirmed, context_provenance=context_provenance,
        exterior_confirmed=exterior_confirmed, exterior_provenance=exterior_provenance,
        contexts_supplied=supplied)
    return dict(policy=dict(POLICY), contract=contract, counts=counts,
        arrays={name: _readonly(value) for name, value in arrays.items()})
