"""Independent structural recount of one fresh current-V26 census frame.

Only fresh census arrays and source-geometry rows are decoded. Native current
containers are hashed, never opened as NPZs. Original color-context completeness
is inherited from the bound census, not re-extracted here. This reader establishes
population/geometry consistency, not noise scores, reliability or admission.
"""
import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np

from cadence.clean_opaque_components import _array_sha
from probes.accepted_context_stream import _plain
from probes.audit_v15_scenes import geometry
from probes.regression_profile_stage import read
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.supported_context_population import REASONS, SIDE_STATES
from probes.supported_context_v26_case import MASK_FIELDS


BASE_FIELDS = {'reason', 'packed_states', 'group_keys', 'group_counts'}
CONTEXT_FIELDS = {'query_bits', 'held_bits', 'query_background_bits',
                  'held_background_bits', 'packed_context_flags'}
SOURCE_FIELDS = {'translations', 'drawing_ids', 'known_bits'} | {
    art+'_'+name for art in ('a', 'b')
    for name in ('source_ids', 'background_bits', 'visible', 'censored')}
GROUP_DTYPE = np.dtype([(name, np.uint64) for name in ('query', 'held', 'query_exterior', 'held_exterior')])
NEW_PRODUCERS = {'probes/supported_context_v26_frames.py',
                 'eval/test_supported_context_v26_frames.py'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(_plain(value), allow_nan=False, sort_keys=True, separators=(',', ':'))


def _immutable(value):
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    if isinstance(value, Mapping):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_immutable(item) for item in value)
    return value


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _shape(value):
    _require(isinstance(value, list) and len(value) == 2
        and all(type(v) is int and v > 0 for v in value)
        and value[0]*value[1] <= 4_194_304, 'bounded exact screen and local dimensions required')
    return tuple(value)


def _array(value, dtype, shape, name):
    _require(isinstance(value, np.ndarray) and value.dtype == dtype and value.shape == shape,
        'exact census array dtype/shape required: '+name)


def _source_geometry(spec, item):
    report = read(item['path'])
    ids = {str(i) for i in range(49)}
    _require(item['key'] == report['key'] == spec['key']
        and report['status'] == 'complete_original_contexts_before_queries'
        and report['source_hashes'] == spec['source_hashes']
        and report['source_roster'] == spec['source_roster']
        and set(spec['source_hashes']) == set(spec['source_roster']) == ids
        and all(_digest(value) for value in spec['source_hashes'].values())
        and set(spec['source_roster'].values()) == {'a', 'b'}
        and report['query_access'] is False and type(report['source_passes']) is int
        and report['source_passes'] == 3
        and report['context_archive'] == dict(path='source-contexts.npz', sha256=item['arrays_sha256'])
        and Path(item['arrays_path']) == Path(item['path']).parent/'source-contexts.npz'
        and set(report['array_hashes']) == SOURCE_FIELDS,
        'complete fresh source receipt and original roster required')
    selected = ('translations', 'drawing_ids', 'a_source_ids', 'b_source_ids')
    with np.load(item['arrays_path'], allow_pickle=False) as archive:
        _require(set(archive.files) == SOURCE_FIELDS and len(archive.files) == len(SOURCE_FIELDS),
            'exact fresh source archive field roster required')
        arrays = {name: archive[name] for name in selected}
    _require(all(_array_sha(value) == report['array_hashes'][name] for name, value in arrays.items()),
        'fresh source geometry array fingerprint differs')
    positions, identities = arrays['translations'], arrays['drawing_ids']
    _array(positions, np.int64, (49, 2), 'source translations')
    _array(identities, np.dtype('<U1'), (49,), 'source artwork')
    _require(identities.tolist() == [spec['source_roster'][str(i)] for i in range(49)]
        and all(int(float(value)) == int(value) for value in positions.ravel()),
        'source artwork or exactly represented integer geometry differs')
    for art in ('a', 'b'):
        expected = [i for i in range(49) if spec['source_roster'][str(i)] == art]
        _array(arrays[art+'_source_ids'], np.int64, (len(expected),), 'same-art source IDs')
        _require(arrays[art+'_source_ids'].tolist() == expected,
            'ordered absolute same-art source IDs differ')
    return positions, identities


def _inside_strip(shape, local_shape, position, top, bottom):
    # Clip with Python integers before making array comparisons, avoiding int64
    # wraparound for a fully off-screen translated canvas.
    x, y = position
    left, right = max(0, x), min(shape[1], x+local_shape[1])
    upper, lower = max(top, y), min(bottom, y+local_shape[0])
    result = np.zeros((bottom-top, shape[1]), bool)
    if left < right and upper < lower:
        result[upper-top:lower-top, left:right] = True
    return result


def _state(bits, flags, offset, inside, allowed, exterior_confirmed):
    censored = ((flags >> offset) & 1).astype(bool)
    exterior = ((flags >> (offset+1)) & 1).astype(bool)
    visible = ((flags >> (offset+2)) & 1).astype(bool)
    _require(not np.any(bits & np.uint64(((1 << 64)-1) ^ allowed))
        and not np.any(censored & (bits == 0))
        and not np.any((bits != 0) & (~visible | ~inside))
        and not np.any(exterior & ((bits != 0) | censored | ~visible | inside))
        and (exterior_confirmed or not exterior.any()),
        'invalid same-art bits, visibility, censorship or exterior flags')
    state = np.full(bits.shape, SIDE_STATES['missing'], np.uint8)
    state[~visible] = SIDE_STATES['occluded']
    state[(bits != 0) & ~censored] = SIDE_STATES['observed']
    state[censored] = SIDE_STATES['censored']
    state[exterior] = SIDE_STATES['exterior']
    return state, exterior, visible, censored


def _reason_table():
    # Explicit pairs keep this recount independent of the producer's reason
    # selection function, including its precedence for either occluded side.
    table = np.zeros((6, 6), np.uint8)
    table[1, 1:] = REASONS['query_occluded']
    table[1:, 1] = REASONS['held_occluded']
    table[1, 1] = REASONS['both_occluded']
    table[2, 2] = REASONS['both_missing']
    table[2, 3] = REASONS['query_missing_held_censored']
    table[3, 2] = REASONS['query_censored_held_missing']
    table[3, 3] = REASONS['both_censored']
    for available in (4, 5):
        table[available, 2] = REASONS['held_missing']
        table[available, 3] = REASONS['held_censored']
        table[2, available] = REASONS['query_missing']
        table[3, available] = REASONS['query_censored']
        table[available, 4:6] = REASONS['candidate']
    return table


def load_frame_groups(frame, spec, source_item, *, rows=128):
    """Recount one completed frame; return detached immutable groups and metadata.

    The caller authenticates the completed suite/case receipt which supplied
    ``frame``. Every referenced frame/source/current-container file is rehashed
    before and after this read. Only four source geometry arrays are decoded;
    every fresh frame array is decoded and checked. Row strips bound temporary
    candidate-key reconstruction; neither original context extraction nor native
    mask/error/RGB decoding takes place here.
    """
    originals = (frame, spec, source_item)
    tokens = tuple(_json(value) for value in originals)
    frame, spec, source_item = (json.loads(value) for value in tokens)
    _require(type(rows) is int and 1 <= rows <= 256, 'row-strip height must be in [1,256]')
    shape, local_shape = _shape(spec['screen_shape']), _shape(spec['local_shape'])
    index = frame['output_index']
    _require(type(index) is int and 0 <= index <= 120 and len(spec['masks']) == 121
        and type(spec['clean_confirmed']) is bool and set(spec['outside_known']) == {'a', 'b'}
        and all(type(value) is bool for value in spec['outside_known'].values()),
        'complete V26 clock and explicit clean/exterior contract required')
    mask = spec['masks'][index]
    _require(set(mask) == MASK_FIELDS and type(mask['output_index']) is int
        and mask['output_index'] == index and type(mask['source_id']) is int
        and mask['source_id'] == index*24//60 and mask['array'] == 'known'
        and _digest(mask['expected_support_sha256']), 'current V26 support mask association differs')
    paths = [(frame['arrays_path'], frame['arrays_sha256']),
        (source_item['path'], source_item['sha256']),
        (source_item['arrays_path'], source_item['arrays_sha256']), (mask['path'], mask['sha256'])]
    _require(all(type(path) is str and str(Path(path).resolve()) == path and _digest(value)
        for path, value in paths), 'absolute bound file paths and SHA256 values required')
    bindings = merge_bindings(*({path: value} for path, value in paths))
    verify_files(bindings)
    positions, identities = _source_geometry(spec, source_item)
    matrices = np.repeat(np.eye(3)[None], 49, axis=0)
    matrices[:, :2, 2] = positions
    sid, art, query_position = geometry(index, matrices, identities.tolist())
    expected = dict(case_id=spec['key'], output_index=index, drawing_id=art, held_source_id=sid,
        source_ids=[i for i in range(49) if spec['source_roster'][str(i)] == art],
        query_position=list(map(int, query_position)), held_position=positions[sid].tolist(),
        local_shape=list(local_shape), screen_shape=list(shape), clean=spec['clean_confirmed'],
        anchor=index % 5 == 0, accepted_support_provenance=mask['path']+'#known@'+mask['sha256'],
        context_membership_confirmed=True, context_provenance=source_item['path']+'@'+source_item['sha256'],
        exterior_confirmed=spec['outside_known'][art], exterior_provenance=(spec['outside_provenance']
            if spec['outside_known'][art] else None))
    _require(_json(frame['contract']) == _json(expected)
        and mask['source_id'] == sid and mask['drawing_id'] == art
        and _json(mask['query_translation']) == _json(expected['query_position'])
        and frame['supported_sha256'] == mask['expected_support_sha256']
        and frame['held_original_fingerprint'] == spec['source_hashes'][str(sid)]
        and Path(frame['arrays_path']).name == f'{index:05d}.npz',
        'frame source, artwork, geometry or current-support provenance differs')
    with np.load(frame['arrays_path'], allow_pickle=False) as archive:
        fields = set(archive.files)
        _require(len(archive.files) == len(fields) and fields in (BASE_FIELDS, BASE_FIELDS | CONTEXT_FIELDS),
            'exact active or disabled census array fields required')
        arrays = {name: archive[name] for name in archive.files}
    _require({name: _array_sha(value) for name, value in arrays.items()} == frame['array_hashes']
        and type(frame['logical_array_bytes']) is int
        and frame['logical_array_bytes'] == sum(value.nbytes for value in arrays.values()),
        'every census array hash and logical byte count must agree')
    reason, packed, keys, counts = (arrays[name] for name in ('reason', 'packed_states', 'group_keys', 'group_counts'))
    _array(reason, np.uint8, shape, 'reason')
    _array(packed, np.uint8, shape, 'packed_states')
    _require(keys.dtype == np.uint64 and keys.ndim == 2 and keys.shape[1] == 4
        and len(keys) <= shape[0]*shape[1], 'bounded uint64 four-word group keys required')
    _array(counts, np.int64, (len(keys),), 'group_counts')
    _require(np.all(counts > 0) and np.all(counts <= shape[0]*shape[1])
        and np.all(reason < len(REASONS)) and not np.any(packed & np.uint8(128)),
        'positive bounded group masses and valid reason/state words required')
    if len(keys) > 1:
        equal, increasing = np.ones(len(keys)-1, bool), np.zeros(len(keys)-1, bool)
        for column in range(4):
            increasing |= equal & (keys[:-1, column] < keys[1:, column])
            equal &= keys[:-1, column] == keys[1:, column]
        _require(increasing.all(), 'group keys must be strictly lexicographic without duplicates')
    supported = reason != REASONS['unsupported']
    supported_count = int(np.count_nonzero(supported))
    _require(_array_sha(supported) == mask['expected_support_sha256'],
        'reconstructed population differs from current V26 support mask')
    active = not (expected['clean'] or expected['anchor']) and supported_count != 0
    _require(fields == (BASE_FIELDS | CONTEXT_FIELDS if active else BASE_FIELDS),
        'active/disabled population requires its exact census field set')
    if active:
        for label in ('query', 'held'):
            _array(arrays[label+'_bits'], np.uint64, shape, label+'_bits')
            _array(arrays[label+'_background_bits'], np.uint32, (*shape, 3), label+'_background_bits')
        _array(arrays['packed_context_flags'], np.uint8, shape, 'packed_context_flags')
    else:
        _require(not len(keys), 'disabled or unsupported population cannot contain candidate groups')

    reasons = np.zeros(len(REASONS), np.int64)
    qcounts, hcounts = np.zeros(6, np.int64), np.zeros(6, np.int64)
    recounted = np.zeros(len(keys), np.int64)
    key_rows = np.ascontiguousarray(keys).view(GROUP_DTYPE).reshape(-1)
    allowed = sum(1 << source for source in expected['source_ids'])
    self_missing_count = 0
    table = _reason_table()
    for top in range(0, shape[0], rows):
        bottom = min(top+rows, shape[0])
        accepted = supported[top:bottom]
        local_reason = reason[top:bottom]
        if active:
            flags = arrays['packed_context_flags'][top:bottom]
            _require(not np.any(flags & np.uint8(192)), 'unused packed context flag bits must be zero')
            states, exterior = [], []
            for offset, label in ((0, 'query'), (3, 'held')):
                background = arrays[label+'_background_bits'][top:bottom].view(np.float32)
                _require(np.isfinite(background).all() and np.all((background >= 0) & (background <= 255)),
                    'context background words must encode finite float32 colors in [0,255]')
                inside = _inside_strip(shape, local_shape, expected[label+'_position'], top, bottom)
                state, outside, visible, censored = _state(arrays[label+'_bits'][top:bottom],
                    flags, offset, inside, allowed, expected['exterior_confirmed'])
                if label == 'held':
                    missing = visible & inside & ((arrays['held_bits'][top:bottom] & np.uint64(1 << sid)) == 0)
                    # A completed fresh V26 collector forbids a missing held
                    # self member, even when that pixel is not supported.
                    _require(not missing.any(), 'completed V26 frame lacks held-self source membership')
                    state[missing & ~censored] = SIDE_STATES['missing']
                states.append(state); exterior.append(outside)
            query, held = states
            expected_reason = np.where(accepted, table[query, held], REASONS['unsupported']).astype(np.uint8)
            expected_packed = query | (held << 3)
            candidate = expected_reason == REASONS['candidate']
            if candidate.any():
                selected = np.column_stack((arrays['query_bits'][top:bottom][candidate],
                    arrays['held_bits'][top:bottom][candidate], exterior[0][candidate], exterior[1][candidate])).astype(np.uint64)
                ids = np.searchsorted(key_rows, np.ascontiguousarray(selected).view(GROUP_DTYPE).reshape(-1))
                _require(np.all(ids < len(keys)), 'candidate group absent from exact recorded population')
                _require(np.array_equal(keys[ids], selected), 'candidate group key differs from source memberships')
                np.add.at(recounted, ids, 1)
        else:
            query = held = np.zeros(accepted.shape, np.uint8)
            disabled = ('disabled_clean_anchor' if expected['clean'] and expected['anchor']
                else 'disabled_clean' if expected['clean'] else 'disabled_anchor')
            expected_reason = np.where(accepted, REASONS[disabled], REASONS['unsupported']).astype(np.uint8)
            expected_packed = query
        _require(np.array_equal(local_reason, expected_reason)
            and np.array_equal(packed[top:bottom], expected_packed),
            'recorded reason or packed side states differ from complete context recount')
        reasons += np.bincount(local_reason.ravel(), minlength=len(REASONS))
        qcounts += np.bincount(query[accepted], minlength=6)
        hcounts += np.bincount(held[accepted], minlength=6)
    _require(np.array_equal(recounted, counts), 'recorded group multiplicities differ from full screen population')
    both = (keys[:, 2] == 1) & (keys[:, 3] == 1)
    candidate_count = int(reasons[REASONS['candidate']])
    actual_counts = dict(total_pixels=shape[0]*shape[1], accepted_supported=supported_count,
        candidate_occurrences=candidate_count, groups=len(keys),
        held_self_missing_on_supported=self_missing_count,
        both_exterior_candidates=int(recounted[both].sum()),
        non_both_exterior_candidates=candidate_count-int(recounted[both].sum()),
        reasons={name: int(reasons[code]) for name, code in REASONS.items()},
        query_states_on_supported={name: int(qcounts[code]) for name, code in SIDE_STATES.items()},
        held_states_on_supported={name: int(hcounts[code]) for name, code in SIDE_STATES.items()})
    _require(_json(frame['counts']) == _json(actual_counts), 'recorded frame population counts differ from independent recount')
    result = dict(group_keys=_immutable(keys), group_counts=_immutable(counts),
        contract=_immutable(frame['contract']), counts=_immutable(actual_counts),
        input_bindings=_immutable(bindings), supported_sha256=mask['expected_support_sha256'],
        native_arrays_decoded=False, original_context_memberships_reextracted=False)
    verify_files(bindings)
    _require(tuple(_json(value) for value in originals) == tokens, 'caller frame/source metadata changed during recount')
    return result
