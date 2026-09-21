"""Fresh current-V26 supported-context collection, without error or target RGB."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from cadence.clean_opaque_components import _array_sha
from cadence.inverse_drawing import CompositeObservation
from probes.accepted_context_stream import _plain
from probes.collect_supported_context_population import (
    DEFAULT_ROWS, _context, _load_source, _query_factory, _source_factory,
    classify_frame, collect_sources, contexts, known_only)
from probes.audit_v15_scenes import geometry
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json
from probes.supported_context_population import REASONS, SIDE_STATES
from probes.supported_context_v26_inputs import POLICY
from probes.v15_scene_pipeline import observation_hash


STATUS = 'complete_source_only_v26_supported_population'
TOTALS = ('total_pixels', 'accepted_supported', 'candidate_occurrences',
    'both_exterior_candidates', 'non_both_exterior_candidates')
MASK_FIELDS = {'output_index', 'path', 'sha256', 'array', 'expected_support_sha256',
    'source_id', 'drawing_id', 'query_translation'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _snapshot(value):
    return json.loads(json.dumps(_plain(value), allow_nan=False))


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _inputs(spec, source_item):
    masks = spec['masks']
    _require(len(masks) == 121 and type(spec['clean_confirmed']) is bool,
        'all121 current V26 masks and explicit clean declaration required')
    result = {source_item['path']: source_item['sha256'],
        source_item['arrays_path']: source_item['arrays_sha256']}
    for index, item in enumerate(masks):
        _require(set(item) == MASK_FIELDS and type(item['output_index']) is int
            and item['output_index'] == index and item['array'] == 'known'
            and type(item['source_id']) is int and item['source_id'] == index*24//60
            and item['drawing_id'] == spec['source_roster'][str(item['source_id'])]
            and isinstance(item['query_translation'], list) and len(item['query_translation']) == 2
            and all(type(value) is int for value in item['query_translation'])
            and _digest(item['expected_support_sha256']),
            'ordered current-support hash, source, artwork and integer query metadata required')
        result = merge_bindings(result, {item['path']: item['sha256']})
    _require(all(type(path) is str and str(Path(path).resolve()) == path and _digest(digest)
        for path, digest in result.items()), 'absolute source/current-mask paths and SHA256 required')
    return result


def _verify_report(report, spec, source_item, directory):
    _require(report['status'] == STATUS and report['key'] == spec['key'] and report['policy'] == POLICY
        and report['source_context'] == source_item and report['input_bindings'] == _inputs(spec, source_item)
        and len(report['frames']) == 121
        and [f['output_index'] for f in report['frames']] == list(range(121)),
        'complete current-V26 all121-frame source-only report required')
    verify_files({source_item['arrays_path']: source_item['arrays_sha256']})
    with np.load(source_item['arrays_path'], allow_pickle=False) as archive:
        positions, identities = archive['translations'], archive['drawing_ids']
    _require(positions.dtype == np.int64 and positions.shape == (49, 2)
        and identities.shape == (49,) and identities.tolist() == [spec['source_roster'][str(i)] for i in range(49)],
        'complete original geometry and artwork rows required')
    matrices = np.repeat(np.eye(3)[None], 49, axis=0)
    matrices[:, :2, 2] = positions
    outputs, totals = {}, Counter()
    for index, frame in enumerate(report['frames']):
        contract, counts, mask = frame['contract'], frame['counts'], spec['masks'][index]
        sid = index*24//60
        expected_sid, expected_art, expected_position = geometry(index, matrices, identities.tolist())
        expected_path = str((directory/f'{index:05d}.npz').resolve())
        _require(contract['case_id'] == spec['key'] and contract['output_index'] == index
            and contract['held_source_id'] == sid and contract['drawing_id'] == mask['drawing_id']
            and contract['query_position'] == mask['query_translation']
            and sid == expected_sid and mask['drawing_id'] == expected_art
            and mask['query_translation'] == list(map(int, contexts.integer_position(expected_position)))
            and contract['held_position'] == positions[sid].tolist()
            and contract['source_ids'] == [i for i in range(49)
                if spec['source_roster'][str(i)] == mask['drawing_id']]
            and contract['local_shape'] == spec['local_shape'] and contract['screen_shape'] == spec['screen_shape']
            and contract['clean'] is spec['clean_confirmed'] and contract['anchor'] is (index % 5 == 0)
            and contract['accepted_support_provenance'] == mask['path']+'#known@'+mask['sha256']
            and contract['context_provenance'] == source_item['path']+'@'+source_item['sha256']
            and contract['context_membership_confirmed'] is True
            and contract['exterior_confirmed'] is spec['outside_known'][mask['drawing_id']]
            and contract['exterior_provenance'] == (spec['outside_provenance']
                if spec['outside_known'][mask['drawing_id']] else None)
            and frame['supported_sha256'] == mask['expected_support_sha256']
            and frame['held_original_fingerprint'] == spec['source_hashes'][str(sid)]
            and frame['arrays_path'] == expected_path,
            'frame current support, source geometry, provenance or artifact association differs')
        _require(set(counts['reasons']) == set(REASONS)
            and counts['total_pixels'] == int(np.prod(spec['screen_shape']))
            and sum(counts['reasons'].values()) == counts['total_pixels']
            and counts['accepted_supported'] == counts['total_pixels']-counts['reasons']['unsupported']
            and counts['candidate_occurrences'] == counts['reasons']['candidate']
            and counts['candidate_occurrences'] == counts['both_exterior_candidates']+counts['non_both_exterior_candidates']
            and not ((spec['clean_confirmed'] or index % 5 == 0) and counts['candidate_occurrences']),
            'complete supported reason population or disabled-frame accounting differs')
        for name in ('query_states_on_supported', 'held_states_on_supported'):
            _require(set(counts[name]) == set(SIDE_STATES)
                and sum(counts[name].values()) == counts['accepted_supported'],
                'full accepted-supported side-state accounting differs')
        outputs[expected_path] = frame['arrays_sha256']
        totals.update({name: counts[name] for name in TOTALS})
    _require(outputs == report['output_bindings'] and dict(totals) == report['counts']
        and report['logical_array_bytes'] == sum(f['logical_array_bytes'] for f in report['frames']),
        'complete current-V26 output registry or aggregate population differs')
    verify_files(merge_bindings(report['input_bindings'], outputs))
    return outputs


def collect_case(spec, source_item, directory, *, rows=DEFAULT_ROWS, source_factory=None,
                 query_factory=None, mask_reader=None):
    """Fresh contexts from original sources; only current V26 known is decoded.

    The outer runner owns accepted receipt authentication and the all12 source
    freeze. This case owns its immutable metadata, all121 input-mask hashes,
    fresh held/query membership and final input/output file checks.
    """
    original_spec, original_source = spec, source_item
    spec, source_item, policy = _snapshot(spec), _snapshot(source_item), _snapshot(POLICY)
    _require(type(rows) is int and 1 <= rows <= 256 and policy['accepted_revision'] == 'V26',
        'bounded row strips and an explicit current V26 policy required')
    inputs = _inputs(spec, source_item)
    verify_files(inputs)
    records, positions, identities = _load_source(source_item, spec)
    shape, local_shape = tuple(spec['screen_shape']), tuple(spec['local_shape'])
    matrices = np.repeat(np.eye(3)[None], 49, axis=0)
    matrices[:, :2, 2] = positions
    geometry_rows = []
    for index, item in enumerate(spec['masks']):
        sid, art, position = geometry(index, matrices, identities.tolist())
        position = contexts.integer_position(position)
        _require(sid == item['source_id'] and art == item['drawing_id']
            and list(map(int, position)) == item['query_translation'],
            'current V26 frame source/artwork/query geometry differs from original translations')
        geometry_rows.append((sid, art, position))
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    facade = provider = held = None
    previous = None
    frames, outputs = [], {}
    mask_reader = mask_reader or known_only
    for index, item in enumerate(spec['masks']):
        verify_files({item['path']: item['sha256']})
        support = mask_reader(item['path'], shape)
        _require(isinstance(support, np.ndarray) and support.dtype == bool and support.shape == shape
            and _array_sha(support) == item['expected_support_sha256'],
            'decoded known differs from CURRENT V26 support_sha256')
        sid, art, position = geometry_rows[index]
        clean, anchor = spec['clean_confirmed'], index % 5 == 0
        query = held_context = None
        if not (clean or anchor) and support.any():
            if provider is None:
                provider = (query_factory or _query_factory)(spec)
                facade = (source_factory or _source_factory)(spec)
            if sid != previous:
                held = facade.source_observation(sid)
                if not isinstance(held, CompositeObservation):
                    held = CompositeObservation(**vars(held))
                _require(observation_hash(held) == spec['source_hashes'][str(sid)]
                    and held.source_id == sid and held.time == sid/24 and held.drawing_id == art
                    and not held.known_opaque.any() and not held.known_transparent.any()
                    and np.array_equal(contexts.source_position(held.local_to_screen), positions[sid]),
                    'bound held original changed during fresh V26 context collection')
                previous = sid
            held_context = _context(records[art], held.background, positions[sid], held.unoccluded,
                local_shape, spec['outside_known'][art])
            absent_self = (held_context['visible'] & contexts.canvas(positions[sid], local_shape, shape)
                & ((held_context['bits'] & (np.uint64(1) << np.uint64(sid))) == 0))
            _require(not absent_self.any(), 'complete original context lacks held-self membership')
            query = _context(records[art], provider.background(index), position, provider.visibility,
                local_shape, spec['outside_known'][art])
        contract = dict(case_id=spec['key'], output_index=index, drawing_id=art,
            held_source_id=int(sid), source_ids=tuple(r[0] for r in records[art]),
            query_position=tuple(map(int, position)), held_position=tuple(map(int, positions[sid])),
            local_shape=local_shape, clean=clean, anchor=anchor,
            accepted_support_provenance=item['path']+'#known@'+item['sha256'],
            context_membership_confirmed=True, context_provenance=source_item['path']+'@'+source_item['sha256'],
            exterior_confirmed=spec['outside_known'][art],
            exterior_provenance=spec['outside_provenance'] if spec['outside_known'][art] else None)
        classified = classify_frame(support, query, held_context, rows=rows, **contract)
        path = directory/f'{index:05d}.npz'
        arrays = classified['arrays']
        entry = contexts.save_arrays(path, **arrays)
        outputs[str(path)] = entry['sha256']
        frames.append(dict(output_index=index, contract=_snapshot(classified['contract']),
            counts=classified['counts'], supported_sha256=_array_sha(support),
            held_original_fingerprint=spec['source_hashes'][str(sid)],
            array_hashes={name: _array_sha(value) for name, value in arrays.items()},
            arrays_path=str(path), arrays_sha256=entry['sha256'],
            logical_array_bytes=sum(value.nbytes for value in arrays.values())))
    _require(_snapshot(original_spec) == spec and _snapshot(original_source) == source_item
        and _snapshot(POLICY) == policy, 'case metadata, source registry or V26 policy changed during collection')
    report = dict(status=STATUS, key=spec['key'], policy=policy, source_context=source_item,
        input_bindings=inputs, frames=frames, output_bindings=outputs,
        logical_array_bytes=sum(f['logical_array_bytes'] for f in frames),
        counts={name: sum(f['counts'][name] for f in frames) for name in TOTALS})
    _verify_report(report, spec, source_item, directory)
    path = directory/'report.json'
    atomic_json(path, report, exclusive=True)
    return dict(key=spec['key'], path=str(path), sha256=sha(path), output_bindings=outputs, counts=report['counts'])


def verify_case_outputs(item, spec, source_item):
    """Verify exact case/frame association and final input/output file closure."""
    spec, source_item = _snapshot(spec), _snapshot(source_item)
    path = Path(item['path']).resolve()
    verify_files({str(path): item['sha256']})
    report = read(path)
    outputs = _verify_report(report, spec, source_item, path.parent)
    _require(item['key'] == spec['key'] and item['counts'] == report['counts']
        and item['output_bindings'] == outputs, 'returned current V26 case receipt differs from disk')
    return merge_bindings(report['input_bindings'], outputs, {str(path): item['sha256']})
