"""Collect exact original-null requests from complete frozen case recipes.

The outer workflow authenticates the all12 recipe root before calling this
geometry-only leaf. No original RGB, residual, score or admission policy is
accepted here. Every expanded group remains accounted for, including groups
with cancelled stencils or without certified anchors.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from cadence.clean_opaque_components import _array_sha
from probes import freeze_supported_mean_case as recipe
from probes.chunked_context_scoring import NAMES, _prepare
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json


NEW_PRODUCERS = set(recipe.NEW_PRODUCERS) | {
    'probes/supported_mean_null_union.py', 'eval/test_supported_mean_null_union.py',
}
POLICY = dict(schema='supported_mean_null_union_v1', source_frames=49,
    output_frames=121, all12_recipe_authentication_owned_by_outer=True,
    group_population_reduced=False, original_or_residual_access=False,
    threshold_selected=False, native_render_performed=False,
    representation='one uint64 source-membership word per screen coordinate',
    materialization_hashes='complete group arrays, search records and identities')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _fields(item):
    return {item['path']: item['sha256'], item['arrays_path']: item['arrays_sha256']}


def materialization_sha(records):
    """Hash every expanded field, retaining group order and empty arrays.

    Later scoring can rematerialize the bounded chunk and compare this digest
    before reading its frozen original samples. This is not a sample-value hash.
    """
    digest = hashlib.sha256(b'supported-mean-materialization-v1\0')

    def add(value):
        digest.update(len(value).to_bytes(8, 'little'))
        digest.update(value)

    for group, search, identity in records:
        add(_json(dict(group_id=group.group_id, occurrences=group.occurrences,
            training=group.training, axis=group.axis, bands=group.bands,
            search=search, identity=identity)).encode('ascii'))
        arrays = [group.anchors, group.available]
        for stencil in group.stencils:
            arrays.extend((stencil.source_ids, stencil.offsets, stencil.weights))
        for array in arrays:
            add(_array_sha(array).encode('ascii'))
    return digest.hexdigest()


def accumulate_null_bits(needed_bits, groups, geometry):
    """Union all certified mode footprints without scanning49 full screens.

    Uses the existing scorer's complete geometry validation. Repeated screen
    coordinates from different original times require bitwise_or.at; ordinary
    indexed assignment would discard some source bits at those collisions.
    Memory is bounded by one group/mode footprint plus the case bitset.
    """
    _require(isinstance(needed_bits, np.ndarray) and needed_bits.dtype == np.uint64
        and needed_bits.shape == geometry.known_bits.shape and needed_bits.flags.writeable
        and not np.shares_memory(needed_bits, geometry.known_bits)
        and not np.any(needed_bits & ~geometry.known_bits),
        'private writable request bitset must contain only certified source bits')
    groups, _, _ = _prepare(groups, geometry.known_bits, tuple(range(49)),
                            geometry.known_bits.shape)
    for group in groups:
        for mode, stencil in enumerate(group.stencils):
            anchors = group.anchors[group.available[:, mode]]
            if not len(anchors) or not len(stencil.weights):
                continue
            xy = anchors[:, None] + stencil.offsets[None]
            flags = np.left_shift(np.uint64(1), stencil.source_ids.astype(np.uint64))
            np.bitwise_or.at(needed_bits, (xy[..., 1], xy[..., 0]), flags[None])


def _statistics(records):
    counts = Counter(groups=0, candidate_occurrences=0,
        cancelled_primary_groups=0, cancelled_primary_occurrences=0,
        no_primary_anchor_groups=0, no_primary_anchor_occurrences=0,
        primary_training_anchors=0, primary_validation_anchors=0)
    for name in NAMES:
        counts[name+'_available_anchors'] = 0
    for group, _, _ in records:
        counts['groups'] += 1
        counts['candidate_occurrences'] += group.occurrences
        if not len(group.stencils[0].weights):
            counts['cancelled_primary_groups'] += 1
            counts['cancelled_primary_occurrences'] += group.occurrences
        elif not len(group.anchors):
            counts['no_primary_anchor_groups'] += 1
            counts['no_primary_anchor_occurrences'] += group.occurrences
        counts['primary_training_anchors'] += group.training
        counts['primary_validation_anchors'] += len(group.anchors)-group.training
        for mode, name in enumerate(NAMES):
            counts[name+'_available_anchors'] += int(group.available[:, mode].sum())
    return dict(counts)


def collect_case_union(case_item, output):
    """Expand every recipe and publish the exact sparse sample-request union.

    This leaf checks the pinned case/geometry/chunk associations and group mass.
    Complete census and all12 recipe graph authentication belong to the outer
    loader. Fresh output only; interruption leaves no completion report.
    """
    token, policy_token = _json(case_item), _json(POLICY)
    item, policy = json.loads(token), json.loads(policy_token)
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh null-union output directory required')
    case_binding = {item['path']: item['sha256']}
    verify_files(case_binding)
    case = read(item['path'])
    _require(case['status'] == recipe.STATUS and case['key'] == item['key']
        and case['counts'] == item['counts'] and len(case['frames']) == 121
        and case['anchors_materialized'] is False,
        'complete bound case recipes required before sample union')
    source = recipe.load_source_geometry(case['source_geometry'])
    _require(source.case_id == item['key'], 'case/source geometry identity differs')
    inputs = merge_bindings(case_binding, _fields(case['source_geometry']),
        recipe._selector_files(case['selector_binding']))
    needed = np.zeros(source.known_bits.shape, np.uint64)
    output.mkdir(parents=True, exist_ok=False)
    rows, counts, next_id, chunks = [], Counter(_statistics(())), 0, 0
    for index, frame in enumerate(case['frames']):
        _require(frame['output_index'] == index
            and frame['contract']['output_index'] == index,
            'complete original frame order required')
        frame_groups = frame_mass = 0
        summaries = []
        for chunk in frame['chunks']:
            _require(chunk['first_group_id'] == next_id and chunk['output_index'] == index,
                'complete increasing original group order required')
            metadata = recipe.load_chunk(chunk)
            _require(metadata['contract'] == frame['contract']
                and metadata['source_geometry'] == case['source_geometry']
                and metadata['selector_binding'] == case['selector_binding'],
                'chunk frame/source/selector association differs')
            records = recipe.materialize_chunk(chunk, source)
            groups = tuple(record[0] for record in records)
            _require(len(groups) == chunk['group_count']
                and [group.group_id for group in groups] == list(range(next_id, next_id+len(groups)))
                and [group.occurrences for group in groups] == metadata['group_counts'].tolist(),
                'expanded groups lost original identity or occurrence mass')
            accumulate_null_bits(needed, groups, source)
            statistics = _statistics(records)
            summaries.append(dict(recipe=chunk, materialization_sha256=materialization_sha(records),
                counts=statistics))
            counts.update(statistics)
            frame_groups += len(groups)
            frame_mass += statistics['candidate_occurrences']
            next_id += len(groups)
            chunks += 1
            inputs = merge_bindings(inputs, _fields(chunk))
        _require(frame_groups == frame['counts']['groups']
            and frame_mass == frame['counts']['candidate_occurrences'],
            'null union omitted frame groups or candidate occurrences')
        rows.append(dict(output_index=index, counts=frame['counts'], chunks=summaries))
        print(item['key'], 'null geometry frame', index, 'groups', frame_groups, flush=True)
    _require(counts['groups'] == case['counts']['groups']
        and counts['candidate_occurrences'] == case['counts']['candidate_occurrences']
        and chunks == case['counts']['chunks'] and not np.any(needed & ~source.known_bits),
        'null union differs from the complete certified case population')
    archive = output/'needed.npz'
    with archive.open('xb') as stream:
        np.savez_compressed(stream, needed_bits=needed)
    samples = {str(sid): int(np.count_nonzero(needed & np.uint64(1 << sid))) for sid in range(49)}
    outputs = {str(archive): sha(archive)}
    verify_files(inputs)
    verify_files(outputs)
    _require(_json(case_item) == token and _json(POLICY) == policy_token,
        'caller recipe receipt or union policy changed')
    report = dict(status='complete_supported_mean_null_union', policy=policy, key=item['key'],
        case_recipe=item, source_geometry=case['source_geometry'],
        screen_shape=list(needed.shape), needed_bits_sha256=_array_sha(needed),
        arrays_path=str(archive), arrays_sha256=outputs[str(archive)],
        counts=dict(counts, frames=121, chunks=chunks, null_samples=sum(samples.values())),
        source_samples=samples, frames=rows, input_bindings=inputs, output_bindings=outputs,
        geometry_only=True, original_replay_performed=False, scoring_performed=False,
        artifact_free_claim=False)
    path = output/'report.json'
    atomic_json(path, report, exclusive=True)
    return dict(key=item['key'], path=str(path), sha256=sha(path), arrays_path=str(archive),
        arrays_sha256=outputs[str(archive)], counts=report['counts'])


def iter_coordinates(item):
    """Yield all49 original IDs and exact immutable row-major requests lazily.

    Holds one case uint64 map and at most one source coordinate array. Empty
    sources are explicit; exhausting the iterator also rechecks file hashes.
    """
    token = _json(item)
    frozen = json.loads(token)
    bindings = _fields(frozen)
    verify_files(bindings)
    report = read(frozen['path'])
    _require(report['status'] == 'complete_supported_mean_null_union'
        and report['policy'] == POLICY and report['key'] == frozen['key']
        and report['counts'] == frozen['counts']
        and report['arrays_path'] == frozen['arrays_path']
        and report['arrays_sha256'] == frozen['arrays_sha256'], 'bound null request receipt differs')
    with np.load(frozen['arrays_path'], allow_pickle=False) as archive:
        _require(set(archive.files) == {'needed_bits'}, 'exact null request array roster required')
        bits = archive['needed_bits']
    _require(bits.dtype == np.uint64 and bits.ndim == 2 and min(bits.shape) > 0
        and bits.size <= 4_194_304 and list(bits.shape) == report['screen_shape']
        and not np.any(bits >> np.uint64(49))
        and _array_sha(bits) == report['needed_bits_sha256'], 'null request array fingerprint differs')
    _require(set(report['source_samples']) == {str(sid) for sid in range(49)},
        'explicit all49 source request counts required')
    total = 0
    for sid in range(49):
        flat = np.flatnonzero(bits.ravel() & np.uint64(1 << sid))
        _require(len(flat) == report['source_samples'][str(sid)], 'source sample count differs')
        xy = np.column_stack((flat % bits.shape[1], flat//bits.shape[1])).astype(np.int64)
        total += len(xy)
        yield sid, np.frombuffer(xy.tobytes(), dtype=np.int64).reshape(-1, 2)
    _require(total == report['counts']['null_samples'], 'complete null request total differs')
    verify_files(bindings)
    _require(_json(item) == token, 'caller null request receipt changed during iteration')
