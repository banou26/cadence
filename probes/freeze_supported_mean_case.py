"""Freeze complete supported-mean geometry recipes without choosing anchors.

The outer runner authenticates all12 fresh-V26 census cases and freezes every
recipe before residual access. This leaf independently recounts all121 frames.
Only the pure, pinned materialize_chunk function later selects anchors; neither
it nor this freezer accepts original RGB, residuals, scores or target errors.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from cadence.clean_opaque_components import _array_sha
from probes.accepted_context_stream import _plain
from probes.chunked_context_scoring import MAX_GROUPS
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json
from probes import supported_context_v26_case as census
from probes import supported_context_v26_frames as frames
from probes import supported_mean_geometry as geometry


SELECTOR_PRODUCERS = (
    'probes/freeze_supported_mean_case.py', 'probes/supported_mean_geometry.py',
    'probes/chunked_context_scoring.py', 'probes/context_mean_contrast.py',
    'probes/moving_context_validation.py', 'probes/moving_context_validation_fast.py',
    'probes/audit_v15_scenes.py',
)
NEW_PRODUCERS = set(geometry.NEW_PRODUCERS) | set(frames.NEW_PRODUCERS) | set(SELECTOR_PRODUCERS) | {
    'eval/test_freeze_supported_mean_case.py', 'probes/supported_context_v26_case.py',
    'probes/supported_context_v26_inputs.py', 'probes/regression_profile_stage.py',
    'probes/run_regression.py', 'probes/run_bucket_regression.py',
    'probes/run_null_component_regression.py',
}
STATUS = 'complete_supported_mean_geometry_recipes_before_residuals'
POLICY = dict(schema='supported_mean_case_recipe_freeze_v1', source_frames=49,
    output_frames=121, maximum_chunk_groups=MAX_GROUPS, geometry_policy=geometry.POLICY,
    full_census_authentication_owned_by_outer=True, original_residual_access=False,
    original_rgb_access=False, native_mask_or_error_decode=False, scores_computed=False,
    groups_selected=False, empty_groups_dropped=False, anchors_materialized=False,
    all12_recipes_required_before_residuals=True, native_rendering_performed=False,
    artifact_free_claim=False)
CHUNK_FIELDS = {'path', 'sha256', 'arrays_path', 'arrays_sha256', 'output_index',
    'group_count', 'first_group_id', 'last_group_id', 'candidate_occurrences'}
GEOMETRY_FIELDS = ('translations', 'drawing_ids', 'known_bits')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(_plain(value), sort_keys=True, allow_nan=False, separators=(',', ':'))


def _copy(value):
    return json.loads(_json(value))


def _integer(value, low, high, name):
    _require(type(value) is int and low <= value <= high, 'bounded integer required: '+name)
    return value


def selector_binding():
    """Bind the exact pure recipe interpreter and its numerical runtime."""
    return dict(schema='supported_mean_pure_recipe_interpreter_v1', numpy=np.__version__,
        source_files={name: sha(ROOT/name) for name in SELECTOR_PRODUCERS}, search=dict(geometry.SEARCH))


def _selector_files(binding):
    _require(_json(binding) == _json(selector_binding()), 'frozen pure selector code, search or NumPy runtime differs')
    return {str(ROOT/name): value for name, value in binding['source_files'].items()}


def _files(item):
    result = {}
    for path_name, hash_name in (('path', 'sha256'), ('arrays_path', 'arrays_sha256')):
        path, digest = item[path_name], item[hash_name]
        _require(type(path) is str and str(Path(path).resolve()) == path
            and frames._digest(digest), 'absolute bound artifact path and SHA256 required')
        result = merge_bindings(result, {path: digest})
    return result


def _source(spec, source_item):
    verify_files(_files(source_item))
    positions, identities = frames._source_geometry(spec, source_item)
    report = read(source_item['path'])
    with np.load(source_item['arrays_path'], allow_pickle=False) as archive:
        known = archive['known_bits']
    _require(known.shape == tuple(spec['screen_shape'])
        and _array_sha(known) == report['array_hashes']['known_bits'],
        'current source-null certification array fingerprint or screen shape differs')
    return geometry.SupportedMeanGeometry(spec['key'], positions, identities, known)


def _save_source(output, source, spec, source_item):
    archive, path = output/'source-geometry.npz', output/'source-geometry.json'
    np.savez_compressed(archive, **{name: getattr(source, name) for name in GEOMETRY_FIELDS})
    metadata = dict(schema='supported_mean_source_geometry_v1', case_id=source.case_id,
        array_hashes=dict(source.hashes), arrays_sha256=sha(archive), source_context=source_item,
        source_hashes=spec['source_hashes'], source_roster=spec['source_roster'],
        certification_scope='inherited fresh original-only certified-null bitset, not re-extracted here')
    atomic_json(path, metadata, exclusive=True)
    return dict(path=str(path), sha256=sha(path), arrays_path=str(archive), arrays_sha256=metadata['arrays_sha256'])


def load_source_geometry(item):
    """Read only three authenticated recipe arrays into private immutable storage."""
    token = _json(item)
    frozen = json.loads(token)
    bindings = _files(frozen)
    verify_files(bindings)
    _require(Path(frozen['path']).name == 'source-geometry.json'
        and Path(frozen['arrays_path']) == Path(frozen['path']).with_suffix('.npz'),
        'source geometry artifact association differs')
    metadata = read(frozen['path'])
    _require(metadata['schema'] == 'supported_mean_source_geometry_v1'
        and metadata['arrays_sha256'] == frozen['arrays_sha256'], 'source geometry receipt differs')
    with np.load(frozen['arrays_path'], allow_pickle=False) as archive:
        _require(len(archive.files) == 3 and set(archive.files) == set(GEOMETRY_FIELDS),
            'exact geometry-only source fields required')
        source = geometry.SupportedMeanGeometry(metadata['case_id'], **{name: archive[name] for name in GEOMETRY_FIELDS})
    _require(dict(source.hashes) == metadata['array_hashes'], 'source geometry array fingerprint differs')
    verify_files(bindings)
    _require(_json(item) == token, 'caller source geometry receipt changed')
    return source


def _validate_keys(keys, masses, contract, source):
    _require(keys.dtype == np.uint64 and keys.ndim == 2 and keys.shape[1] == 4
        and masses.dtype == np.int64 and masses.shape == (len(keys),)
        and len(keys) <= source.known_bits.size and np.all((masses > 0) & (masses <= source.known_bits.size))
        and np.all(keys[:, 2:] <= 1), 'bounded exact recipe keys and positive occurrence masses required')
    sid = _integer(contract['held_source_id'], 0, 48, 'held source ID')
    allowed = sum(1 << i for i, art in enumerate(source.drawing_ids) if art == source.drawing_ids[sid])
    _require(not np.any(keys[:, :2] & np.uint64(((1 << 64)-1)^allowed))
        and np.array_equal(keys[:, :2] == 0, keys[:, 2:].astype(bool))
        and not np.any((keys[:, 3] == 0) & ((keys[:, 1] & np.uint64(1 << sid)) == 0)),
        'same-art context bits, exterior or held-self recipe membership differs')
    if len(keys):
        _require(contract['clean'] is False and contract['anchor'] is False
            and (not keys[:, 2:].any() or contract['exterior_confirmed'] is True),
            'disabled or uncertified exterior recipe cannot contain groups')
    # Validate all possible frame offsets with Python integers, before any
    # future NumPy stencil subtraction or anchor search can wrap int64.
    for position in (contract['query_position'], contract['held_position']):
        _require(len(position) == 2 and all(type(v) is int and -(1 << 63) <= v < (1 << 63) for v in position),
            'bounded exact frame positions required')
        for xy in source.translations:
            _require(all(-(1 << 63) <= int(xy[a])-position[a] < (1 << 63) for a in (0, 1)),
                'source/frame offset exceeds int64 arithmetic')


def _save_chunk(output, ordinal, first, keys, masses, contract, source_item, binding, source):
    path = output/'chunks'/f'{ordinal:05d}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = path.with_suffix('.npz')
    np.savez_compressed(archive, group_keys=keys, group_counts=masses)
    metadata = dict(schema='supported_mean_recipe_chunk_v1', contract=_copy(contract),
        first_group_id=first, group_count=len(keys), candidate_occurrences=sum(map(int, masses)),
        array_hashes=dict(group_keys=_array_sha(keys), group_counts=_array_sha(masses)),
        arrays_sha256=sha(archive), source_geometry=source_item,
        source_geometry_hashes=dict(source.hashes), selector_binding=binding,
        anchors_materialized=False, anchor_statistics=None)
    atomic_json(path, metadata, exclusive=True)
    return dict(path=str(path), sha256=sha(path), arrays_path=str(archive),
        arrays_sha256=metadata['arrays_sha256'], output_index=contract['output_index'],
        first_group_id=first, last_group_id=first+len(keys)-1, group_count=len(keys),
        candidate_occurrences=metadata['candidate_occurrences'])


def load_chunk(item):
    """Return detached metadata and immutable <=500 recipe keys/counts.

    No anchors are selected. The caller supplies the source geometry separately
    to materialize_chunk, after the outer complete all12 recipe freeze.
    """
    token = _json(item)
    frozen = json.loads(token)
    _require(set(frozen) == CHUNK_FIELDS, 'exact recipe chunk receipt fields required')
    bindings = _files(frozen)
    verify_files(bindings)
    path = Path(frozen['path'])
    _require(path.suffix == '.json' and Path(frozen['arrays_path']) == path.with_suffix('.npz'),
        'recipe metadata/archive association differs')
    count = _integer(frozen['group_count'], 1, MAX_GROUPS, 'chunk group count')
    first = _integer(frozen['first_group_id'], 0, (1 << 63)-1, 'first group ID')
    _require(first+count-1 < (1 << 63) and frozen['last_group_id'] == first+count-1,
        'complete increasing chunk group IDs required')
    index = _integer(frozen['output_index'], 0, 120, 'chunk frame')
    metadata = read(path)
    _require(metadata['schema'] == 'supported_mean_recipe_chunk_v1'
        and metadata['contract']['output_index'] == index and metadata['first_group_id'] == first
        and metadata['group_count'] == count and metadata['arrays_sha256'] == frozen['arrays_sha256']
        and metadata['anchors_materialized'] is False and metadata['anchor_statistics'] is None,
        'recipe chunk metadata receipt differs')
    with np.load(frozen['arrays_path'], allow_pickle=False) as archive:
        _require(len(archive.files) == 2 and set(archive.files) == {'group_keys', 'group_counts'},
            'exact recipe-only chunk array roster required')
        keys, masses = archive['group_keys'], archive['group_counts']
    _require(keys.dtype == np.uint64 and keys.shape == (count, 4)
        and masses.dtype == np.int64 and masses.shape == (count,)
        and np.all((masses > 0) & (masses <= 4_194_304))
        and metadata['array_hashes'] == dict(group_keys=_array_sha(keys), group_counts=_array_sha(masses))
        and metadata['candidate_occurrences'] == frozen['candidate_occurrences'] == sum(map(int, masses)),
        'recipe array fingerprints or complete occurrence mass differ')
    verify_files(bindings)
    _require(_json(item) == token, 'chunk receipt changed during loading')
    return dict(metadata, group_keys=frames._immutable(keys), group_counts=frames._immutable(masses))


def materialize_chunk(item, sourcegeometry):
    """Pure residual-blind expansion; all records finish before the tuple returns.

    The outer workflow must freeze all12 recipes first and prevent score-based
    feedback into this producer. Empty/cancelled/no-anchor groups are retained.
    """
    recipe = load_chunk(item)
    _selector_files(recipe['selector_binding'])
    _require(isinstance(sourcegeometry, geometry.SupportedMeanGeometry)
        and sourcegeometry.case_id == recipe['contract']['case_id']
        and dict(sourcegeometry.hashes) == recipe['source_geometry_hashes'],
        'materialization requires the exact frozen source geometry')
    _validate_keys(recipe['group_keys'], recipe['group_counts'], recipe['contract'], sourcegeometry)
    result = tuple(sourcegeometry.freeze_group(recipe['contract'], key, int(mass),
        group_id=recipe['first_group_id']+i)
        for i, (key, mass) in enumerate(zip(recipe['group_keys'], recipe['group_counts'], strict=True)))
    _selector_files(recipe['selector_binding'])
    verify_files(_files(item))
    return result


def _inputs(spec, source_item, receipt):
    return census.verify_case_outputs(receipt, spec, source_item), read(receipt['path'])


def _array_digest(dtype, shape):
    digest = hashlib.sha256()
    digest.update(np.dtype(dtype).str.encode('ascii'))
    digest.update(str(shape).encode('ascii'))
    return digest


def _verify_body(report, spec, source_item, receipt, output):
    inputs, census_report = _inputs(spec, source_item, receipt)
    inputs = merge_bindings(inputs, _selector_files(report['selector_binding']))
    source = _source(spec, source_item)
    saved_source = load_source_geometry(report['source_geometry'])
    source_meta = read(report['source_geometry']['path'])
    _integer(report['chunk_size'], 1, MAX_GROUPS, 'chunk size')
    _integer(report['rows'], 1, 256, 'row-strip height')
    _require(report['status'] == STATUS and report['key'] == spec['key']
        and _json(report['policy']) == _json(POLICY) and report['census_case'] == receipt
        and report['source_context'] == source_item and report['input_bindings'] == inputs
        and report['source_geometry']['path'] == str(output/'source-geometry.json')
        and saved_source.case_id == source.case_id and dict(saved_source.hashes) == dict(source.hashes)
        and source_meta['source_context'] == source_item and source_meta['source_hashes'] == spec['source_hashes']
        and source_meta['source_roster'] == spec['source_roster']
        and report['anchors_materialized'] is False and report['anchor_statistics'] is None
        and len(report['frames']) == 121, 'complete bound geometry recipe case required')
    outputs, totals, reasons = _files(report['source_geometry']), Counter(), Counter()
    next_group = next_chunk = 0
    for index, (row, census_frame) in enumerate(zip(report['frames'], census_report['frames'], strict=True)):
        _require(row['output_index'] == index and row['counts'] == census_frame['counts']
            and row['contract'] == census_frame['contract']
            and row['census_arrays_path'] == census_frame['arrays_path']
            and row['census_arrays_sha256'] == census_frame['arrays_sha256'],
            'every census frame and complete disabled/active count must remain associated')
        n = census_frame['counts']['groups']
        keys_digest, counts_digest = _array_digest(np.uint64, (n, 4)), _array_digest(np.int64, (n,))
        groups = mass = 0
        for item in row['chunks']:
            _require(item['path'] == str(output/'chunks'/f'{next_chunk:05d}.json')
                and item['output_index'] == index and item['first_group_id'] == next_group
                and item['group_count'] <= report['chunk_size'], 'ordered frame/chunk association differs')
            recipe = load_chunk(item)
            _require(recipe['contract'] == row['contract']
                and recipe['source_geometry'] == report['source_geometry']
                and recipe['source_geometry_hashes'] == dict(source.hashes)
                and recipe['selector_binding'] == report['selector_binding'], 'recipe source/frame/selector association differs')
            keys, masses = recipe['group_keys'], recipe['group_counts']
            _validate_keys(keys, masses, row['contract'], source)
            keys_digest.update(keys.tobytes()); counts_digest.update(masses.tobytes())
            groups += len(keys); mass += sum(map(int, masses))
            outputs = merge_bindings(outputs, _files(item))
            next_group += len(keys); next_chunk += 1
        _require(keys_digest.hexdigest() == census_frame['array_hashes']['group_keys']
            and counts_digest.hexdigest() == census_frame['array_hashes']['group_counts']
            and groups == n and mass == row['counts']['candidate_occurrences'],
            'missing recipe group or occurrence mass in frozen frame')
        totals.update({name: row['counts'][name] for name in census.TOTALS})
        totals['groups'] += groups
        reasons.update(row['counts']['reasons'])
    totals.update(frames=121, chunks=next_chunk,
        disabled_frames=sum(bool(f['contract']['clean'] or f['contract']['anchor']) for f in report['frames']))
    _require(dict(totals) == report['counts'] and dict(reasons) == report['reason_counts']
        and outputs == report['output_bindings'], 'complete recipe case output/count closure differs')
    verify_files(merge_bindings(inputs, outputs))
    return inputs, outputs


def verify_case_outputs(item, spec, source_item, census_case_report):
    """Verify recipe keys/order/mass against census array hashes, in bounded chunks.

    Does not repeat the full frame-map recount or materialize/search anchors.
    """
    originals = (item, spec, source_item, census_case_report)
    tokens = tuple(_json(value) for value in originals)
    item, spec, source_item, receipt = (json.loads(token) for token in tokens)
    path = Path(item['path']).resolve()
    verify_files({str(path): item['sha256']})
    report = read(path)
    inputs, outputs = _verify_body(report, spec, source_item, receipt, path.parent)
    _require(item['key'] == spec['key'] and item['counts'] == report['counts']
        and item['input_bindings'] == inputs and item['output_bindings'] == outputs,
        'returned recipe case receipt differs from disk')
    verify_files({str(path): item['sha256']})
    _require(tuple(_json(value) for value in originals) == tokens, 'caller recipe metadata changed during verification')
    return merge_bindings(inputs, outputs, {str(path): item['sha256']})


def freeze_case(spec, source_item, census_case_report, output, *, rows=128, chunk_size=500):
    """Freeze all121 frame recipes, not anchors, from a bound fresh-V26 case item."""
    originals = (spec, source_item, census_case_report, POLICY)
    tokens = tuple(_json(value) for value in originals)
    spec, source_item, receipt, policy = (json.loads(token) for token in tokens)
    _integer(rows, 1, 256, 'row-strip height')
    _integer(chunk_size, 1, MAX_GROUPS, 'chunk size')
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh recipe output directory required')
    inputs, census_report = _inputs(spec, source_item, receipt)
    binding = selector_binding()
    inputs = merge_bindings(inputs, _selector_files(binding))
    source = _source(spec, source_item)
    output.mkdir(parents=True, exist_ok=False)
    completed, outputs, totals, reasons = [], {}, Counter(), Counter()
    next_group = next_chunk = 0
    try:
        geometry_item = _save_source(output, source, spec, source_item)
        outputs = _files(geometry_item)
        for frame in census_report['frames']:
            loaded = frames.load_frame_groups(frame, spec, source_item, rows=rows)
            keys, masses, chunks = loaded['group_keys'], loaded['group_counts'], []
            contract = _copy(loaded['contract'])
            _validate_keys(keys, masses, contract, source)
            for start in range(0, len(keys), chunk_size):
                stop = min(start+chunk_size, len(keys))
                item = _save_chunk(output, next_chunk, next_group, keys[start:stop], masses[start:stop],
                    contract, geometry_item, binding, source)
                chunks.append(item); outputs = merge_bindings(outputs, _files(item))
                next_group += stop-start; next_chunk += 1
            completed.append(dict(output_index=frame['output_index'], contract=contract,
                counts=_copy(loaded['counts']), chunks=chunks,
                census_arrays_path=frame['arrays_path'], census_arrays_sha256=frame['arrays_sha256']))
            totals.update({name: loaded['counts'][name] for name in census.TOTALS})
            totals['groups'] += len(keys)
            reasons.update(loaded['counts']['reasons'])
        totals.update(frames=121, chunks=next_chunk,
            disabled_frames=sum(bool(f['contract']['clean'] or f['contract']['anchor']) for f in completed))
        report = dict(status=STATUS, key=spec['key'], policy=policy, census_case=receipt,
            source_context=source_item, source_geometry=geometry_item, selector_binding=binding,
            frames=completed, counts=dict(totals), reason_counts=dict(reasons),
            input_bindings=inputs, output_bindings=outputs, rows=rows, chunk_size=chunk_size,
            anchors_materialized=False, anchor_statistics=None)
        _verify_body(report, spec, source_item, receipt, output)
        _require(tuple(_json(value) for value in originals) == tokens,
            'caller census/source metadata or policy changed during recipe freeze')
        path = output/'report.json'
        atomic_json(path, report, exclusive=True)
        return dict(key=spec['key'], path=str(path), sha256=sha(path), counts=report['counts'],
            input_bindings=inputs, output_bindings=outputs)
    except Exception as error:
        atomic_json(output/'partial.json', dict(status='incomplete', completed_frames=len(completed),
            saved_chunks=next_chunk, error_type=type(error).__name__, error=str(error)))
        raise
