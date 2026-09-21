"""Fresh sparse original-only null samples for frozen supported-mean recipes.

The outer caller authenticates and freezes the complete coordinate union before
supplying its ordered iterator. This module replays every original, including
sources with empty requests; it never chooses sample coordinates or anchors.
No native RGB/error arrays, query image, target or residual estimate is read.
"""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from cadence.clean_opaque_components import _array_sha
from probes import freeze_supported_mean_case as recipes
from probes import moving_context_validation as context
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json, sha
from probes.supported_mean_geometry import SupportedMeanGeometry
from probes.v15_scene_pipeline import observation_hash


NEW_PRODUCERS = set(recipes.NEW_PRODUCERS) | {
    'probes/supported_mean_null_replay.py', 'eval/test_supported_mean_null_replay.py',
    'probes/v15_scene_pipeline.py', 'probes/moving_context_validation.py',
}
POLICY = dict(schema='supported_mean_sparse_original_null_replay_v1', original_sources=49,
    source_fps=24, coordinate_union_owned_by_outer=True, all49_replayed_including_empty=True,
    null_rule='unoccluded certified exterior and no source channel exactly0 or255',
    whole_screen_certification_rechecked=True, stored_values='exact original/background float32',
    residual='float64(original) - float64(background)', missing_coordinates='reject',
    native_arrays_decoded=False, query_or_target_access=False, anchors_selected=False,
    thresholds_selected=False, artifact_free_claim=False)
STATUS = 'complete_supported_mean_sparse_original_null_replay'
IDS = tuple(range(49))
ARRAYS = {'xy', 'original', 'background'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _immutable(value):
    value = np.ascontiguousarray(value)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _xy(value, shape, *, sorted_unique):
    xy = np.asarray(value)
    _require(xy.dtype == np.int64 and xy.ndim == 2 and xy.shape[1] == 2,
        'exact int64[N,2] requested screen coordinates required')
    h, w = shape
    _require(np.all(xy >= 0) and np.all(xy < [w, h]), 'requested coordinate outside source viewport')
    flat = xy[:, 1]*w+xy[:, 0]
    _require(not sorted_unique or np.all(flat[1:] > flat[:-1]),
        'row-major sorted unique source coordinates required')
    return _immutable(xy), flat


def _facade_contract(facade, spec):
    _require(not any(hasattr(facade, name) for name in ('truth', 'render', 'background_at')),
        'restricted original-only facade required')
    ids = tuple(facade.source_ids)
    _require(ids == IDS and all(type(value) is int for value in ids)
        and tuple(facade.screen_shape) == tuple(spec['screen_shape'])
        and tuple(facade.local_shape) == tuple(spec['local_shape'])
        and set(facade.drawing_ids) == set(spec['outside_known']) == {'a', 'b'},
        'complete49 original-only facade roster and shapes required')


def replay_case(facade, spec, source_item, geometry, coordinates, output):
    """Save all49 sparse sample rows from a lazy complete coordinate iterator.

    ``coordinates`` yields exactly (source_id, sorted unique int64 xy) for
    0..48, including empties. The caller owns its frozen-union provenance.
    Only one requested source's image/background/sample arrays are live here.
    The facade boundary is an API access contract, not Python sandbox security.
    """
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh null replay output directory required')
    originals = (spec, source_item, POLICY)
    tokens = tuple(_json(value) for value in originals)
    spec, source_item, policy = (json.loads(token) for token in tokens)
    _facade_contract(facade, spec)
    _require(isinstance(geometry, SupportedMeanGeometry) and geometry.case_id == spec['key'],
        'matching immutable supported-mean source geometry required')
    expected_geometry = recipes._source(spec, source_item)
    _require(dict(geometry.hashes) == dict(expected_geometry.hashes),
        'supplied geometry differs from frozen source geometry/certification')
    geometry_hashes = dict(geometry.hashes)
    del expected_geometry
    bindings = recipes._files(source_item)
    producers = {str(ROOT/name): sha(ROOT/name) for name in NEW_PRODUCERS}
    bindings = merge_bindings(bindings, producers)
    verify_files(bindings)
    iterator = iter(coordinates)
    output.mkdir(parents=True, exist_ok=False)
    rows, outputs, hashes = [], {}, {}
    shape = tuple(spec['screen_shape'])
    try:
        for sid in IDS:
            try:
                request = next(iterator)
            except StopIteration as error:
                raise ValueError('coordinate iterator omitted an original source') from error
            _require(isinstance(request, (tuple, list)) and len(request) == 2
                and type(request[0]) is int and request[0] == sid,
                'exact chronological all49 requested source IDs required')
            xy, _ = _xy(request[1], shape, sorted_unique=True)
            xy_hash = _array_sha(xy)
            obs = facade.source_observation(sid)
            digest = observation_hash(obs)
            art = spec['source_roster'][str(sid)]
            _require(type(obs.source_id) is int and obs.source_id == sid
                and not isinstance(obs.time, (bool, np.bool_)) and obs.time == sid/24
                and obs.drawing_id == art == str(geometry.drawing_ids[sid])
                and facade.drawing_id_at_source(sid) == art
                and digest == spec['source_hashes'][str(sid)]
                and np.array_equal(context.source_position(obs.local_to_screen), geometry.translations[sid]),
                'original null replay source fingerprint, identity, clock or pose differs')
            image, background, visible = context.screen_arrays(obs)
            _require(image.shape == (*shape, 3), 'original screen shape differs from frozen geometry')
            censored = ((image == 0) | (image == 255)).any(-1)
            null = (visible & ~context.canvas(geometry.translations[sid], spec['local_shape'], shape) & ~censored
                if spec['outside_known'][art] else np.zeros(shape, bool))
            _require(np.array_equal(null, (geometry.known_bits & (np.uint64(1) << np.uint64(sid))) != 0),
                'complete source certified-null/censoring mask differs from frozen geometry')
            _require(null[xy[:, 1], xy[:, 0]].all(), 'uncertified requested original residual coordinate')
            arrays = dict(xy=xy, original=_immutable(image[xy[:, 1], xy[:, 0]]),
                background=_immutable(background[xy[:, 1], xy[:, 0]]))
            path = output/f'null-source-{sid:02d}.npz'
            np.savez_compressed(path, **arrays)
            _require(observation_hash(obs) == digest and _array_sha(xy) == xy_hash,
                'original or requested coordinate array changed during sparse persistence')
            value = sha(path)
            outputs[str(path)] = value
            hashes[str(sid)] = digest
            rows.append(dict(source_id=sid, drawing_id=art, time_numerator=sid, time_denominator=24,
                translation=geometry.translations[sid].tolist(), original_fingerprint=digest,
                null_mask_sha256=_array_sha(null), sample_count=len(xy), requested_xy_sha256=xy_hash,
                path=str(path), sha256=value, array_hashes={name: _array_sha(array) for name, array in arrays.items()}))
            del obs, image, background, visible, censored, null, arrays, xy, request
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            raise ValueError('coordinate iterator has extra sources after all49 originals')
        close = getattr(iterator, 'close', None)
        if close is not None:
            close()
        iterator = None
        _facade_contract(facade, spec)
        _require(tuple(_json(value) for value in originals) == tokens
            and geometry.case_id == spec['key'] and dict(geometry.hashes) == geometry_hashes,
            'null replay source metadata or policy changed')
        verify_files(merge_bindings(bindings, outputs))
        report = dict(status=STATUS, key=spec['key'], policy=policy, source_spec=spec, source_context=source_item,
            source_geometry_hashes=geometry_hashes, source_hashes=hashes, source_roster=spec['source_roster'],
            screen_shape=spec['screen_shape'], sources=rows,
            counts=dict(sources=49, samples=sum(row['sample_count'] for row in rows),
                empty_sources=sum(row['sample_count'] == 0 for row in rows)),
            input_bindings=bindings, output_bindings=outputs, producer_bindings=producers,
            all49_originals_and_complete_null_masks_rechecked=True,
            coordinate_union_authentication_owned_by_outer=True, numerical_runtime=dict(numpy=np.__version__),
            native_arrays_decoded=False, query_or_target_access=False, original_passes=1)
        path = output/'report.json'
        atomic_json(path, report, exclusive=True)
        return dict(key=spec['key'], path=str(path), sha256=sha(path), counts=report['counts'],
            input_bindings=bindings, output_bindings=outputs)
    except Exception as error:
        atomic_json(output/'partial.json', dict(status='incomplete', original_sources_completed=len(rows),
            error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        close = getattr(iterator, 'close', None)
        if close is not None:
            close()


def _load_report(item):
    frozen = json.loads(_json(item))
    path = Path(frozen['path']).resolve()
    _require(str(path) == frozen['path'] and path.name == 'report.json' and _digest(frozen['sha256']),
        'bound null replay report required')
    verify_files({str(path): frozen['sha256']})
    report = json.loads(path.read_text())
    _require(report['status'] == STATUS and report['key'] == frozen['key']
        and _json(report['policy']) == _json(POLICY) and report['original_passes'] == 1
        and report['all49_originals_and_complete_null_masks_rechecked'] is True
        and report['coordinate_union_authentication_owned_by_outer'] is True
        and report['native_arrays_decoded'] is False and report['query_or_target_access'] is False
        and report['numerical_runtime'] == dict(numpy=np.__version__) and len(report['sources']) == 49,
        'complete unchanged all49 original-only null replay required')
    spec = report['source_spec']
    _require(report['screen_shape'] == spec['screen_shape'] and spec['key'] == report['key']
        and report['source_roster'] == spec['source_roster']
        and report['source_hashes'] == spec['source_hashes']
        and set(report['source_hashes']) == set(report['source_roster']) == {str(sid) for sid in IDS},
        'complete original source fingerprints/roster required')
    geometry = recipes._source(spec, report['source_context'])
    _require(dict(geometry.hashes) == report['source_geometry_hashes'], 'null replay source geometry differs')
    expected_producers = {str(ROOT/name): sha(ROOT/name) for name in NEW_PRODUCERS}
    _require(report['producer_bindings'] == expected_producers,
        'complete original replay producer binding differs')
    expected_inputs = merge_bindings(recipes._files(report['source_context']), expected_producers)
    outputs = {}
    for sid, row in enumerate(report['sources']):
        _require(type(row['source_id']) is int and row['source_id'] == sid
            and type(row['time_numerator']) is int and row['time_numerator'] == sid
            and type(row['time_denominator']) is int and row['time_denominator'] == 24
            and row['drawing_id'] == spec['source_roster'][str(sid)] == str(geometry.drawing_ids[sid])
            and row['translation'] == geometry.translations[sid].tolist()
            and row['original_fingerprint'] == spec['source_hashes'][str(sid)]
            and type(row['sample_count']) is int and 0 <= row['sample_count'] <= geometry.known_bits.size
            and row['path'] == str(path.parent/f'null-source-{sid:02d}.npz')
            and _digest(row['sha256']) and set(row['array_hashes']) == ARRAYS
            and all(_digest(value) for value in row['array_hashes'].values())
            and row['requested_xy_sha256'] == row['array_hashes']['xy']
            and row['null_mask_sha256'] == _array_sha((geometry.known_bits & (np.uint64(1) << np.uint64(sid))) != 0),
            'complete sparse source identity/count/certification receipt differs')
        outputs[row['path']] = row['sha256']
    counts = dict(sources=49, samples=sum(row['sample_count'] for row in report['sources']),
        empty_sources=sum(row['sample_count'] == 0 for row in report['sources']))
    _require(_json(report['counts']) == _json(frozen['counts']) == _json(counts)
        and report['input_bindings'] == frozen['input_bindings'] == expected_inputs
        and report['output_bindings'] == frozen['output_bindings'] == outputs,
        'complete null replay input/output/count registry differs')
    bindings = merge_bindings(expected_inputs, outputs, {str(path): frozen['sha256']})
    verify_files(bindings)
    return report, geometry, bindings


class SparseNullProvider:
    """Read exact sparse float64 differences with at most one source cache.

    Cached arrays are private immutable verified bytes. File hashes are checked
    before/after each cache load; call verify() after consuming the provider to
    detect later on-disk mutation, including mutations of a cached source file.
    Coordinates may repeat or arrive in arbitrary order; none may be absent.
    """
    def __init__(self, item):
        self._report, self._geometry, self._bindings = _load_report(item)
        self.source_ids = IDS
        self.screen_shape = tuple(self._report['screen_shape'])
        self._cache = None
        self._closed = False

    @property
    def cached_source_id(self):
        return None if self._cache is None else self._cache[0]

    def _open(self):
        _require(not self._closed, 'sparse null provider is closed')

    def _source(self, source_id):
        if self._cache is not None and self._cache[0] == source_id:
            return self._cache
        self._cache = None
        row = self._report['sources'][source_id]
        binding = {row['path']: row['sha256']}
        verify_files(binding)
        with np.load(row['path'], allow_pickle=False) as archive:
            _require(len(archive.files) == 3 and set(archive.files) == ARRAYS,
                'exact sparse original/background/coordinate array fields required')
            arrays = {name: archive[name] for name in ARRAYS}
        _require({name: _array_sha(value) for name, value in arrays.items()} == row['array_hashes'],
            'sparse source array hashes differ')
        xy, flat = _xy(arrays['xy'], self.screen_shape, sorted_unique=True)
        _require(len(xy) == row['sample_count']
            and ((self._geometry.known_bits[xy[:, 1], xy[:, 0]] >> np.uint64(source_id)) & np.uint64(1)).all(),
            'sparse request count or certified-null membership differs')
        for name in ('original', 'background'):
            value = arrays[name]
            _require(value.dtype == np.float32 and value.shape == (len(xy), 3)
                and np.isfinite(value).all() and np.all((value >= 0) & (value <= 255)),
                'exact bounded original/background float32 sample rows required')
        _require(not ((arrays['original'] == 0) | (arrays['original'] == 255)).any(),
            'censored sparse original cannot be certified null')
        verify_files(binding)
        self._cache = source_id, _immutable(flat), _immutable(arrays['original']), _immutable(arrays['background'])
        return self._cache

    def read(self, source_id, xy):
        self._open()
        _require(type(source_id) is int and source_id in IDS, 'unknown original residual source ID')
        _, requested = _xy(xy, self.screen_shape, sorted_unique=False)
        _, available, original, background = self._source(source_id)
        positions = np.searchsorted(available, requested)
        present = positions < len(available)
        if present.any():
            present[present] &= available[positions[present]] == requested[present]
        _require(present.all(), 'requested original residual coordinate was not frozen/replayed')
        return _immutable(original[positions].astype(np.float64)-background[positions].astype(np.float64))

    def verify(self):
        self._open()
        verify_files(self._bindings)

    def close(self):
        self._cache = None
        self._geometry = None
        self._closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()


def load_provider(item):
    return SparseNullProvider(item)
