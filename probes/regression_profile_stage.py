"""Source-bound optional profile recovery and exact pre-oracle replay.

This adapter only imports already fitted arrays and declared source energies.
It has no fixture, RGB renderer, target-artwork or quality-metric API.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from cadence.inverse_drawing import InverseDrawing


FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')
POLICY = dict(schema='stored_continuous_profile_recovery_v1', configurable_parameters=False,
    input_scope='same-scene cached current and conditioned-independent/complexity source fits',
    source_refit=False, target_access=False, cache_modified=False,
    evaluation_replay_required=True)
PRODUCERS = {'cadence/profile_recovery.py', 'probes/regression_profile_stage.py',
    'eval/test_regression_profile_stage.py', 'eval/test_profile_recovery.py',
    'eval/test_profile_recovery_oracle.py'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _check(path, expected):
    if sha(path) != expected:
        raise ValueError('profile input binding changed: '+str(path))


def _inside(directory, name):
    path = (Path(directory)/name).resolve()
    if not path.is_relative_to(Path(directory).resolve()):
        raise ValueError('profile archive path escapes case directory')
    return path


def _arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    for value in result.values():
        value.setflags(write=False)
    return result


def _save_arrays(directory, name, arrays):
    path = directory/(name+'.npz')
    np.savez_compressed(path, **arrays)
    return dict(path=path.name, sha256=sha(path))


def resolve_pipeline(cache_path, *, spec):
    """Find the uniquely bound source pipeline, including imported V15 caches."""
    cache_path = Path(cache_path).resolve()
    cache = read(cache_path)
    if (cache.get('status') != 'complete' or cache.get('scene_id') != spec['scene_id']
            or cache.get('condition') != spec['condition']):
        raise ValueError('profile cache scene or completion differs')
    candidates = [Path(name).resolve() for name in cache['imported_files']
        if Path(name).name == 'fit-frozen.json' and Path(name).parent.name == 'pipeline']
    if len(candidates) != 1:
        raise ValueError('exactly one source-bound pipeline is required')
    path = candidates[0]
    _check(path, cache['imported_files'][str(path)])
    pipeline = read(path)
    if (pipeline.get('status') != 'scene_prefix_frozen_before_any_target_scoring'
            or pipeline.get('scene_id') != spec['key']
            or pipeline.get('source_hashes') != cache['source_hashes']
            or pipeline.get('local_shape') != cache['local_shape']
            or pipeline.get('screen_shape') != cache['screen_shape']
            or pipeline.get('source_ids') != list(range(49))
            or pipeline.get('drawing_ids') != ['a', 'b']
            or pipeline.get('fixture_or_noise_truth_access') is not False
            or _canonical(pipeline.get('config')) != _canonical(cache['pipeline_settings'])):
        raise ValueError('profile source pipeline identity, geometry or source policy differs')
    if set(cache['source_hashes']) != {str(i) for i in range(49)}:
        raise ValueError('profile stage requires all49 original source bindings')
    return cache_path, cache, path, pipeline


def _wrapper(identity, arrays, outside_known, original_report, origin):
    if set(arrays) != set(FIELDS):
        raise ValueError('profile drawing archive must contain exactly five fields')
    report = deepcopy(original_report)
    report['imported_profile_stage_input'] = dict(array_origin=origin,
        report_origin='original unconditioned baseline metadata; not a new solver certificate')
    return InverseDrawing(identity, outside_known=outside_known, report=report, **arrays)


def _execute(directory, files, metadata, identity):
    from cadence.profile_recovery import recover_continuous_profile
    names = metadata['inputs'][identity]
    def load(label):
        return _arrays(_inside(directory, files[names[label]]['path']))
    original_report = read(_inside(directory, files[names['original_report']]['path']))
    outside = metadata['outside_known'][identity]
    current = _wrapper(identity, load('current'), outside, original_report, 'current cached candidate')
    independent = _wrapper(identity, load('independent'), outside, original_report,
        'conditioned-independent source profile')
    complexity = _wrapper(identity, load('complexity'), outside, original_report,
        'endpoint complexity source candidate')
    incoming_diagnostics = load('current_diagnostics')
    result = recover_continuous_profile(current, independent, complexity,
        load('complexity_diagnostics'), incoming_diagnostics['state'],
        precision=np.asarray(metadata['precision'][identity], np.float64),
        zero_noise_confirmed=metadata['zero_noise_confirmed'],
        zero_noise_provenance=metadata['zero_noise_provenance'])
    drawing = {field: getattr(result.drawing, field) for field in FIELDS}
    for field in FIELDS[2:]:
        if not _equal(drawing[field], getattr(current, field)):
            raise ValueError('profile stage modified observed support metadata')
    output_diagnostics = dict(incoming_diagnostics, state=result.state)
    for key, value in result.diagnostics.items():
        if not isinstance(value, np.ndarray):
            raise ValueError('profile result diagnostics must be array-valued')
        output_diagnostics['profile_recovery__'+key] = value
    return drawing, output_diagnostics, result


def _equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _zero_noise_contract(spec, calibration, calibration_hash):
    covariance = np.asarray(calibration.get('bgr_covariance'))
    confirmed = bool(spec['condition'] == 'clean' and spec['fixture_kwargs']['noise_sigma'] == 0
        and calibration.get('reliable') is True and calibration.get('status') == 'measured_zero_centered_variance'
        and calibration.get('pooled_sigma') == 0 and covariance.shape == (3, 3) and np.all(covariance == 0))
    provenance = _canonical(dict(calibration_sha256=calibration_hash,
        calibration_status=calibration.get('status'), declared_condition=spec['condition'],
        exact_zero_covariance_confirmed=confirmed))
    return confirmed, provenance


def archive_profile_stage(directory, files, cache_path, *, spec):
    """Archive immutable inputs, apply core, replace case-local current outputs only."""
    directory = Path(directory).resolve()
    files = deepcopy(files)
    cache_path, cache, pipeline_path, pipeline = resolve_pipeline(cache_path, spec=spec)
    metadata = dict(enabled=True, policy=deepcopy(POLICY), cache_path=str(cache_path),
        cache_sha256=sha(cache_path), pipeline_path=str(pipeline_path), pipeline_sha256=sha(pipeline_path),
        source_hashes=deepcopy(cache['source_hashes']), outside_known=deepcopy(cache['outside_known']),
        inputs={}, input_origins={}, reports={}, precision={},
        current_diagnostics_semantics='incoming historical diagnostics retained; state and profile_recovery__ fields describe final optional stage')

    def copy_bound(name, source, expected):
        source = Path(source).resolve()
        _check(source, expected)
        destination = directory/(name+source.suffix)
        shutil.copyfile(source, destination)
        _check(destination, expected)
        files[name] = dict(path=destination.name, sha256=expected)
        metadata['input_origins'][name] = dict(path=str(source), sha256=expected)

    calibration = cache['files']['calibration']
    copy_bound('profile-input-calibration', cache_path.parent/calibration['path'], calibration['sha256'])
    metadata['zero_noise_confirmed'], metadata['zero_noise_provenance'] = _zero_noise_contract(spec,
        read(directory/files['profile-input-calibration']['path']), calibration['sha256'])
    # Input copies finish before current case-local files can be replaced.
    for identity in ('a', 'b'):
        names = {}
        for label, key in (('current', 'drawing-'), ('current_diagnostics', 'diagnostics-')):
            item = cache['files'][key+identity]
            name = 'profile-input-'+label.replace('_', '-')+'-'+identity
            copy_bound(name, cache_path.parent/item['path'], item['sha256'])
            names[label] = name
            current_key = ('current-' if label == 'current' else 'current-diagnostics-')+identity
            _check(_inside(directory, files[current_key]['path']), item['sha256'])
        for label, key in (('independent', 'conditioned-independent-'), ('complexity', 'complexity-'),
                ('complexity_diagnostics', 'complexity-diagnostics-'), ('original_report', 'original-report-')):
            item = pipeline['files'][key+identity]
            source = (pipeline_path.parent/item['path']).resolve()
            if cache['imported_files'].get(str(source)) != item['sha256']:
                raise ValueError('profile source array is not bound by the current cache')
            name = 'profile-input-'+label.replace('_', '-')+'-'+identity
            copy_bound(name, source, item['sha256'])
            names[label] = name
        metadata['inputs'][identity] = names
        metadata['precision'][identity] = read(directory/files[names['original_report']]['path'])['covariance_metric']['precision']
    for identity in ('a', 'b'):
        drawing, diagnostics, result = _execute(directory, files, metadata, identity)
        files['current-'+identity] = _save_arrays(directory, 'current-'+identity, drawing)
        files['current-diagnostics-'+identity] = _save_arrays(directory, 'current-diagnostics-'+identity, diagnostics)
        files['profile-result-'+identity] = _save_arrays(directory, 'profile-result-'+identity, result.diagnostics)
        metadata['reports'][identity] = deepcopy(result.report)
    _check(cache_path, metadata['cache_sha256'])
    _check(pipeline_path, metadata['pipeline_sha256'])
    for item in metadata['input_origins'].values():
        _check(item['path'], item['sha256'])
    return files, metadata


def verify_profile_bindings(directory, fit):
    """Validate optional-stage provenance without constructing any fixture."""
    metadata = fit.get('profile_recovery')
    if metadata is None:
        return False
    if (metadata.get('enabled') is not True or metadata.get('policy') != POLICY
            or metadata.get('source_hashes') != fit['source_hashes']
            or metadata.get('outside_known') != fit['outside_known']
            or set(metadata.get('inputs', {})) != {'a', 'b'}
            or set(metadata.get('reports', {})) != {'a', 'b'}
            or set(metadata.get('precision', {})) != {'a', 'b'}):
        raise ValueError('optional profile policy or original source binding differs')
    cache_path, cache, pipeline_path, pipeline = resolve_pipeline(metadata['cache_path'], spec=fit)
    if (str(pipeline_path) != metadata['pipeline_path'] or cache['source_hashes'] != fit['source_hashes']
            or cache['outside_known'] != fit['outside_known'] or cache['local_shape'] != fit['local_shape']
            or cache['screen_shape'] != fit['screen_shape']
            or str(cache_path) != str(Path(fit['upstream_cache']['current']).resolve())):
        raise ValueError('optional profile archive is not the current same-scene source pipeline')
    for path, expected in ((cache_path, metadata['cache_sha256']), (pipeline_path, metadata['pipeline_sha256'])):
        if fit['imported_files'].get(str(path)) != expected:
            raise ValueError('optional profile producer input missing from immutable bindings')
        _check(path, expected)
    expected_origins = {}
    calibration = cache['files']['calibration']
    calibration_path = (cache_path.parent/calibration['path']).resolve()
    expected_origins['profile-input-calibration'] = dict(path=str(calibration_path), sha256=calibration['sha256'])
    archived_calibration = fit['files']['profile-input-calibration']
    if archived_calibration['sha256'] != calibration['sha256']:
        raise ValueError('profile zero-noise calibration differs from cached source calibration')
    calibration_copy = _inside(directory, archived_calibration['path'])
    _check(calibration_copy, calibration['sha256'])
    confirmed, provenance = _zero_noise_contract(fit, read(calibration_copy), calibration['sha256'])
    if (metadata.get('zero_noise_confirmed') is not confirmed
            or metadata.get('zero_noise_provenance') != provenance):
        raise ValueError('profile zero-noise contract is not bound to actual source calibration')
    for identity, names in metadata['inputs'].items():
        labels = {'current': ('drawing-', cache_path, cache),
            'current_diagnostics': ('diagnostics-', cache_path, cache),
            'independent': ('conditioned-independent-', pipeline_path, pipeline),
            'complexity': ('complexity-', pipeline_path, pipeline),
            'complexity_diagnostics': ('complexity-diagnostics-', pipeline_path, pipeline),
            'original_report': ('original-report-', pipeline_path, pipeline)}
        if set(names) != set(labels):
            raise ValueError('complete profile input roles required')
        for label, (prefix, origin, record) in labels.items():
            item = record['files'][prefix+identity]
            name = names[label]
            expected_origins[name] = dict(path=str((origin.parent/item['path']).resolve()), sha256=item['sha256'])
            archived = fit['files'][name]
            if archived['sha256'] != item['sha256']:
                raise ValueError('archived profile input differs from bound upstream array')
            _check(_inside(directory, archived['path']), item['sha256'])
        original = read(_inside(directory, fit['files'][names['original_report']]['path']))
        if metadata['precision'][identity] != original['covariance_metric']['precision']:
            raise ValueError('profile precision differs from bound source metric')
    if metadata['input_origins'] != expected_origins:
        raise ValueError('profile source input role or path differs')
    for item in expected_origins.values():
        if fit['imported_files'].get(item['path']) != item['sha256']:
            raise ValueError('profile source input is not globally hash-bound')
        _check(item['path'], item['sha256'])
    return True


def replay_profile_stage(directory, fit):
    """Exactly replay both drawings before any oracle scoring or rendering."""
    if not verify_profile_bindings(directory, fit):
        return None
    for identity in ('a', 'b'):
        drawing, diagnostics, result = _execute(directory, fit['files'], fit['profile_recovery'], identity)
        expected = {'current-'+identity: drawing, 'current-diagnostics-'+identity: diagnostics,
            'profile-result-'+identity: result.diagnostics}
        for key, values in expected.items():
            item = fit['files'][key]
            _check(_inside(directory, item['path']), item['sha256'])
            actual = _arrays(_inside(directory, item['path']))
            if set(actual) != set(values) or any(not _equal(actual[name], values[name]) for name in actual):
                raise ValueError('optional profile replay arrays differ: '+key)
        if _canonical(result.report) != _canonical(fit['profile_recovery']['reports'][identity]):
            raise ValueError('optional profile replay report differs')
    return dict(replayed=True, drawings=['a', 'b'], all_output_fields_and_diagnostics_byte_exact=True,
        original_source_inputs_verified=True, performed_before_oracle_scoring=True)
