"""Standing six-scene native regression runner with source-bound fit caching."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.regression_fixture import SCENE_IDS, SCENE_SPECS, make_regression_case, regression_case_spec
from probes.probe_v15_multiscene import freeze_producers, verify_producers, source_only
from probes.v15_scene_pipeline import SceneStream, fit_scene, PRODUCERS as PIPELINE_PRODUCERS, SETTINGS as PIPELINE_SETTINGS
from probes.v15_null_stage import apply_null_stage, FIELDS, SETTINGS as NULL_SETTINGS
from probes.probe_v14_null_domain import PRODUCERS as NULL_PRODUCERS


UPSTREAM_PRODUCERS = tuple(sorted(set(PIPELINE_PRODUCERS) | set(NULL_PRODUCERS) | {
    'probes/v15_null_stage.py', 'probes/probe_v13_trajectory_classes.py',
    'probes/probe_v12_native_null_transport.py', 'probes/probe_v13_selected_null_transport.py',
    'probes/probe_v13_null_profile.py', 'probes/v12_frozen_inputs.py',
    'probes/probe_hd_drawing.py', 'probes/probe_hd_occupancy_graph.py',
    'probes/probe_v8_full_input_covariance.py'}))
CORPUS_PRODUCERS = ('eval/regression_fixture.py', 'eval/multiscene_fixture.py',
    'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
    'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py')
SETTINGS = dict(contextual_policy='exact_clean_context_only_v1', minimum_views=2,
    explicit_clean_contract_required=True, reliable_zero_covariance_required=True,
    grain_contextual_updates=False, upstream=PIPELINE_SETTINGS, null=NULL_SETTINGS)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value, *, exclusive=False):
    """Publish only a fully closed manifest; readers never see partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(name, path)
        else:
            os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def specs(screen_shape=(1080, 1920)):
    return [dict(key=scene+'-'+condition, scene_id=scene, condition=condition,
        role='regression', fixture_kwargs=dict(scene_id=scene, noise_sigma=sigma,
            screen_shape=list(screen_shape)))
        for scene in SCENE_IDS for condition, sigma in (('clean', 0.), ('grain', 1.7))]


def validate_pack(cases):
    expected = {scene+'-'+condition for scene in SCENE_IDS for condition in ('clean', 'grain')}
    if len(cases) != 12 or set(cases) != expected:
        raise ValueError('all six distinct scenes and both conditions are mandatory')


def upstream_identity(source_hashes, shape, screen_shape, producer_hashes, *, scene_id=None):
    return digest(dict(sources=source_hashes, local_shape=list(shape), screen_shape=list(screen_shape),
        scene_id=scene_id, producers=producer_hashes,
        pipeline_settings=PIPELINE_SETTINGS, null_settings=NULL_SETTINGS))


@contextmanager
def cache_lock(cache, fingerprint):
    directory = Path(cache)/'.locks'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/(fingerprint+'.lock')).open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def check_files(files):
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError('bound input changed: '+str(path))


def merge_bindings(*groups):
    result = {}
    for group in groups:
        for path, expected in group.items():
            path = str(Path(path).resolve())
            if path in result and result[path] != expected:
                raise ValueError('conflicting hashes for the same bound artifact: '+path)
            result[path] = expected
    return result


def put_file(source, directory, name):
    target = directory/name
    shutil.copyfile(source, target)
    return dict(path=target.name, sha256=sha(target))


def put_arrays(directory, name, arrays):
    target = directory/(name+'.npz')
    np.savez_compressed(target, **arrays)
    return dict(path=target.name, sha256=sha(target))


def checked_cache(path, expected_fingerprint=None):
    path = Path(path).resolve()
    record = read(path)
    if record['status'] != 'complete' or (expected_fingerprint is not None and record['fingerprint'] != expected_fingerprint):
        raise ValueError('fit cache identity mismatch')
    files = {str(path.parent/item['path']): item['sha256'] for item in record['files'].values()}
    files = merge_bindings(files, record['imported_files'])
    check_files(files)
    return record, {str(path): sha(path), **files}


def import_v15(spec, source_hashes, upstream, target, legacy, *, local_shape, screen_shape):
    """An explicit same-input cache import, never another scene's fitted art."""
    if spec['scene_id'] not in ('platform', 'desk', 'coast') or not legacy:
        return None
    marker_path = Path(legacy)/'all-fits-frozen.json'
    if not marker_path.exists():
        return None
    marker = read(marker_path)
    if marker.get('status') != 'complete' or not marker.get('all_candidates_fixed_before_any_oracle_scoring'):
        raise ValueError('legacy source fits are not globally complete')
    if any(marker['producers'].get(name) != expected for name, expected in upstream.items()):
        return None
    item = marker['cases'].get(spec['key'])
    if item is None:
        return None
    path = marker_path.parent/item['fit_path']
    if sha(path) != item['fit_sha256']:
        raise ValueError('legacy per-case freeze changed')
    old = read(path)
    if old['source_hashes'] != source_hashes or old['fixture_kwargs'] != spec['fixture_kwargs']:
        return None
    if (old.get('scene_id') != spec['scene_id'] or old.get('condition') != spec['condition']
            or old.get('status') != 'frozen_before_any_target_scoring'
            or old['local_shape'] != list(local_shape) or old['screen_shape'] != list(screen_shape)):
        raise ValueError('legacy scene identity or supplied canvas differs from actual case')
    design = marker_path.parent/marker['suite_design_path']
    if sha(design) != marker['suite_design_sha256']:
        raise ValueError('legacy design changed')
    settings = read(design)
    if digest(settings['pipeline_settings']) != digest(PIPELINE_SETTINGS) or digest(settings['null_settings']) != digest(NULL_SETTINGS):
        return None
    imported = {str(marker_path.resolve()): sha(marker_path), str(path.resolve()): sha(path),
        str(design.resolve()): sha(design), **old['imported_files']}
    for item in old['files'].values():
        imported[str((path.parent/item['path']).resolve())] = item['sha256']
    for name, expected in upstream.items():
        imported[str((marker_path.parent/'producers'/name).resolve())] = expected
    check_files(imported)
    files = {}
    for identity in ('a', 'b'):
        for label, source_label in (('drawing-', 'current-'), ('diagnostics-', 'current-diagnostics-')):
            key = label+identity
            files[key] = put_file(path.parent/old['files'][source_label+identity]['path'], target, key+'.npz')
    calibration = path.parent/'pipeline/calibration.json'
    files['calibration'] = put_file(calibration, target, 'calibration.json')
    return dict(files=files, outside_known=old['outside_known'], imported_files=imported,
        origin='verified_same_scene_v15_cache', pipeline_recomputed=False)


def ensure_fit(spec, case, stream, cache, upstream, legacy, progress):
    sources = {str(k): v for k, v in stream.expected.items()}
    fingerprint = upstream_identity(sources, case.local_shape, case.screen_shape, upstream, scene_id=spec['scene_id'])
    with cache_lock(cache, fingerprint):
        return fit_locked(spec, case, sources, cache, upstream, legacy, progress, fingerprint)


def fit_locked(spec, case, sources, cache, upstream, legacy, progress, fingerprint):
    directory = Path(cache)/fingerprint
    marker = directory/'fit-frozen.json'
    if marker.exists():
        record, _ = checked_cache(marker, fingerprint)
        if (record['source_hashes'] != sources or record['local_shape'] != list(case.local_shape)
                or record['screen_shape'] != list(case.screen_shape) or record['scene_id'] != spec['scene_id']
                or record['condition'] != spec['condition'] or record['upstream_producers'] != upstream
                or digest(record['pipeline_settings']) != digest(PIPELINE_SETTINGS)
                or digest(record['null_settings']) != digest(NULL_SETTINGS)):
            raise ValueError('cache source identities, geometry or numerical policy changed')
        progress(dict(stage='upstream_cache_hit'))
        return marker
    if directory.exists():
        abandoned = directory.with_name(directory.name+'.incomplete-'+uuid.uuid4().hex)
        directory.rename(abandoned)
        progress(dict(stage='preserved_incomplete_cache', directory=str(abandoned)))
    directory.mkdir(parents=True, exist_ok=False)
    record = import_v15(spec, sources, upstream, directory, legacy,
        local_shape=case.local_shape, screen_shape=case.screen_shape)
    if record is None:
        progress(dict(stage='fresh_upstream_fit'))
        fit = fit_scene(source_only(case), directory/'pipeline', scene_id=spec['key'], progress=progress)
        drawings, diagnostics, _ = apply_null_stage(fit, directory/'null', progress=progress)
        files, outside = {}, {}
        for identity in case.drawing_ids:
            files['drawing-'+identity] = put_arrays(directory, 'drawing-'+identity,
                {field: getattr(drawings[identity], field) for field in FIELDS})
            files['diagnostics-'+identity] = put_arrays(directory, 'diagnostics-'+identity,
                {field: value for field, value in diagnostics[identity].items() if isinstance(value, np.ndarray)})
            outside[identity] = bool(drawings[identity].outside_known)
        files['calibration'] = put_file(directory/'pipeline/calibration.json', directory, 'calibration.json')
        imported = {str(path.resolve()): sha(path) for folder in ('pipeline', 'null')
            for path in (directory/folder).rglob('*') if path.is_file()}
        record = dict(files=files, outside_known=outside, imported_files=imported,
            origin='fresh_source_fit', pipeline_recomputed=True)
        del fit, drawings, diagnostics
        gc.collect()
    else:
        progress(dict(stage='verified_v15_cache_import'))
    record.update(status='complete', fingerprint=fingerprint, source_hashes=sources,
        scene_id=spec['scene_id'], condition=spec['condition'], local_shape=list(case.local_shape),
        screen_shape=list(case.screen_shape), upstream_producers=upstream,
        pipeline_settings=PIPELINE_SETTINGS, null_settings=NULL_SETTINGS)
    atomic_json(marker, record)
    checked_cache(marker, fingerprint)
    return marker


def zero_noise_contract(spec, calibration):
    covariance = np.asarray(calibration.get('bgr_covariance'))
    return bool(spec['condition'] == 'clean' and spec['fixture_kwargs']['noise_sigma'] == 0
        and calibration.get('reliable') is True and calibration.get('status') == 'measured_zero_centered_variance'
        and calibration.get('pooled_sigma') == 0 and covariance.shape == (3, 3) and np.all(covariance == 0))


def run_case(spec, out, cache, upstream, legacy, baseline, profile_recovery=False,
             profile_context_design=None):
    from cadence.contextual_composite import fit_contextual_composite
    if profile_context_design is not None and not profile_recovery:
        raise ValueError('profile context study requires profile recovery')
    cv2.setNumThreads(2)
    directory = Path(out)/'cases'/spec['key']
    directory.mkdir(parents=True)
    def progress(row):
        print(json.dumps(dict(case=spec['key'], **row)), flush=True)
    case = make_regression_case(**spec['fixture_kwargs'])
    stream = SceneStream(source_only(case))
    stream.freeze()
    current_path = ensure_fit(spec, case, stream, cache, upstream, legacy, progress)
    current, current_files = checked_cache(current_path)
    baseline_path = Path(baseline['path']) if baseline else current_path
    if baseline and sha(baseline_path) != baseline['sha256']:
        raise ValueError('permanent baseline cache binding changed')
    old, old_files = checked_cache(baseline_path)
    if (old['scene_id'] != spec['scene_id'] or current['scene_id'] != spec['scene_id']
            or old['condition'] != spec['condition'] or current['condition'] != spec['condition']
            or old['source_hashes'] != current['source_hashes'] or old['local_shape'] != current['local_shape']
            or old['screen_shape'] != current['screen_shape'] or old['outside_known'] != current['outside_known']):
        raise ValueError('baseline and current must use identical original inputs and exterior declarations')
    files = {}
    for stage, metadata, path in (('baseline', old, baseline_path), ('current', current, current_path)):
        for identity in case.drawing_ids:
            for prefix, source_prefix in ((stage+'-', 'drawing-'), (stage+'-diagnostics-', 'diagnostics-')):
                name = prefix+identity
                files[name] = put_file(path.parent/metadata['files'][source_prefix+identity]['path'], directory, name+'.npz')
    calibration_path = current_path.parent/current['files']['calibration']['path']
    calibration = read(calibration_path)
    confirmed = zero_noise_contract(spec, calibration)
    provenance = json.dumps(dict(explicit_input_condition=spec['condition'],
        calibration_sha256=sha(calibration_path), calibration_status=calibration['status'],
        confirmed_zero_noise=confirmed), sort_keys=True)
    contexts = {}
    for identity in case.drawing_ids:
        evidence = fit_contextual_composite(stream(identity), case.local_shape,
            zero_noise_confirmed=confirmed, zero_noise_provenance=provenance if confirmed else None,
            minimum_views=SETTINGS['minimum_views'])
        contexts[identity] = evidence.summary()
        files['contextual-'+identity] = put_arrays(directory, 'contextual-'+identity, evidence.to_arrays())
    optional = {}
    if profile_recovery:
        from probes.regression_profile_stage import archive_profile_stage
        files, metadata = archive_profile_stage(directory, files, current_path, spec=spec)
        optional['profile_recovery'] = metadata
        progress(dict(stage='profile_recovery_frozen', reports=metadata['reports']))
    stream.verify()
    imported = merge_bindings(current_files, old_files)
    if profile_context_design is not None:
        from probes.regression_context_stage import archive_context_stage
        context_input = dict(spec, files=files, imported_files=imported,
            source_hashes=current['source_hashes'], outside_known=current['outside_known'],
            local_shape=list(case.local_shape), screen_shape=list(case.screen_shape),
            upstream_cache=dict(current=str(current_path)), **optional)
        files, metadata, imported = archive_context_stage(directory, context_input,
            profile_context_design, source_factory=lambda: stream())
        optional['profile_context'] = metadata
        progress(dict(stage='profile_context_filter_frozen', reports=metadata['reports']))
    check_files(imported)
    atomic_json(directory/'fit-frozen.json', dict(spec, status='frozen_before_any_target_scoring',
        source_hashes=current['source_hashes'], files=files, outside_known=current['outside_known'],
        local_shape=list(case.local_shape), screen_shape=list(case.screen_shape), reports={},
        imported_files=imported, contextual_reports=contexts, contextual_zero_noise_confirmed=confirmed,
        contextual_contract_provenance=provenance, source_only_observation_facade=True,
        all49_fit_inputs=True, heldout_source_ids=[], target_artwork_access_by_fitter=False,
        supplied_context='clean background, front visibility, finite canvas, art IDs and integer geometry',
        baseline_semantics='permanent upstream RGBA baseline; no contextual overlay',
        current_semantics=('current upstream RGBA plus source-context-filtered stored-profile recovery and exact-clean contextual composite support'
            if profile_context_design is not None else
            'current upstream RGBA plus optional stored-profile recovery and exact-clean contextual composite support'
            if profile_recovery else 'current upstream RGBA plus exact-clean contextual composite support'),
        upstream_cache=dict(current=str(current_path), baseline=str(baseline_path),
            fingerprint=current['fingerprint'], origin=current['origin']), **optional))
    progress(dict(stage='case_frozen', contextual_enabled=confirmed))
    return spec['key'], dict(fit_path='cases/'+spec['key']+'/fit-frozen.json',
        fit_sha256=sha(directory/'fit-frozen.json')), dict(path=str(baseline_path), sha256=sha(baseline_path))


def run(args):
    out, cache, baseline_path = args.out.resolve(), args.cache.resolve(), args.baseline.resolve()
    profile_recovery = bool(getattr(args, 'profile_recovery', False))
    context_path = getattr(args, 'profile_context_study', None)
    if context_path is not None and not profile_recovery:
        raise ValueError('--profile-context-study requires --profile-recovery')
    profile_context_design = None
    if context_path is not None:
        from probes.regression_context_stage import study_design
        profile_context_design = study_design(context_path)
    if out.exists():
        raise FileExistsError('every candidate run requires a fresh output directory')
    if args.workers not in (1, 2, 3):
        raise ValueError('one through three case workers required')
    planned = specs()
    validate_pack([row['key'] for row in planned])
    corpus = dict(scenes=SCENE_SPECS, screen_shape=[1080, 1920],
        producers={name: sha(ROOT/name) for name in CORPUS_PRODUCERS})
    corpus_hash = digest(corpus)
    baseline = read(baseline_path) if baseline_path.exists() else None
    if baseline is not None:
        validate_pack(baseline['cases'])
        if baseline['corpus_sha256'] != corpus_hash:
            raise ValueError('standing corpus changed; declare a new baseline pack explicitly')
    out.mkdir(parents=True)
    producers = freeze_producers(out)
    upstream = {name: producers[name] for name in UPSTREAM_PRODUCERS}
    baseline_hash = sha(baseline_path) if baseline is not None else None
    optional_design = {}
    if profile_recovery:
        from probes.regression_profile_stage import POLICY
        optional_design['profile_recovery'] = dict(enabled=True, policy=POLICY)
    if profile_context_design is not None:
        optional_design['profile_context'] = profile_context_design
    atomic_json(out/'suite-design.json', dict(cases=planned, scene_declarations=SCENE_SPECS,
        corpus=corpus, corpus_sha256=corpus_hash, producers=producers, settings=SETTINGS,
        pipeline_settings=PIPELINE_SETTINGS, null_settings=NULL_SETTINGS,
        upstream_producers=upstream, baseline_index=str(baseline_path), baseline_index_sha256=baseline_hash,
        all_scenes_are_regression_cases=True, required_case_count=12,
        cache_policy='exact source/settings/upstream-producer fingerprints; every renderer is reevaluated',
        all_source_observations_are_fit_inputs=True, automatic_real_anime_decomposition=False,
        **optional_design))
    design_hash = sha(out/'suite-design.json')
    complete, baseline_cases = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(run_case, spec, out, cache, upstream, args.import_v15,
            None if baseline is None else baseline['cases'][spec['key']], profile_recovery,
            profile_context_design) for spec in planned]
        try:
            for future in as_completed(futures):
                key, record, base_record = future.result()
                complete[key], baseline_cases[key] = record, base_record
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    validate_pack(complete)
    verify_producers(out, producers)
    if sha(out/'suite-design.json') != design_hash:
        raise ValueError('run settings changed while fitting')
    for row in complete.values():
        if sha(out/row['fit_path']) != row['fit_sha256']:
            raise ValueError('earlier candidate changed before complete-pack freeze')
        path = out/row['fit_path']
        fit = read(path)
        bound = {str(path.parent/item['path']): item['sha256'] for item in fit['files'].values()}
        check_files(merge_bindings(bound, fit['imported_files']))
    if baseline is None:
        if baseline_path.exists():
            raise FileExistsError('another run created the permanent baseline concurrently')
        atomic_json(baseline_path, dict(status='complete', corpus_sha256=corpus_hash,
            corpus=corpus, cases=baseline_cases, baseline_semantics='first frozen upstream RGBA pack'), exclusive=True)
    elif sha(baseline_path) != baseline_hash:
        raise ValueError('permanent baseline index changed during run')
    atomic_json(out/'all-fits-frozen.json', dict(status='complete', cases=complete,
        suite_design_path='suite-design.json', suite_design_sha256=design_hash, producers=producers,
        baseline_index=str(baseline_path), baseline_index_sha256=sha(baseline_path),
        all_candidates_fixed_before_any_oracle_scoring=True, all_expected_scenes_present=True))
    print(json.dumps(dict(stage='all_twelve_cases_frozen', directory=str(out))), flush=True)
    if not args.fit_only:
        from probes.audit_regression import run as audit_run
        audit_run(argparse.Namespace(run=out, out=out/'review', video=True,
            workers=args.workers, reference=args.reference))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=ROOT/'work/regression/fit-cache')
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/regression/baseline-v1.json')
    parser.add_argument('--import-v15', type=Path,
        default=ROOT/'work/decomposition-v15/unchanged-policy-suite-v1')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--fit-only', action='store_true', help='prepare all cases without quality evaluation')
    parser.add_argument('--profile-recovery', action='store_true',
        help='optional source-only recovery of stored continuous profiles; cached fits and baseline stay unchanged')
    parser.add_argument('--profile-context-study', type=Path,
        help='optional frozen six-scene source-context filter; requires --profile-recovery')
    run(parser.parse_args())
