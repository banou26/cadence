"""Opt-in source-context filter after raw profile recovery, before fit freeze.

Only stored raw-profile choices can survive. Failed choices restore the exact
incoming coefficients and state. Local holdout fits are diagnostics, never new
rendered coefficients or a cross-validation claim about the spatial pipeline.
"""
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np

from probes import regression_profile_stage as profile


POLICY = dict(schema='exact_context_profile_filter_v1', configurable_parameters=False,
    predicate='all_contexts_informative AND all_contexts_prefer_profile',
    source_context='exact numeric original background BGR equality',
    preference='each whole-context held SSE favors physical over matched opaque beyond arithmetic allowance',
    emitted_coefficients='existing raw profile or byte-exact incoming coefficient and state',
    target_access=False, cache_modified=False, nuisance_refitted_per_fold=False,
    full_pipeline_cross_validation=False, acceptance_certificate=False)
PRODUCERS = {'probes/regression_context_stage.py', 'probes/source_context_diagnostic.py',
    'probes/diagnose_profile_contexts.py', 'eval/test_regression_context_stage.py',
    'eval/test_source_context_diagnostic.py', 'eval/test_v18_context_controls.py',
    'eval/test_paired_prediction_control.py'}
GRAIN_CASES = {s+'-grain' for s in ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')}
SEQUENCE_FIELDS = {'canonical_xy', 'drawing_id', 'source_ids', 'precision', 'background',
    'original', 'corrected', 'visible', 'conditioning_available', 'archived_count',
    'archived_profile_alpha', 'archived_profile_premultiplied'}


def study_design(path):
    """Bind one complete six-grain-case diagnostic before any candidate case."""
    path = Path(path).resolve()
    if path.is_dir():
        path = path/'report.json'
    report = profile.read(path)
    if (report.get('status') != 'complete' or set(report.get('cases', {})) != GRAIN_CASES
            or report.get('query_truth_access') is not False
            or report.get('candidate_arrays_changed') is not False
            or report.get('original_source_hashes_verified') != 294):
        raise ValueError('complete six-grain source-only context study required')
    for name in ('source_context_diagnostic.py', 'diagnose_profile_contexts.py'):
        producer = Path(__file__).resolve().parent/name
        if report.get('bound_files', {}).get(str(producer)) != profile.sha(producer):
            raise ValueError('context study diagnostic producer differs from current policy')
    for key, item in report['cases'].items():
        case_path = profile._inside(path.parent, item['path'])
        profile._check(case_path, item['sha256'])
        case = profile.read(case_path)
        if (case.get('status') != 'complete' or case.get('case') != key
                or case.get('condition') != 'grain' or case.get('scene_id') != key[:-6]
                or set(case.get('source_hashes', {})) != {str(i) for i in range(49)}
                or len(case.get('local_shape', [])) != 2 or len(case.get('screen_shape', [])) != 2
                or case.get('query_truth_access') is not False or case.get('candidate_arrays_changed') is not False
                or set(case.get('input_bindings', {})) != {'a', 'b'}):
            raise ValueError('each context study case requires full source and shape metadata')
    return dict(enabled=True, policy=deepcopy(POLICY), study_path=str(path), study_sha256=profile.sha(path))


def _study(design):
    if (not isinstance(design, dict) or set(design) != {'enabled', 'policy', 'study_path', 'study_sha256'}
            or design != study_design(design['study_path'])):
        raise ValueError('frozen context study or policy changed')
    return Path(design['study_path']), profile.read(design['study_path'])


def raw_profile_fit(fit):
    """Alias immutable raw outputs for the unchanged V17 replay adapter."""
    if 'profile_context' not in fit:
        return fit
    value = deepcopy(fit)
    for identity in ('a', 'b'):
        for prefix in ('current-', 'current-diagnostics-'):
            value['files'][prefix+identity] = deepcopy(fit['files']['context-raw-'+prefix+identity])
    return value


def _load(directory, files, name):
    item = files[name]
    path = profile._inside(directory, item['path'])
    profile._check(path, item['sha256'])
    return profile._arrays(path)


def _same_arrays(first, second, message):
    if set(first) != set(second) or any(not profile._equal(first[k], second[k]) for k in first):
        raise ValueError(message)


def _case_binding(design, fit):
    top_path, top = _study(design)
    item = top['cases'][fit['key']]
    path = profile._inside(top_path.parent, item['path'])
    profile._check(path, item['sha256'])
    report = profile.read(path)
    if (report.get('status') != 'complete' or report.get('case') != fit['key']
            or report.get('scene_id') != fit['scene_id'] or report.get('condition') != fit['condition']
            or report.get('source_hashes') != fit['source_hashes']
            or report.get('local_shape') != fit['local_shape'] or report.get('screen_shape') != fit['screen_shape']
            or report.get('query_truth_access') is not False
            or report.get('candidate_arrays_changed') is not False
            or set(report.get('input_bindings', {})) != {'a', 'b'}):
        raise ValueError('context study source, scene or geometry differs')
    return path, report


def _verify_selected(directory, fit, metadata, identity):
    files = fit['files']
    names = fit['profile_recovery']['inputs'][identity]
    raw = _load(directory, files, 'context-raw-current-'+identity)
    diagnostic = _load(directory, files, 'context-raw-current-diagnostics-'+identity)
    incoming = _load(directory, files, names['current'])
    independent = _load(directory, files, names['independent'])
    selected = _load(directory, files, 'profile-result-'+identity)['selected']
    if selected.dtype != bool or selected.shape != raw['alpha'].shape:
        raise ValueError('raw profile boolean selection required')
    if metadata['zero_noise_confirmed']:
        if selected.any():
            raise ValueError('confirmed clean profile stage must select no texels')
        return raw, diagnostic, incoming, selected, None
    binding = metadata['input_bindings'][identity]
    roles = {'selected': 'profile-result-'+identity, 'raw_current': 'context-raw-current-'+identity,
        'raw_current_diagnostics': 'context-raw-current-diagnostics-'+identity,
        'incoming': names['current'], 'incoming_diagnostics': names['current_diagnostics'],
        'independent': names['independent']}
    if set(binding['files']) != set(roles):
        raise ValueError('complete raw, incoming and independent source bindings required')
    for role, key in roles.items():
        item = binding['files'][role]
        profile._check(item['path'], item['sha256'])
        _same_arrays(profile._arrays(item['path']), _load(directory, files, key),
                     'context study differs from actual raw profile input: '+role)
    mask = binding['selected_mask']
    import hashlib
    if mask != dict(dtype=str(selected.dtype), shape=list(selected.shape),
                    sha256=hashlib.sha256(selected.tobytes()).hexdigest()):
        raise ValueError('context study selection changed')
    sequences = _load(directory, files, 'context-source-sequences-'+identity)
    y, x = np.nonzero(selected)
    expected = dict(canonical_xy=np.column_stack((x, y)), drawing_id=np.asarray(identity),
        source_ids=np.arange(49, dtype=np.int64), precision=np.asarray(fit['profile_recovery']['precision'][identity]),
        archived_count=raw['observation_count'][selected], archived_profile_alpha=independent['alpha'][selected],
        archived_profile_premultiplied=independent['premultiplied'][selected])
    if set(sequences) != SEQUENCE_FIELDS or any(not profile._equal(sequences[k], v) for k, v in expected.items()):
        raise ValueError('context sequence profile, count, precision or coordinate binding differs')
    if (sequences['visible'].shape != (len(x), 49) or sequences['visible'].dtype != bool
            or sequences['conditioning_available'].shape != (len(x), 49)
            or sequences['conditioning_available'].dtype != bool
            or any(sequences[k].shape != (len(x), 49, 3) or sequences[k].dtype != np.float64
                   for k in ('background', 'original', 'corrected'))
            or not np.array_equal(sequences['visible'].sum(axis=1), expected['archived_count'])):
        raise ValueError('context sequence observation dimensions or source counts differ')
    return raw, diagnostic, incoming, selected, sequences


def verify_sequence_sources(fit, sequences, source_factory):
    """Replay selected original B/I, visibility and conditioning without target APIs."""
    if not callable(source_factory):
        raise ValueError('original source-only observation factory required')
    from probes.diagnose_profile_contexts import _mapping
    from probes.v15_scene_pipeline import observation_hash
    profile_meta = fit['profile_recovery']
    pipeline_path = Path(profile_meta['pipeline_path'])
    pipeline = profile.read(pipeline_path)
    def pipeline_file(name):
        item = pipeline['files'][name]
        path = pipeline_path.parent/item['path']
        profile._check(path, item['sha256'])
        if fit['imported_files'].get(str(path.resolve())) != item['sha256']:
            raise ValueError('context grain model must be bound by source cache')
        return path
    helper = fit['profile_context']['mapping_helper']
    profile._check(helper['path'], helper['sha256'])
    mapping_bindings = {}
    mapped = _mapping(mapping_bindings)
    if mapping_bindings != {helper['path']: helper['sha256']}:
        raise ValueError('context mapping helper differs from source study')
    model = pipeline_file('grain-model')
    report = profile.read(pipeline_file('grain-model-report'))
    prediction, pattern, available = (mapped(model, key) for key in
        ('predictions', 'pattern_ids', 'available_by_pattern'))
    time_index = {int(sid): index for index, sid in enumerate(report['source_ids'])}
    if set(time_index) != set(range(49)):
        raise ValueError('all49 grain-model source IDs required')
    expected = {identity: {name: np.zeros_like(values[name]) for name in
        ('background', 'original', 'corrected', 'visible', 'conditioning_available')}
        for identity, values in sequences.items()}
    seen = []
    for observation in source_factory():
        sid = observation.source_id
        if sid != len(seen) or sid not in range(49) or observation_hash(observation) != fit['source_hashes'][str(sid)]:
            raise ValueError('context original source fingerprint or chronological ID differs')
        seen.append(sid)
        identity = observation.drawing_id
        if identity not in sequences:
            raise ValueError('context source drawing identity differs')
        matrix = observation.local_to_screen
        if (not np.array_equal(matrix[:2, :2], np.eye(2)) or not np.array_equal(matrix[2], [0, 0, 1])
                or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
            raise ValueError('context original source registration must be integer translation')
        xy = sequences[identity]['canonical_xy']+matrix[:2, 2].astype(np.int64)
        sx, sy = xy.T
        h, w = observation.image.shape[:2]
        if [h, w] != fit['screen_shape']:
            raise ValueError('context original source screen shape differs')
        valid = (sx >= 0) & (sy >= 0) & (sx < w) & (sy < h)
        rows = np.flatnonzero(valid)
        rows = rows[observation.unoccluded[sy[rows], sx[rows]]]
        px, py, t = sx[rows], sy[rows], time_index[sid]
        value = expected[identity]
        value['visible'][rows, sid] = True
        value['background'][rows, sid] = observation.background[py, px]
        value['original'][rows, sid] = observation.image[py, px]
        value['corrected'][rows, sid] = (value['original'][rows, sid]
            -prediction[t, py, px].astype(np.float64))
        value['conditioning_available'][rows, sid] = available[pattern[py, px], t]
    if seen != list(range(49)):
        raise ValueError('all49 original sources required for context sequence replay')
    for identity, values in expected.items():
        if any(not profile._equal(value, sequences[identity][key]) for key, value in values.items()):
            raise ValueError('context sequence B/I/visibility/conditioning differs from actual original sources')
    return dict(original_sources_verified=49, selected_original_and_conditioned_sequences_byte_exact=True)


def _execute(directory, fit, *, source_factory):
    from probes.source_context_diagnostic import analyze_source_contexts
    metadata = fit['profile_context']
    inputs = {i: _verify_selected(directory, fit, metadata, i) for i in ('a', 'b')}
    source_report = (dict(original_sources_verified=0, confirmed_clean_no_selection=True)
        if metadata['zero_noise_confirmed'] else verify_sequence_sources(fit,
            {i: row[4] for i, row in inputs.items()}, source_factory))
    output, summaries = {}, {}
    for identity, (raw, diagnostic, incoming, selected, sequences) in inputs.items():
        keep = np.zeros(selected.shape, bool)
        if sequences is not None:
            evidence = analyze_source_contexts(sequences['background'], sequences['corrected'],
                sequences['visible'], sequences['precision'], source_ids=sequences['source_ids'])
            flags = {name: np.asarray([row[name] for row in evidence['points']], bool)
                for name in ('all_contexts_informative', 'all_contexts_prefer_profile')}
            decisions = dict(canonical_xy=sequences['canonical_xy'], **flags)
            _same_arrays(decisions, _load(directory, fit['files'], 'context-decisions-'+identity),
                         'context holdout decision replay differs')
            keep[selected] = flags['all_contexts_informative'] & flags['all_contexts_prefer_profile']
        rejected = selected & ~keep
        result = {k: v.copy() for k, v in raw.items()}
        for key in ('premultiplied', 'alpha'):
            result[key][rejected] = incoming[key][rejected]
        state = diagnostic['state'].copy()
        original_state = _load(directory, fit['files'],
            fit['profile_recovery']['inputs'][identity]['current_diagnostics'])['state']
        state[rejected] = original_state[rejected]
        final_diagnostics = dict(diagnostic, state=state, profile_context__selected_raw=selected,
            profile_context__retained=keep, profile_context__rejected=rejected)
        output[identity] = result, final_diagnostics
        summaries[identity] = dict(raw_selected=int(selected.sum()), retained=int(keep.sum()),
            restored_incoming=int(rejected.sum()), support_count_information_preserved=True,
            clean_no_selection=metadata['zero_noise_confirmed'])
    return output, dict(drawings=summaries, **source_report)


def archive_context_stage(directory, fit, design, *, source_factory):
    """Preserve raw V17, copy source study evidence, then emit filtered current files."""
    directory = Path(directory).resolve()
    fit = deepcopy(fit)
    if 'profile_recovery' not in fit:
        raise ValueError('context filtering requires optional raw profile recovery')
    top_path, top = _study(design)
    files, imported = fit['files'], dict(fit['imported_files'])
    imported[str(top_path)] = design['study_sha256']
    metadata = dict(design=deepcopy(design), zero_noise_confirmed=fit['profile_recovery']['zero_noise_confirmed'],
        input_bindings={}, reports={}, current_diagnostics_semantics=
        'state and profile_context__ fields describe FINAL context filter; profile_recovery__ fields and profile reports describe RAW pre-filter stage')
    for identity in ('a', 'b'):
        for prefix in ('current-', 'current-diagnostics-'):
            name = 'context-raw-'+prefix+identity
            item = files[prefix+identity]
            source = profile._inside(directory, item['path'])
            profile._check(source, item['sha256'])
            shutil.copyfile(source, directory/(name+'.npz'))
            files[name] = dict(path=name+'.npz', sha256=item['sha256'])
    if metadata['zero_noise_confirmed']:
        if fit['condition'] != 'clean':
            raise ValueError('grain case cannot bypass context evidence')
        metadata['case_report'] = None
    else:
        case_path, case = _case_binding(design, fit)
        imported[str(case_path)] = profile.sha(case_path)
        metadata['case_report'] = dict(path=str(case_path), sha256=profile.sha(case_path))
        metadata['input_bindings'] = deepcopy(case['input_bindings'])
        mapping_path = Path(__file__).resolve().parents[1]/'work/decomposition-v15/source-preservation-audit/audit.py'
        helper = dict(path=str(mapping_path), sha256=top['bound_files'][str(mapping_path)])
        profile._check(helper['path'], helper['sha256'])
        metadata['mapping_helper'] = helper
        imported[helper['path']] = helper['sha256']
        for identity in ('a', 'b'):
            for item in case['input_bindings'][identity]['files'].values():
                imported[str(Path(item['path']).resolve())] = item['sha256']
            for label, item in (('source-sequences', dict(path=identity+'-source-sequences.npz',
                    sha256=case['source_arrays'][identity+'-source-sequences.npz'])),
                    ('decisions', case['decisions'][identity])):
                source = profile._inside(case_path.parent, item['path'])
                profile._check(source, item['sha256'])
                imported[str(source)] = item['sha256']
                name = 'context-'+label+'-'+identity
                shutil.copyfile(source, directory/(name+'.npz'))
                files[name] = dict(path=name+'.npz', sha256=item['sha256'])
    fit.update(profile_context=metadata, imported_files=imported)
    output, report = _execute(directory, fit, source_factory=source_factory)
    metadata['reports'] = report
    for identity, (drawing, diagnostic) in output.items():
        files['current-'+identity] = profile._save_arrays(directory, 'current-'+identity, drawing)
        files['current-diagnostics-'+identity] = profile._save_arrays(directory, 'current-diagnostics-'+identity, diagnostic)
    return files, metadata, imported


def verify_context_bindings(directory, fit, *, design=None):
    """Check source-study identity and raw-stage role bindings before replay."""
    metadata = fit.get('profile_context')
    if metadata is None:
        return False
    if 'profile_recovery' not in fit or (design is not None and metadata['design'] != design):
        raise ValueError('context filter must share one global study and raw profile policy')
    top_path, _ = _study(metadata['design'])
    if fit['imported_files'].get(str(top_path)) != metadata['design']['study_sha256']:
        raise ValueError('context study missing from immutable fit bindings')
    profile.verify_profile_bindings(directory, raw_profile_fit(fit))
    if metadata['zero_noise_confirmed'] is not fit['profile_recovery']['zero_noise_confirmed']:
        raise ValueError('context clean bypass differs from verified source calibration')
    if metadata['zero_noise_confirmed']:
        if metadata['input_bindings'] or metadata['case_report'] is not None:
            raise ValueError('clean context bypass must have no selected study inputs')
    else:
        case_path, case = _case_binding(metadata['design'], fit)
        expected = dict(path=str(case_path), sha256=profile.sha(case_path))
        if metadata['case_report'] != expected or metadata['input_bindings'] != case['input_bindings']:
            raise ValueError('context study case or input role binding differs')
        if fit['imported_files'].get(str(case_path)) != expected['sha256']:
            raise ValueError('context case report missing from immutable bindings')
        _, top = _study(metadata['design'])
        helper_path = str(Path(__file__).resolve().parents[1]/'work/decomposition-v15/source-preservation-audit/audit.py')
        helper = dict(path=helper_path, sha256=top['bound_files'][helper_path])
        if (metadata.get('mapping_helper') != helper
                or fit['imported_files'].get(helper_path) != helper['sha256']):
            raise ValueError('context mapping helper missing from immutable bindings')
        profile._check(helper_path, helper['sha256'])
        for identity in ('a', 'b'):
            for item in case['input_bindings'][identity]['files'].values():
                if fit['imported_files'].get(str(Path(item['path']).resolve())) != item['sha256']:
                    raise ValueError('context input origin missing from immutable bindings')
                profile._check(item['path'], item['sha256'])
            for label, item in (('source-sequences', dict(path=identity+'-source-sequences.npz',
                    sha256=case['source_arrays'][identity+'-source-sequences.npz'])),
                    ('decisions', case['decisions'][identity])):
                key = 'context-'+label+'-'+identity
                if fit['files'][key]['sha256'] != item['sha256']:
                    raise ValueError('archived context evidence differs from frozen study')
                source = profile._inside(case_path.parent, item['path'])
                profile._check(source, item['sha256'])
                if fit['imported_files'].get(str(source)) != item['sha256']:
                    raise ValueError('context source evidence missing from immutable bindings')
    return True


def replay_context_stage(directory, fit, *, source_factory):
    """Replay raw V17 and final source-only filter before any query artwork access."""
    if not verify_context_bindings(directory, fit):
        return None
    raw_replay = profile.replay_profile_stage(directory, raw_profile_fit(fit))
    output, report = _execute(directory, fit, source_factory=source_factory)
    for identity, (drawing, diagnostic) in output.items():
        for key, expected in (('current-'+identity, drawing), ('current-diagnostics-'+identity, diagnostic)):
            _same_arrays(_load(directory, fit['files'], key), expected,
                         'final context filter replay arrays differ: '+key)
    if profile._canonical(report) != profile._canonical(fit['profile_context']['reports']):
        raise ValueError('context filter replay report differs')
    return dict(replayed=True, raw_profile_replay=raw_replay,
        final_arrays_and_diagnostics_byte_exact=True, performed_before_oracle_scoring=True, **report)
