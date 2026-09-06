"""Freeze a native empirical-null-only trial, then optionally export unchanged grain."""
from copy import deepcopy
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import _readonly
from cadence.null_domain_graph import fit_null_domain_graph
from cadence.null_profile_envelope import fit_null_envelopes
from cadence.occupancy_graph import OccupancyConfig
from probes.audit_v12_candidate import verify_pair
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v12_endpoint_preserving_color import PRODUCERS as BASE_PRODUCERS
from probes.probe_v13_null_profile import physical_profiles
from probes.probe_v13_trajectory_metric import verified_bundle
from probes.probe_v8_current_fit_residual import ARRAYS
from probes.probe_v8_full_input_covariance import _hash_file
from probes.resume_v12_candidate_export import run as export_run, source_ids_for_runtime
from probes.v12_frozen_inputs import import_reference, verify_inputs


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS,
    'cadence/null_domain_graph.py', 'eval/test_null_domain_graph.py',
    'cadence/null_profile_envelope.py', 'eval/test_null_profile_envelope.py',
    'probes/probe_v13_null_profile.py', 'probes/probe_v13_trajectory_metric.py',
    'cadence/trajectory_drawing.py', 'probes/resume_v12_candidate_export.py',
    'probes/probe_v14_null_domain.py', 'eval/test_v14_null_domain_probe.py')))


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def check_class(data, record, current, old):
    xy = data['member_canonical_xy']
    if (xy.ndim != 2 or xy.shape[1] != 2 or xy.dtype.kind not in 'iu'
            or len(np.unique(xy, axis=0)) != len(xy) or len(xy) != record['members']
            or data['source_ids'].tolist() != record['source_ids']):
        raise ValueError('exact class members and source order required')
    x, y = xy.T
    height, width = current['alpha'].shape
    if (x < 0).any() or (x >= width).any() or (y < 0).any() or (y >= height).any():
        raise ValueError('canonical member outside frozen canvas')
    for name in ARRAYS:
        if not np.array_equal(data['member_current_'+name], current[name][y, x]):
            raise ValueError('class member differs from current frozen drawing: '+name)
    count = current['observation_count'][y, x]
    if not np.all(count == len(data['source_ids'])) or not current['supported'][y, x].all():
        raise ValueError('member original visible-source support differs')
    if not np.array_equal(data['member_original_images']-data['member_nuisance_predictions'],
                          data['member_corrected_images']):
        raise ValueError('member original/conditioned source RGB differs')
    if data['member_backgrounds'].shape != (len(xy), len(data['source_ids']), 3):
        raise ValueError('complete separate member background trajectories required')
    gain = np.maximum(old['endpoint_sse'][y, x, 0]-old['continuous_sse'][y, x], 0)
    for name, expected in (('gain', gain), ('cap', old['effective_endpoint_allowance'][y, x, 0]),
                           ('energy', old['noise_energy_sum'][y, x]), ('arithmetic', old['arithmetic_allowance'][y, x])):
        if not np.array_equal(data['member_archived_'+name], expected):
            raise ValueError('class member source evidence differs: '+name)
    return x, y, gain


def profile_class(data, record, current, old):
    x, y, archived_gain = check_class(data, record, current, old)
    fitted, report = fit_null_envelopes(data['member_backgrounds'], data['corrected'],
                                       data['groups'], data['precision'])
    if (fitted is not None) != record['profile_eligible']:
        raise ValueError('profile eligibility differs from predeclared extractor settings')
    actual_counts = [int(np.count_nonzero(data['groups'] == side)) for side in (0, 1)]
    if actual_counts != record['group_counts']:
        raise ValueError('frozen profile group counts differ')
    maximum_query_replay_error = 0.
    for index, (background, image) in enumerate(zip(data['member_backgrounds'], data['member_corrected_images'], strict=True)):
        query = physical_profiles(image[None], background, data['precision'])
        expected = [old['endpoint_sse'][y[index], x[index], 0], old['continuous_sse'][y[index], x[index]], archived_gain[index]]
        actual = [query['transparent_cost'][0], query['continuous_cost'][0], query['null_profile_gain'][0]]
        difference = np.abs(np.asarray(actual)-expected)
        if np.any(difference > 1e-8*np.maximum(1, np.abs(expected))):
            raise ValueError('original query RGB does not replay archived physical source costs')
        maximum_query_replay_error = max(maximum_query_replay_error, float(difference.max()))
    report.update(maximum_query_source_cost_replay_error=maximum_query_replay_error,
        archived_query_costs_verified=True, query_residuals_used_as_noise=False)
    return fitted, report, x, y


def freeze(out, controls, candidate, reference):
    out, controls, candidate, reference = (Path(p).resolve() for p in (out, controls, candidate, reference))
    current_metadata, old_metadata, checked = verify_pair(candidate, reference)
    control_metadata, control_bound = verified_bundle(controls)
    if (set(control_metadata['files']) != set(control_metadata['classes'])
            or len(control_metadata['files']) != control_metadata['summary']['classes']
            or sum(row['members'] for row in control_metadata['classes'].values()) != control_metadata['summary']['members']):
        raise ValueError('complete frozen class census required')
    if (Path(control_metadata['candidate_directory']).resolve() != candidate
            or Path(control_metadata['reference_directory']).resolve() != reference
            or source_ids_for_runtime(control_metadata['source_hashes']) != source_ids_for_runtime(current_metadata['grain']['source_hashes'])):
        raise ValueError('null controls were not extracted for this exact current candidate/reference')
    checked.update(control_bound)
    for directory in (candidate, reference):
        checked[str(directory/'all-fits-frozen.json')] = _hash_file(directory/'all-fits-frozen.json')
    out.mkdir(parents=True, exist_ok=False)
    producers = {}
    for name in PRODUCERS:
        path = out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        content = (ROOT/name).read_bytes()
        path.write_bytes(content)
        producers[name] = hashlib.sha256(content).hexdigest()
    write_json(out/'design-frozen.json', dict(producers=producers, imported_files=checked,
        empirical_null_rule='per-member group0 maximum exact physical source-cost gain; group1 never tunes caps',
        minimum_profile_group_paths=128, current_candidate=str(candidate), controls=str(controls),
        protected='state3, exactalpha0, unsupported and noncandidate artwork',
        only_output_change='whole candidate P/alpha to0, attributable to newly admitted null endpoint',
        target_artwork_access=False, original_grain_restoration_unchanged=True))
    design_hash = _hash_file(out/'design-frozen.json')
    latest, original_diag, incoming_diag = {}, {}, {}
    for name in ('clean', 'grain'):
        latest[name], original_diag[name], incoming_diag[name] = {}, {}, {}
        for identity in ('a', 'b'):
            latest[name][identity] = arrays(candidate/name/current_metadata[name]['files'][identity]['path'])
            incoming_diag[name][identity] = arrays(candidate/name/current_metadata[name]['files']['diagnostics-'+identity]['path'])
            original_diag[name][identity] = arrays(reference/name/old_metadata[name]['files']['diagnostics-'+identity]['path'])
    envelopes, profile_files, class_reports = {}, {}, {}
    profile_dir = out/'null-profiles'
    profile_dir.mkdir()
    for identity in ('a', 'b'):
        shape = latest['grain'][identity]['alpha'].shape
        envelopes[identity] = dict(caps=np.zeros(shape), available=np.zeros(shape, bool),
            candidates=np.zeros(shape, bool), validation_max=np.zeros(shape), validation_exceed=np.zeros(shape, np.int32))
    for key, row in control_metadata['files'].items():
        record = control_metadata['classes'][key]
        identity = record['identity']
        data = arrays(controls/row['path'])
        original_precision = old_metadata['grain']['drawings'][identity]['drawing']['covariance_metric']['precision']
        if not np.array_equal(data['precision'], original_precision):
            raise ValueError('control class changed original source channel precision')
        fitted, report, x, y = profile_class(data, record, latest['grain'][identity], original_diag['grain'][identity])
        field = envelopes[identity]
        if field['candidates'][y, x].any():
            raise ValueError('census class members overlap')
        field['candidates'][y, x] = True
        class_reports[key] = dict(report, identity=identity, class_key_sha256=record['class_key_sha256'])
        if fitted is not None:
            field['caps'][y, x], field['available'][y, x] = fitted['caps'], True
            field['validation_max'][y, x] = fitted['validation_gain_max']
            field['validation_exceed'][y, x] = fitted['validation_above_training_max']
            path = profile_dir/('class-'+key+'.npz')
            np.savez_compressed(path, member_canonical_xy=data['member_canonical_xy'], **fitted)
            profile_files[key] = dict(path=str(path.relative_to(out)), sha256=_hash_file(path))
        print(json.dumps(dict(stage='member_specific_null_profiles', class_id=key,
            status=report['status'], members=len(x))), flush=True)
    if (sum(int(field['candidates'].sum()) for field in envelopes.values()) != control_metadata['summary']['members']
            or sum(int(field['available'].sum()) for field in envelopes.values()) != control_metadata['summary']['profile_eligible_members']):
        raise ValueError('profile fields did not preserve the entire frozen census and eligibility')
    write_json(profile_dir/'report.json', dict(classes=class_reports, files=profile_files,
        controls_directory=str(controls), source_only=True, original_metric_unchanged=True))
    profile_bindings = {str(out/row['path']): row['sha256'] for row in profile_files.values()}
    profile_bindings[str(profile_dir/'report.json')] = _hash_file(profile_dir/'report.json')
    profile_bindings[str(out/'design-frozen.json')] = design_hash
    cases = {}
    for name in ('clean', 'grain'):
        inputs = import_reference(reference/name)
        directory = out/name
        directory.mkdir()
        files, reports = {}, {}
        for identity in ('a', 'b'):
            source_report = deepcopy(current_metadata[name]['drawings'][identity]['drawing'])
            incoming = replace(inputs.baseline[identity], report=source_report,
                **{field: _readonly(latest[name][identity][field]) for field in ARRAYS})
            state = incoming_diag[name][identity]['state']
            if name == 'clean':
                drawing, output_state = incoming, state
                trial_report = dict(status='unchanged_clean_bypass', changed_pixels=0,
                    newly_admitted_null_pixels=0, original_noise_zero=True)
                extra = {'changed': np.zeros(state.shape, bool)}
            else:
                field = envelopes[identity]
                config = OccupancyConfig(**old_metadata[name]['drawings'][identity]['report']['config'])
                result = fit_null_domain_graph(incoming, state, original_diag[name][identity], field['caps'],
                    field['available'], field['candidates'], config=config)
                drawing, output_state, trial_report, extra = result.drawing, result.state, result.report, result.diagnostics
                extra = dict(extra, validation_null_gain_max=field['validation_max'],
                             validation_paths_above_training_max=field['validation_exceed'])
            diagnostics = dict(incoming_diag[name][identity])
            diagnostics.update({'null_domain_'+key: value for key, value in extra.items()})
            diagnostics['state'] = output_state
            for prefix, content in (('', {key: getattr(drawing, key) for key in ARRAYS}), ('diagnostics-', diagnostics)):
                path = directory/(prefix+identity+'.npz')
                np.savez_compressed(path, **content)
                files[prefix+identity] = dict(path=path.name, sha256=_hash_file(path))
            report = deepcopy(current_metadata[name]['drawings'][identity]['report'])
            report['null_domain_graph'] = trial_report
            reports[identity] = dict(report=report, drawing=drawing.report,
                accepted_pixels=trial_report['changed_pixels'], changed_pixels=trial_report['changed_pixels'])
            print(json.dumps(dict(stage='native_null_domain_fit', case=name, identity=identity,
                changed=trial_report['changed_pixels'], new_null_domains=trial_report['newly_admitted_null_pixels'])), flush=True)
        imports = dict(checked, **inputs.imported_files, **profile_bindings)
        frozen = dict(status='frozen_before_any_target_scoring', files=files, drawings=reports,
            imported_files=imports, imported_conditioned_directory=str(inputs.conditioned_directory),
            imported_reference_directory=str(reference/name), imported_current_directory=str(candidate/name),
            source_hashes=current_metadata[name]['source_hashes'], supplied_context=current_metadata[name]['supplied_context'],
            all49_fit_inputs=True, heldout_source_ids=[], geometry_and_grain_unchanged=True,
            only_output_change='empirical-null-domain-caused P/alpha to zero', artifact_free_claimed=False)
        write_json(directory/'fit-frozen.json', frozen)
        cases[name] = dict(fit_sha256=_hash_file(directory/'fit-frozen.json'))
        verify_inputs(inputs)
    for path, expected in dict(checked, **profile_bindings).items():
        if _hash_file(path) != expected:
            raise ValueError('original evidence or profile output changed during fit')
    for name, expected in producers.items():
        if _hash_file(ROOT/name) != expected or _hash_file(out/'producers'/name) != expected:
            raise ValueError('null-domain producer changed during fit')
    write_json(out/'all-fits-frozen.json', dict(producers=producers, cases=cases,
        all_candidates_fixed_before_any_oracle_scoring=True, design_sha256=design_hash))
    print(json.dumps(dict(stage='all_null_domain_candidates_frozen')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--controls', type=Path, default=ROOT/'work/decomposition-v14/class-null-controls-v1')
    parser.add_argument('--candidate', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    freeze(args.out, args.controls, args.candidate, args.reference)
    if args.video:
        export_run(args.out, args.reference, video=True, label='EMPIRICAL NULL-DOMAIN TRIAL')
