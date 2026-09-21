"""Freeze both source-only mean policies on all12 cases before native rendering."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import time

from probes.accepted_identity_stream import iter_accepted_identity
from probes.accepted_opaque_stream import iter_accepted_opaque
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_regression import REGRESSION_POLICY
from probes.opaque_trial_inputs import prepare_trial_case
from probes.paired_mean_audit import audit_paired_mean_case, completion_failures
from probes.paired_mean_sources import load_tables
from probes.paired_mean_trial_stage import (SavedMembershipCandidate, collect_membership,
    decision_receipt, query_inputs)
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/paired_mean_trial_protocol.md'
NEW_PRODUCERS = {
    'probes/run_paired_mean_trial.py', 'eval/test_paired_mean_trial.py', PROTOCOL,
    'probes/paired_mean_trial_stage.py', 'eval/test_paired_mean_trial_stage.py',
    'probes/paired_mean_trial_stage_protocol.md',
    'probes/paired_mean_trial_inputs.py', 'eval/test_paired_mean_trial_inputs.py',
    'probes/paired_mean_trial_inputs_protocol.md',
    'probes/paired_mean_membership.py', 'eval/test_paired_mean_membership.py',
    'probes/paired_mean_membership_protocol.md',
    'probes/paired_mean_decisions.py', 'eval/test_paired_mean_decisions.py',
    'probes/paired_mean_decisions_protocol.md',
    'probes/paired_mean_audit.py', 'eval/test_paired_mean_audit.py',
    'probes/paired_mean_audit_protocol.md',
    'probes/paired_mean_sources.py', 'eval/test_paired_mean_sources.py',
    'probes/paired_mean_sources_protocol.md',
    'probes/accepted_identity_stream.py', 'eval/test_accepted_identity_stream.py',
    'probes/accepted_identity_stream_protocol.md',
    'cadence/fable_grain_overlay.py', 'eval/test_fable_grain_overlay.py',
}
POLICIES = ('conservative', 'permissive')
POLICY = dict(schema='all12_paired_mean_unknown_grain_trial_v1', reference='accepted V26',
    estimator='unchanged Q_mean + (I_held - H_mean), one clip/cast, no second residual',
    threshold_policy='both retrospective source-calibration thresholds frozen before any target',
    all12_original_evidence_independently_replayed=True,
    both_policies_all12_pixel_memberships_before_any_target=True,
    native_selection_uses_saved_source_membership_only=True,
    accepted_supported_rgb_unchanged=True, all_original_anchors_unchanged=True,
    clean_cases_unchanged=True, canonical_coefficients_unchanged=True,
    accepted_v26_has_no_grain_intermediate_support_additions=True,
    all72_exports_per_policy_even_on_quality_failure=True,
    grain_nonzero_errors_reported_not_called_exact=True,
    automatic_real_anime_decomposition=False, artifact_free_guarantee=False)
MAX_MEMORY = 16 << 30
MAX_OUTPUT = 1 << 40


def resource_plan(inputs):
    """Uncompressed conservative planning bound, not a measured memory claim."""
    validate_pack(inputs['cases'])
    cases = {}
    for key, row in inputs['cases'].items():
        h, w = row[7]['screen_shape']; lh, lw = row[7]['local_shape']
        if (any(type(value) is not int or value < 1 for value in (h, w, lh, lw))
                or max(h*w, lh*lw) > 4_194_304):
            raise ValueError('bounded native/local dimensions required')
        groups = len(inputs['populations'][key][1]['groups'])
        raw = 49*lh*lw*26+49*24
        peak = 4*raw+h*w*2048+lh*lw*512+groups*8192+(2 << 30)
        # Complete two-policy membership arrays/JSON, maps and all RGB videos;
        # no assumed compression benefit. Source tables are existing inputs.
        disk = 2*(121*h*w*128+groups*8192+(512 << 20))
        cases[key] = dict(peak_planning_bytes=peak, output_planning_bytes=disk)
    return dict(workers=1, cases=cases, peak_planning_bytes=max(v['peak_planning_bytes'] for v in cases.values()),
        output_planning_bytes=sum(v['output_planning_bytes'] for v in cases.values())+(4 << 30),
        maximum_memory_bytes=MAX_MEMORY, maximum_output_bytes=MAX_OUTPUT,
        private_mean_copies_and_codec_memory_included=True)


def source_preflight(inputs, key, output):
    """Both policies, same prepared originals, no accepted target iterator."""
    import cv2
    cv2.setNumThreads(1)
    case, prepared, _proposals, opaque_bindings = prepare_trial_case(
        inputs['cases'][key], inputs['opaque_cases'][key])
    means, mean_bindings = load_tables(prepared, inputs['source_cases'][key])
    bound = merge_bindings(inputs['bindings'], opaque_bindings, mean_bindings)
    provider = query_inputs(case)
    reports = {}
    for name in POLICIES:
        directory = Path(output)/name
        directory.mkdir(parents=True, exist_ok=False)
        decisions, decision_item = decision_receipt(prepared, inputs['populations'][key][1],
            inputs['validations'][key], inputs['policies'][name]['threshold'],
            directory/'decisions.json', bound)
        reports[name] = collect_membership(prepared, means, provider,
            population=inputs['populations'][key], v26_reference=inputs['references']['v26'][key],
            bindings=bound, decisions=decisions, decision_item=decision_item,
            output=directory/'membership')
        print(key, name, 'all121 source-only pixel memberships frozen', flush=True)
    verify_files(bound)
    return reports


def verify_membership_item(item, key, name, threshold, directory):
    """Authenticate actual disk receipts, not only a worker's in-memory return."""
    expected = Path(directory).resolve()/name/'membership/report.json'
    report = item['report']
    if (item['path'] != str(expected) or item['sha256'] != sha(expected) or read(expected) != report
            or report['status'] != 'complete_paired_mean_membership_archive' or report['key'] != key
            or report['native_target_access'] is not False
            or [r['output_index'] for r in report['frames']] != list(range(121))
            or report['membership']['status'] != 'complete_source_context_membership_join'
            or report['membership']['frames'] != 121
            or report['membership']['original_fingerprints_verified'] != 49):
        raise ValueError('complete matching disk-bound source membership required')
    decision = report['decisions']
    decision_path = expected.parent.parent/'decisions.json'
    if (decision['path'] != str(decision_path) or decision['sha256'] != sha(decision_path)
            or read(decision_path) != decision['report'] or decision['report']['key'] != key
            or decision['report']['status'] != 'complete_fixed_source_decisions'
            or decision['report']['native_target_access'] is not False
            or decision['report']['detail']['threshold'] != threshold
            or set(decision['report']['decisions']) != {str(i) for i in range(121)}):
        raise ValueError('fixed calibrated decision receipt differs')
    outputs = {}
    for index, row in enumerate(report['frames']):
        path = expected.parent/f'{index:05d}.json'
        array_path = expected.parent/f'{index:05d}.npz'
        if row['path'] != path.name or row['sha256'] != sha(path):
            raise ValueError('all121 ordered membership detail receipts required')
        detail = read(path)
        if (detail['output_index'] != index or detail['archive']['path'] != array_path.name
                or detail['selected_occurrences'] != row['selected_occurrences']):
            raise ValueError('source membership frame or selected mass differs')
        outputs = merge_bindings(outputs, {str(path): row['sha256'],
            str(array_path): detail['archive']['sha256']})
    if outputs != report['output_bindings']:
        raise ValueError('complete membership output graph differs')
    bound = merge_bindings(report['input_bindings'], outputs,
        {str(expected): item['sha256'], str(decision_path): decision['sha256']})
    verify_files(bound)
    return bound


def audit_case(inputs, key, name, item, output, bindings):
    import cv2
    cv2.setNumThreads(1)
    case, prepared, proposals, opaque_bindings = prepare_trial_case(
        inputs['cases'][key], inputs['opaque_cases'][key])
    means, mean_bindings = load_tables(prepared, inputs['source_cases'][key])
    decisions = {int(i): frozenset(tuple(key) for key in rows)
        for i, rows in item['report']['decisions']['report']['decisions'].items()}
    callback = SavedMembershipCandidate(means, decisions, item, bindings=bindings)
    references = {stage: entries[key] for stage, entries in inputs['references'].items()}
    older = iter_accepted_opaque(prepared, case.truth,
        {stage: row for stage, row in references.items() if stage not in ('v25', 'v26')},
        reference_bindings=inputs['reference_bindings'], proposals=proposals,
        opaque_bindings=opaque_bindings, v25_reference=references['v25'])
    frames = iter_accepted_identity(prepared, older, v26_reference=references['v26'],
        reference_bindings=inputs['reference_bindings'])
    report = audit_paired_mean_case(prepared, frames, callback, means, decisions, output,
        key=key, corpus_sha256=inputs['corpus_sha256'],
        policy=dict(POLICY, policy_name=name, threshold=inputs['policies'][name]['threshold']), video=True)
    completion = callback.finish()
    atomic_json(Path(output)/'membership-replay.json', completion, exclusive=True)
    verify_files(merge_bindings(opaque_bindings, mean_bindings))
    print(key, name, 'native complete; added=', report['added_pixel_occurrences'],
        'nonzero=', report['added_nonzero_error'], 'bad=', report['added_bad'], flush=True)
    return report


def run(args, *, input_loader=None, preflight=None, auditor=None):
    started = time.monotonic()
    output = Path(args.out).resolve()
    pins_path = Path(args.pins).resolve()
    if output.exists():
        raise ValueError('fresh two-policy native trial output required')
    pin_digest = sha(pins_path)
    if input_loader is None:
        from probes.paired_mean_trial_inputs import load_trial_inputs
        input_loader = load_trial_inputs
    inputs = input_loader(read(pins_path))
    validate_pack(inputs['cases'])
    if (set(inputs['references']) != {'v16', 'v21', 'v23', 'v24', 'v25', 'v26'}
            or set(inputs['policies']) != set(POLICIES)
            or not 0 < inputs['policies']['conservative']['threshold']
                <= inputs['policies']['permissive']['threshold'] < 4):
        raise ValueError('complete V26 inputs and both ordered source-frozen policies required')
    policies = deepcopy(inputs['policies'])
    plan = resource_plan(inputs)
    if (plan['peak_planning_bytes'] > MAX_MEMORY or plan['output_planning_bytes'] > MAX_OUTPUT
            or shutil.disk_usage(output.parent).free < plan['output_planning_bytes']):
        raise ValueError('pre-source/pre-target native trial resource refusal')
    inputs['bindings'] = merge_bindings(inputs['bindings'], {str(pins_path): pin_digest})
    verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('inherited producer changed before source/native freeze')
    design_path = output/'suite-design.json'
    atomic_json(design_path, dict(status='both_policies_all12_frozen_before_new_query_or_target',
        policy=POLICY, policies=policies, cases=sorted(inputs['cases']),
        corpus_sha256=inputs['corpus_sha256'], producers=producers,
        input_bindings=inputs['bindings'], resource_plan=plan), exclusive=True)
    bindings = merge_bindings(inputs['bindings'], {str(design_path): sha(design_path)})
    memberships = {}
    for key in sorted(inputs['cases']):
        directory = output/'source-membership'/key
        memberships[key] = (preflight or source_preflight)(inputs, key, directory)
        if set(memberships[key]) != set(POLICIES):
            raise ValueError('both policy memberships required for every case')
        for name in POLICIES:
            bound = verify_membership_item(memberships[key][name], key, name,
                policies[name]['threshold'], directory)
            bindings = merge_bindings(bindings, bound)
    validate_pack(memberships)
    verify_files(bindings)
    verify_producers(output, producers)
    if inputs['policies'] != policies:
        raise ValueError('source policy changed during preflight')
    marker = output/'both-policies-all-memberships-frozen.json'
    atomic_json(marker, dict(status='all24_case_policy_memberships_complete_before_any_target',
        policy=POLICY, policies=policies, cases=memberships, bindings=bindings,
        suite_design_sha256=sha(design_path)), exclusive=True)
    bindings = merge_bindings(bindings, {str(marker): sha(marker)})
    results, all_outputs = {}, {}
    for name in POLICIES:
        review = output/name/'review'
        review.mkdir(parents=True, exist_ok=False)
        audit_path = review/'audit-inputs-frozen.json'
        atomic_json(audit_path, dict(status='complete_both_policy_memberships_before_native',
            policy=POLICY, policy_name=name, calibrated_policy=policies[name],
            files=bindings, reference_files=inputs['reference_bindings'], producers=producers,
            regression_policy=REGRESSION_POLICY, video_requested=True), exclusive=True)
        case_bindings = merge_bindings(bindings, {str(audit_path): sha(audit_path)})
        reports, outputs = {}, {}
        for key in sorted(inputs['cases']):
            if inputs['policies'] != policies:
                raise ValueError('policy changed after target evaluation began')
            report = (auditor or audit_case)(inputs, key, name, memberships[key][name],
                review/key, case_bindings)
            if inputs['policies'] != policies:
                raise ValueError('policy changed while evaluating native case')
            replay_path = review/key/'membership-replay.json'
            replay = read(replay_path)
            if (set(replay) != {'frames', 'saved_source_membership_matched', 'membership_report_sha256'}
                    or type(replay['frames']) is not int or replay['frames'] != 121
                    or replay['saved_source_membership_matched'] is not True
                    or replay['membership_report_sha256'] != memberships[key][name]['sha256']):
                raise ValueError('complete native replay of this exact source membership required')
            reports[key] = report
            outputs = merge_bindings(outputs, verify_case_outputs(review/key, report, video_requested=True),
                {str(replay_path): sha(replay_path)})
        validate_pack(reports)
        failed = completion_failures(reports)
        verify_files(case_bindings)
        verify_files(outputs)
        verify_producers(output, producers)
        summary = dict(status='complete', policy=POLICY, policy_name=name,
            calibrated_policy=policies[name], corpus_sha256=inputs['corpus_sha256'],
            candidate=str(output/name), reference='accepted V26',
            audit_inputs_sha256=sha(audit_path), verified_output_bindings=outputs,
            regression_policy=REGRESSION_POLICY, cases_with_regressions=failed,
            independent_native_review_pending=True,
            cases={key: dict(report_path=key+'/report.json', report_sha256=sha(review/key/'report.json'),
                added_pixels=r['added_pixel_occurrences'], added_nonzero=r['added_nonzero_error'],
                added_bad=r['added_bad'], full_render_supported=r['full_render_supported'])
                for key, r in sorted(reports.items())})
        atomic_json(review/'report.json', summary, exclusive=True)
        results[name] = dict(path=str(review/'report.json'), sha256=sha(review/'report.json'), report=summary)
        all_outputs = merge_bindings(all_outputs, outputs,
            {str(audit_path): sha(audit_path), str(review/'report.json'): sha(review/'report.json')})
    verify_files(bindings)
    verify_files(all_outputs)
    verify_producers(output, producers)
    if inputs['policies'] != policies:
        raise ValueError('frozen source policies changed before completion')
    report = dict(status='complete_two_policy_native_trials', policy=POLICY,
        results=results, input_bindings=bindings, output_bindings=all_outputs,
        resource_plan=plan, elapsed_seconds=time.monotonic()-started,
        cases_with_regressions={name: item['report']['cases_with_regressions'] for name, item in results.items()},
        native_frames=2904, native_videos=144, independent_native_review_pending=True,
        all_outputs_current_candidate_only=True, artifact_free_claim=False)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pins', type=Path, required=True)
    run(parser.parse_args())
