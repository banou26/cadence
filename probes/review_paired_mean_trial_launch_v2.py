"""Launch the frozen native reviewer through the corrected, identical input path.

Adapter readiness is outside the core input-loader result. A separate final
receipt joins it to the complete core review without changing the native graph.
"""
import argparse
from functools import partial
from pathlib import Path
import time

from probes import paired_mean_trial_launch_v2 as native
from probes import review_paired_mean_trial as core
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'work/regression/source-diagnostics'
OUTER = BASE/'paired-mean-native-outer-independent-review-v1/report.json'
OUTER_SHA = 'a7d250e9b043491782037ffae6882d10935af6e1c61bf52597210071c4a59b0d'
PERMANENT = BASE/'paired-mean-native-review-readiness-v1/report.json'
PERMANENT_SHA = '1e9a7b290c289bf624f4e896e49dee0425750dab96e04024dfe76f88a92d9b52'
NATIVE_LAUNCH_SHA = '4103518fd9cbe81329645a59955ffc2885f1ba04a1c29dc53d33dd80462bdb06'
NATIVE_REVIEW = BASE/'paired-mean-trial-launch-v2-independent-review-v1/report.json'
NATIVE_REVIEW_SHA = 'e53dd4c586c1fb20785cfe39697ff43f43fb03b2bc224bc01c7c15c1203369f1'
CORE_SHA = '5a703054253bcaf398343b9443a27c665465b379cfad3ea1f80d623e0046d139'
PROTOCOL = 'probes/review_paired_mean_trial_launch_v2_protocol.md'
NEW_PRODUCERS = {'probes/review_paired_mean_trial_launch_v2.py',
    'eval/test_paired_mean_trial_review_launch_v2.py', PROTOCOL}


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(path, digest):
    verify_files({str(path): digest})
    return read(path)


def snapshot_bindings(path, report):
    item = report['snapshot']
    snapshot_path = Path(item['path'])
    snapshot = checked(snapshot_path, item['sha256'])
    expected = {str(path.parent/'producers'/name): digest for name, digest in snapshot['producers'].items()}
    require(snapshot['status'] == 'frozen_reviewed_producer_snapshots'
        and snapshot['bindings'] == expected and item['producer_files'] == len(expected)
        and item['all_live_and_snapshot_hashes_verified'] is True
        and {str(p) for p in (path.parent/'producers').rglob('*') if p.is_file()} == set(expected)
        and all(report['bindings'].get(str(ROOT/name)) == digest for name, digest in snapshot['producers'].items()),
        'complete frozen review producer snapshot graph required')
    return merge_bindings(report['bindings'], snapshot['bindings'], {str(snapshot_path): item['sha256']})


def readiness_bindings():
    pins = {str(OUTER): OUTER_SHA, str(PERMANENT): PERMANENT_SHA, str(NATIVE_REVIEW): NATIVE_REVIEW_SHA,
        str(ROOT/'probes/review_paired_mean_trial.py'): CORE_SHA,
        str(ROOT/'probes/paired_mean_trial_launch_v2.py'): NATIVE_LAUNCH_SHA}
    verify_files(pins)
    outer, tests, native_review = read(OUTER), read(PERMANENT), read(NATIVE_REVIEW)
    require(outer['status'] == 'complete_bounded_independent_native_review_orchestration_controls'
        and outer['findings_in_reviewed_orchestration'] == []
        and outer['reviewed_reviewer_sha256'] == CORE_SHA
        and outer['verification']['completed_and_reaped'] is True
        and outer['scope']['actual_native_review_completed'] is False,
        'complete independent frozen reviewer orchestration readiness required')
    # This earlier receipt's pending-independent status is historical. The
    # separately pinned completed outer review above closes that requirement.
    require(tests['status'] == 'complete_permanent_controls_pending_independent_orchestration_review'
        and tests['permanent_tests'] == 20 and tests['exit_code'] == 0 and tests['reaped'] is True
        and tests['native_or_real_video_execution'] is False,
        'complete frozen permanent native reviewer controls required')
    require(native_review['status'] == 'complete_bounded_independent_paired_mean_launch_v2_review'
        and native_review['findings'] == [] and native_review['verification']['completed_and_reaped'] is True
        and native_review['bindings'].get(str(ROOT/'probes/paired_mean_trial_launch_v2.py')) == NATIVE_LAUNCH_SHA,
        'completed independent corrected native launcher review required')
    require(outer['bindings'].get(str(ROOT/'probes/review_paired_mean_trial.py')) == CORE_SHA
        and tests['bindings'].get(str(ROOT/'probes/review_paired_mean_trial.py')) == CORE_SHA,
        'both readiness receipts must bind the same frozen reviewer')
    result = merge_bindings(pins, tests['bindings'], snapshot_bindings(OUTER, outer),
        snapshot_bindings(NATIVE_REVIEW, native_review))
    verify_files(result)
    return result


def verify_core_result(directory, returned, *, trial, trial_sha256):
    """Join the actual complete core schema and every published case proof."""
    path = directory/'report.json'
    report = read(path)
    require(report == returned and report['status'] == 'complete_independent_two_policy_native_mean_review'
        and report['trial'] == str(Path(trial).resolve()) and report['trial_report_sha256'] == trial_sha256
        and report['full_float32_frames_verified'] == report['error_support_maps_verified'] == 2904
        and report['native_videos_verified'] == 144 and report['accepted_v26_case_replays'] == 12
        and report['all_bound_files_unchanged'] is True and report['artifact_free_claim'] is False
        and set(report['cases']) == set(core.POLICIES), 'complete exact core native review receipt required')
    frozen_path = directory/'inputs-frozen.json'
    frozen = checked(frozen_path, report['bindings'][str(frozen_path)])
    require(frozen['status'] == 'all24_native_cases_bound_before_independent_replay'
        and frozen['trial'] == report['trial'] and frozen['trial_report_sha256'] == trial_sha256
        and frozen['accepted_input_loader_calls'] == 1
        and frozen['source_archive_all12_independent_proof_required'] is True,
        'complete actual core pre-replay freeze required')
    outputs = {}
    failures = {}
    for name in core.POLICIES:
        require(set(report['cases'][name]) == core.CASES, 'all twelve case proofs required for each policy')
        failures[name] = []
        for key, item in sorted(report['cases'][name].items()):
            case_path = directory/(key+'-'+name+'.json')
            require(item['path'] == str(case_path), 'exact core case proof path required')
            value = checked(case_path, item['sha256'])
            expected = dict(path=str(case_path), sha256=sha(case_path),
                added_pixels=value['added_pixel_occurrences'], added_nonzero=value['added_nonzero_error'],
                added_bad=value['added_bad'], current_unknown=value['baseline_comparison']['current_unknown'],
                regression_detected=value['regression_detected'])
            require(item == expected and value['key'] == key and value['policy'] == name,
                'core case proof association or aggregate differs')
            if value['regression_detected']:
                failures[name].append(key)
            outputs[str(case_path)] = item['sha256']
    require(report['cases_with_regressions'] == failures
        and report['bindings'] == merge_bindings(frozen['bindings'],
            {str(frozen_path): sha(frozen_path)}, outputs), 'complete exact core review closure differs')
    verify_files(report['bindings'])
    return report, merge_bindings(report['bindings'], {str(path): sha(path)})


def run(args, *, core_runner=None, native_loader=None, readiness_loader=None):
    started = time.monotonic()
    output = Path(args.out).resolve()
    require(not output.exists(), 'fresh independent review launch directory required')
    trial = Path(args.trial).resolve(); pins = Path(args.pins).resolve()
    input_readiness = Path(args.input_readiness).resolve()
    before = merge_bindings((readiness_loader or readiness_bindings)(),
        {str(trial/'report.json'): args.trial_sha256, str(pins): sha(pins),
         str(input_readiness): args.input_readiness_sha256, str(core.ORACLE): args.oracle_sha256})
    verify_files(before)
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, NEW_PRODUCERS)
    before = merge_bindings(before, {str(ROOT/name): digest for name, digest in producers.items()},
        {str(output/'producers'/name): digest for name, digest in producers.items()})
    frozen_path = output/'launch-inputs-frozen.json'
    atomic_json(frozen_path, dict(status='adapter_bound_before_core_review', bindings=before,
        trial=str(trial), trial_sha256=args.trial_sha256,
        input_readiness=dict(path=str(input_readiness), sha256=args.input_readiness_sha256),
        native_input_loader_result_modified=False, core_output=str(output/'core')), exclusive=True)
    before = merge_bindings(before, {str(frozen_path): sha(frozen_path)})
    core_args = argparse.Namespace(trial=trial, trial_sha256=args.trial_sha256, pins=pins,
        oracle_sha256=args.oracle_sha256, out=output/'core')
    loader = partial(native_loader or native.load, readiness_path=input_readiness,
        readiness_sha256=args.input_readiness_sha256)
    result = (core_runner or core.run)(core_args, input_loader=loader)
    report, core_bindings = verify_core_result(output/'core', result,
        trial=trial, trial_sha256=args.trial_sha256)
    bindings = merge_bindings(before, core_bindings)
    verify_files(bindings)
    verify_producers(output, producers)
    receipt = dict(status='complete_corrected_loader_native_review_launch',
        core_review=dict(path=str(output/'core/report.json'), sha256=sha(output/'core/report.json')),
        trial=str(trial), trial_sha256=args.trial_sha256,
        input_readiness=dict(path=str(input_readiness), sha256=args.input_readiness_sha256),
        native_input_loader_result_modified=False, wrapper_did_not_execute_an_extra_input_load=True,
        cases_with_regressions=report['cases_with_regressions'], all_bound_files_unchanged=True,
        bindings=bindings, producers=producers, elapsed_seconds=time.monotonic()-started,
        artifact_free_claim=False,
        limitations=['Adapter evidence is outside the native/core input graph; it does not change selection or numerical review.',
            'Ordinary quality failures remain visible in the complete core review and do not suppress this receipt.',
            'Only the referenced completed core receipt contains numerical and video verification; the adapter only authenticates launch and completion.'])
    atomic_json(output/'report.json', receipt, exclusive=True)
    return receipt


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--trial', type=Path, required=True)
    result.add_argument('--trial-sha256', required=True)
    result.add_argument('--pins', type=Path, required=True)
    result.add_argument('--oracle-sha256', required=True)
    result.add_argument('--input-readiness', type=Path, required=True)
    result.add_argument('--input-readiness-sha256', required=True)
    result.add_argument('--out', type=Path, required=True)
    return result


if __name__ == '__main__':
    run(parser().parse_args())
