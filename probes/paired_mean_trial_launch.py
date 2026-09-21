"""Attach completed independent evidence to the reviewed two-policy runner."""
import argparse
from pathlib import Path

from probes.paired_mean_trial_inputs import load_trial_inputs as load_base
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_paired_mean_trial import run


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'work/regression/source-diagnostics'
PROTOCOL = 'probes/paired_mean_trial_launch_protocol.md'
NEW_PRODUCERS = {'probes/paired_mean_trial_launch.py', 'eval/test_paired_mean_trial_launch.py', PROTOCOL}
REVIEWS = {
    'paired-mean-trial-inputs-root-review-v1': ('115c4197207645698ba478ea15ec6682cf2f7a4f98e58a1efc20b1e05d779dfb',
        'complete_source_input_loader_readiness', 'remaining_findings'),
    'paired-mean-membership-decision-review-v1': ('09c342df5a1ec2db5d494df8cf01a51b1a7d0bc842603e735d0e5d4d584c4333',
        'complete_bounded_independent_paired_mean_membership_decision_review', 'findings'),
    'paired-mean-outer-runner-review-v1': ('ac223d439b9ecd1c6637a2d1b404441311aa8398a777151e783135982cbbf685',
        'complete_bounded_independent_paired_mean_outer_runner_review', 'findings'),
    'paired-mean-audit-independent-review-v1': ('4e0bbcd90394c3f18400de2d9938bd1f3d9aab9cda706e1182c4e939e07559a7',
        'complete_bounded_independent_paired_mean_audit_review', 'findings'),
}
STAGE = BASE/'paired-mean-trial-stage-independent-review-v1/report.json'
STAGE_SHA = '09929ba94c8a9a6e98f3d4c75160bd82c61f1f175b12b6e44ce46214c936339a'
ARITHMETIC = BASE/'grain-calibration-v2-independent-v1/report.json'
ARITHMETIC_SHA = 'aec8a0885e313e72253293333947c7f5f74d0ef10f4f6433b6ab3ad3293426cb'


def checked(path, digest):
    verify_files({str(path): digest})
    return read(path)


def load(pins, *, base_loader=None):
    """No duplicate source/score execution; bind every readiness and actual replay."""
    bound = {}
    for name, (digest, status, field) in REVIEWS.items():
        path = BASE/name/'report.json'
        report = checked(path, digest)
        if report['status'] != status or report[field] != [] or not report['bindings']:
            raise ValueError('complete fixed helper readiness required: '+name)
        bound = merge_bindings(bound, report['bindings'], {str(path): digest})
    stage = checked(STAGE, STAGE_SHA)
    if (stage['status'] != 'complete' or stage['verdict'] != 'no_remaining_stage_blocker'
            or stage['findings_blocking_current_stage'] != []):
        raise ValueError('complete fixed stage readiness required')
    own = stage['independent_test']
    bound = merge_bindings(bound, stage['producer_bindings'], {str(STAGE): STAGE_SHA, own['path']: own['sha256']})
    arithmetic = checked(ARITHMETIC, ARITHMETIC_SHA)
    if (arithmetic['schema'] != 'independent_retrospective_calibration_replay_v1'
            or arithmetic['status'] != 'complete'
            or any(arithmetic[name] is not True for name in
                ('all12_case_arithmetic_exact', 'all_bound_files_unchanged', 'full_even_grid_recomputed'))
            or any(arithmetic[name] is not False for name in
                ('threshold_retuning', 'fresh_original_or_context_replay', 'native_execution', 'independent_risk_guarantee'))):
        raise ValueError('complete independent calibration arithmetic required')
    for role in ('calibration', 'calibration_freeze'):
        if arithmetic['bindings'].get(pins[role]['path']) != pins[role]['sha256']:
            raise ValueError('independent arithmetic does not bind this calibration and input freeze')
    bound = merge_bindings(bound, arithmetic['bindings'], {str(ARITHMETIC): ARITHMETIC_SHA})
    verify_files(bound)
    inputs = (base_loader or load_base)(pins)
    if (arithmetic['thresholds'] != inputs['calibration']['thresholds']
            or set(arithmetic['cases']) != set(inputs['cases'])):
        raise ValueError('complete independently checked calibration differs from trial inputs')
    for key, item in arithmetic['cases'].items():
        if arithmetic['bindings'].get(item['path']) != item['sha256']:
            raise ValueError('independent arithmetic case proof is unbound')
        proof = checked(Path(item['path']), item['sha256'])
        if proof['key'] != key or proof['result'] != inputs['calibration']['cases'][key]:
            raise ValueError('independently replayed calibration case differs')
    producers = merge_bindings(inputs['producers'], {name: sha(ROOT/name) for name in NEW_PRODUCERS})
    bindings = merge_bindings(inputs['bindings'], bound,
        {str(ROOT/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return dict(inputs, bindings=bindings, producers=producers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args(), input_loader=load)
