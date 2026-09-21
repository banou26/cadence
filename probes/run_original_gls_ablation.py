"""Freeze all12 original-GLS models and source replays before native ablation."""
import argparse
import json
from pathlib import Path
import shutil
import time

from cadence.original_gls_ablation import OriginalGLSAblation
from probes.accepted_context_stream import _plain
from probes.accepted_identity_stream import iter_accepted_identity
from probes.accepted_opaque_stream import iter_accepted_opaque
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_occupancy_graph import array_sha
from probes.audit_regression import REGRESSION_POLICY
from probes.opaque_trial_inputs import prepare_trial_case
from probes.original_gls_ablation_audit import audit_original_gls_case, completion_failures, freeze_stage
from probes.original_gls_ablation_inputs import load_inputs, NEW_PRODUCERS as INPUT_PRODUCERS
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/original_gls_ablation_protocol.md'
NEW_PRODUCERS = set(INPUT_PRODUCERS) | {
    'cadence/original_gls_ablation.py', 'eval/test_original_gls_ablation.py',
    'probes/original_gls_ablation_audit.py', 'eval/test_original_gls_ablation_audit.py',
    'eval/test_original_gls_ablation_media.py',
    'probes/run_original_gls_ablation.py', 'eval/test_original_gls_ablation_trial.py', PROTOCOL,
    'probes/accepted_identity_stream.py', 'eval/test_accepted_identity_stream.py',
    'probes/accepted_identity_stream_protocol.md',
    'probes/accepted_opaque_stream.py', 'eval/test_accepted_opaque_stream.py',
    'probes/accepted_opaque_stream_protocol.md',
    'probes/opaque_trial_inputs.py', 'eval/test_opaque_trial_inputs.py',
    'probes/opaque_trial_inputs_protocol.md',
}
POLICY = dict(schema='all12_original_gls_supported_region_ablation_v1', reference='accepted V26',
    model='archived original GLS before temporal conditioning, occupancy, complexity and color priors',
    selection='nonanchor V26 support AND original GLS Q/H support AND Q/H visibility',
    estimator='float32 integer Q/H composition; Q + (original_H - H) in float64, one clip/cast',
    source_frames=49, source_fps=24, output_frames=121, output_fps=60,
    same_rule_for_clean_and_grain=True, error_driven_selection=False,
    support_unchanged=True, rgb_outside_replacement_unchanged=True, original_anchors_exact=True,
    supported_rgb_changes_intentional=True, clean_rgb_changes_intentional=True,
    all12_models_and_source_replays_before_targets=True, all72_exports_even_on_quality_failure=True,
    retrospective_stage_ablation=True, heldout_validation=False, automatically_promoted=False,
    automatic_real_anime_decomposition=False, artifact_free_guarantee=False)
MAX_MEMORY = 16 << 30
MAX_OUTPUT = 512 << 30


def stage_contract(stage):
    """Serializable identity of one fixed original model, without embedding arrays."""
    return dict(source_ids=list(stage['source_ids']), source_hashes=dict(stage['source_hashes']),
        source_roster=dict(stage['source_roster']), local_shape=list(stage['local_shape']),
        screen_shape=list(stage['screen_shape']), outside_known=dict(stage['outside_known']),
        array_hashes={art: {name: array_sha(value) for name, value in fields.items()}
            for art, fields in stage['drawings'].items()}, bindings=dict(stage['bindings']))


def resource_plan(inputs):
    """Conservative one-worker bounds including accepted replay and native exports."""
    cases = {}
    for key, row in inputs['cases'].items():
        h, w = row[7]['screen_shape']; lh, lw = row[7]['local_shape']
        if any(type(v) is not int or v < 1 for v in (h, w, lh, lw)) or max(h*w, lh*lw) > 4_194_304:
            raise ValueError('bounded native and canonical dimensions required')
        cases[key] = dict(peak_planning_bytes=h*w*2048+lh*lw*1024+(2 << 30),
            output_planning_bytes=121*h*w*128+(512 << 20))
    return dict(workers=1, cases=cases, measured_rss=False,
        peak_planning_bytes=max(v['peak_planning_bytes'] for v in cases.values()),
        output_planning_bytes=sum(v['output_planning_bytes'] for v in cases.values()))


def source_preflight(inputs, key, path):
    """Replay the existing accepted source evidence, without a target iterator."""
    import cv2
    cv2.setNumThreads(1)
    _case, prepared, _proposals, bindings = prepare_trial_case(inputs['cases'][key], inputs['opaque_cases'][key])
    stage = inputs['original_gls_cases'][key]
    freeze_stage(stage, prepared)
    bound = merge_bindings(prepared.input_bindings, bindings, stage['bindings'])
    verify_files(bound)
    report = dict(status='complete_original_gls_source_preflight', key=key,
        source_hashes=dict(prepared.fit['source_hashes']), source_ids=list(range(49)),
        source_roster={str(i): art for i, art in enumerate(prepared.identities)},
        inherited_source_replay=_plain(prepared.source_report), original_gls=stage_contract(stage),
        target_access=False, bindings=bound)
    atomic_json(path, report, exclusive=True)
    return dict(path=str(path.resolve()), sha256=sha(path), report=report)


def verify_preflight(item, key, path, stage):
    """Require each actual source receipt to match its fixed all-case model."""
    if item['path'] != str(path.resolve()) or sha(path) != item['sha256'] or read(path) != item['report']:
        raise ValueError('source preflight receipt changed or names another output')
    row = item['report']
    if (row['status'] != 'complete_original_gls_source_preflight' or row['key'] != key
            or row['source_ids'] != list(range(49)) or row['source_hashes'] != dict(stage['source_hashes'])
            or row['source_roster'] != dict(stage['source_roster'])
            or row['original_gls'] != stage_contract(stage) or row['target_access'] is not False):
        raise ValueError('complete original source and model association differs')
    bindings = merge_bindings(row['bindings'], {str(path.resolve()): item['sha256']})
    verify_files(bindings)
    return bindings


def audit_case(inputs, key, output):
    """Replay accepted V26 once, then apply only the fixed original-stage callback."""
    import cv2
    cv2.setNumThreads(1)
    case, prepared, proposals, bindings = prepare_trial_case(inputs['cases'][key], inputs['opaque_cases'][key])
    stage = inputs['original_gls_cases'][key]
    candidate = OriginalGLSAblation(stage['drawings'], outside_known=stage['outside_known'])
    references = {name: entries[key] for name, entries in inputs['references'].items()}
    older = iter_accepted_opaque(prepared, case.truth,
        {name: row for name, row in references.items() if name not in ('v25', 'v26')},
        reference_bindings=inputs['reference_bindings'], proposals=proposals,
        opaque_bindings=bindings, v25_reference=references['v25'])
    frames = iter_accepted_identity(prepared, older, v26_reference=references['v26'],
        reference_bindings=inputs['reference_bindings'])
    report = audit_original_gls_case(prepared, frames, candidate, stage, output, key=key,
        corpus_sha256=inputs['corpus_sha256'], policy=POLICY, video=True)
    verify_files(bindings)
    return report


def run(args, *, input_loader=None, preflight=None, auditor=None):
    """Complete all12 cases even on quality failure, with a source-first global freeze."""
    started, output = time.monotonic(), Path(args.out).resolve()
    policy = json.loads(json.dumps(POLICY, allow_nan=False))
    regression_policy = json.loads(json.dumps(REGRESSION_POLICY, allow_nan=False))

    def verify_policies():
        if POLICY != policy or REGRESSION_POLICY != regression_policy:
            raise ValueError('fixed ablation or regression policy changed during evaluation')

    if output.exists():
        raise ValueError('fresh original-GLS ablation output required')
    inputs = (input_loader or load_inputs)()
    verify_policies()
    validate_pack(inputs['cases'])
    validate_pack(inputs['original_gls_cases'])
    if set(inputs['references']) != {'v16', 'v21', 'v23', 'v24', 'v25', 'v26'}:
        raise ValueError('complete accepted V26 reference chain required')
    plan = resource_plan(inputs)
    if (plan['peak_planning_bytes'] > MAX_MEMORY or plan['output_planning_bytes'] > MAX_OUTPUT
            or shutil.disk_usage(output.parent).free < plan['output_planning_bytes']):
        raise ValueError('ablation memory or disk planning bound exceeded')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('inherited producer changed before ablation freeze')
    stages = {key: stage_contract(stage) for key, stage in inputs['original_gls_cases'].items()}
    design_path = output/'suite-design.json'
    atomic_json(design_path, dict(status='all12_original_models_fixed_before_source_replay_or_target',
        policy=policy, cases=sorted(inputs['cases']), models=stages,
        corpus_sha256=inputs['corpus_sha256'], producers=producers,
        input_bindings=inputs['bindings'], resource_plan=plan), exclusive=True)
    bound = merge_bindings(inputs['bindings'], {str(design_path): sha(design_path)})
    sources = {}
    for key in sorted(inputs['cases']):
        path = output/'source-preflight'/(key+'.json')
        path.parent.mkdir(exist_ok=True)
        sources[key] = (preflight or source_preflight)(inputs, key, path)
        verify_policies()
        bound = merge_bindings(bound, verify_preflight(sources[key], key, path, inputs['original_gls_cases'][key]))
        print(key, 'original-GLS sources fixed before targets', flush=True)
    verify_files(bound)
    verify_producers(output, producers)
    if {key: stage_contract(stage) for key, stage in inputs['original_gls_cases'].items()} != stages:
        raise ValueError('fixed original models changed during source replay')
    marker = output/'all-sources-frozen.json'
    atomic_json(marker, dict(status='all12_source_replays_complete_before_any_target',
        policy=policy, cases=sources, bindings=bound, suite_design_sha256=sha(design_path)), exclusive=True)
    bound = merge_bindings(bound, {str(marker): sha(marker)})
    review = output/'review'
    review.mkdir()
    audit_path = review/'audit-inputs-frozen.json'
    atomic_json(audit_path, dict(status='all12_original_stages_and_sources_before_native', policy=policy,
        files=bound, reference_files=inputs['reference_bindings'], producers=producers,
        regression_policy=regression_policy, video_requested=True), exclusive=True)
    bound = merge_bindings(bound, {str(audit_path): sha(audit_path)})
    reports, outputs = {}, {}
    for key in sorted(inputs['cases']):
        report = (auditor or audit_case)(inputs, key, review/key)
        verify_policies()
        if (report['scene_id']+'-'+report['condition'] != key or report['policy'] != policy
                or report['corpus_sha256'] != inputs['corpus_sha256']
                or report['source_hashes'] != dict(inputs['original_gls_cases'][key]['source_hashes'])):
            raise ValueError('ablation case report identity or fixed policy differs')
        completion_failures({key: report})
        outputs = merge_bindings(outputs, verify_case_outputs(review/key, report, video_requested=True))
        reports[key] = report
        print(key, 'native ablation complete; applied=', report['applied_pixel_occurrences'],
            'changed=', report['changed_pixel_occurrences'], 'regression=', report['regression_detected'], flush=True)
    validate_pack(reports)
    verify_files(merge_bindings(bound, outputs))
    verify_producers(output, producers)
    verify_policies()
    if {key: stage_contract(stage) for key, stage in inputs['original_gls_cases'].items()} != stages:
        raise ValueError('fixed original models changed during native evaluation')
    failed = completion_failures(reports)
    cases = {key: dict(report_path=key+'/report.json', report_sha256=sha(review/key/'report.json'),
        applied_pixel_occurrences=report['applied_pixel_occurrences'], changed_pixel_occurrences=report['changed_pixel_occurrences'],
        reference_comparison=report['reference_comparison'], regression_detected=report['regression_detected'])
        for key, report in reports.items()}
    summary = dict(status='complete_all12_original_gls_supported_ablation', policy=policy,
        corpus_sha256=inputs['corpus_sha256'], cases=cases, regression_policy=regression_policy,
        regression_failed_cases=failed, source_preservation_failed_cases=[],
        all_inputs_unchanged=True, all12_sources_before_targets=True,
        verified_output_bindings=outputs, input_bindings=bound,
        audit_inputs_sha256=sha(audit_path), independent_native_review_required=True,
        automatically_promoted=False, elapsed_seconds=time.monotonic()-started)
    atomic_json(review/'report.json', summary, exclusive=True)
    atomic_json(output/'report.json', dict(summary, review_report=dict(path=str(review/'report.json'),
        sha256=sha(review/'report.json'))), exclusive=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
