"""All-twelve exact held-composite identity trial after accepted V25."""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from cadence.composite_identity import RESIDUAL_POLICY, overlay_composite_identity
from probes.accepted_opaque_stream import iter_accepted_opaque
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_regression import REGRESSION_POLICY
from probes.composite_identity_audit import audit_composite_identity_case, completion_failures as case_failures
from probes.identity_trial_inputs import ACCEPTED, load_trial_inputs
from probes.opaque_trial_inputs import prepare_trial_case
from probes.regression_profile_stage import sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_opaque_component_trial import _parallel, source_preflight
from probes.run_regression import atomic_json, validate_pack


PROTOCOL = 'probes/composite_identity_trial_protocol.md'
NEW_PRODUCERS = {
    'cadence/composite_identity.py', 'eval/test_composite_identity.py',
    'probes/composite_identity_protocol.md', 'probes/accepted_opaque_stream.py',
    'eval/test_accepted_opaque_stream.py', 'probes/accepted_opaque_stream_protocol.md',
    'probes/composite_identity_audit.py', 'eval/test_composite_identity_audit.py',
    'probes/composite_identity_audit_protocol.md', 'probes/identity_trial_inputs.py',
    'eval/test_identity_trial_inputs.py', 'probes/identity_trial_inputs_protocol.md',
    'probes/run_composite_identity_trial.py', 'eval/test_composite_identity_trial.py',
    'cadence/observed_context_means.py', 'eval/test_observed_context_means.py',
    'probes/observed_context_means_protocol.md', PROTOCOL,
}
POLICY = dict(schema='held_composite_identity_native_trial_v1',
    reference='independently accepted complete V25', population='all twelve fixed cases',
    original_clock='zero-origin24fps, output60fps, floor-held source identity',
    residual_policy=RESIDUAL_POLICY,
    original_anchor='whole-frame exact observed original; promote output support only',
    intermediate='identical held art/integer position, exact B bits, both unoccluded',
    candidate='copy held original float32 bits into every eligible previously unknown pixel',
    no_opacity_or_material_prior_added=True, source_replay_passes_per_case=10,
    all_twelve_source_replays_before_any_target=True, query_threshold_tuning=False,
    source_residual_added=False, canonical_coefficients_unchanged=True,
    accepted_supported_pixels_unchanged=True, source_anchor_rgb_unchanged=True,
    grain_supported_pixels_unchanged=True, clean_and_grain_added_require_exact_zero=True,
    original_anchor_and_intermediate_counts_separate=True,
    all72_exports_required_even_on_quality_failure=True,
    universal_float64_round_trip_identity_claimed=False,
    automatic_real_anime_decomposition=False, artifact_free_guarantee=False)


def identity_candidate(packet):
    """The callback receives no target, error, reference map or referee packet."""
    view = packet.accepted
    matrix = np.eye(3)
    matrix[:2, 2] = view.position
    return overlay_composite_identity(view.image, view.supported, packet.source,
        source_fingerprint=packet.source_fingerprint, output_index=view.output_index,
        source_fps=24, output_fps=60, drawing_id=view.drawing_id, matrix=matrix,
        background=view.background, unoccluded=view.unoccluded,
        residual_policy=RESIDUAL_POLICY, identity_enabled=True)


def audit_case(task):
    key, row, opaque_item, references, reference_bindings, output, corpus = task
    cv2.setNumThreads(1)
    if set(references) != {'v16', 'v21', 'v23', 'v24', 'v25'}:
        raise ValueError('all five accepted reference stages required before candidate')
    case, prepared, proposals, bindings = prepare_trial_case(row, opaque_item)
    stream = iter_accepted_opaque(prepared, case.truth,
        {name: item for name, item in references.items() if name != 'v25'},
        reference_bindings=reference_bindings, proposals=proposals,
        opaque_bindings=bindings, v25_reference=references['v25'])
    report = audit_composite_identity_case(prepared, stream, identity_candidate,
        Path(output), key=key, corpus_sha256=corpus, policy=POLICY, video=True)
    verify_files(bindings)
    print(key+': identity native audit complete; source-anchor additions='
        +str(report['added_source_anchor_occurrences'])+'; intermediate additions='
        +str(report['added_intermediate_occurrences'])+'; nonzero='
        +str(report['added_nonzero_error']), flush=True)
    return key, report


def completion_failures(reports):
    validate_pack(reports)
    return case_failures(reports)


def run(args):
    started = time.monotonic()
    output = Path(args.out).resolve()
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('fresh native output and one to three workers required')
    inputs = load_trial_inputs()
    validate_pack(inputs['cases'])
    if set(inputs['references']) != {'v16', 'v21', 'v23', 'v24', 'v25'}:
        raise ValueError('full accepted V25 reference closure required')
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('inherited producer changed before candidate freeze')
    design_path = output/'suite-design.json'
    atomic_json(design_path, dict(status='frozen_before_source_replay_or_query', policy=POLICY,
        accepted_run=str(ACCEPTED), corpus_sha256=inputs['corpus_sha256'],
        cases=sorted(inputs['cases']), input_bindings=inputs['bindings'], producers=producers,
        all_twelve_candidates_fixed_before_target=True), exclusive=True)
    bindings = merge_bindings(inputs['bindings'], {str(design_path): sha(design_path)})
    (output/'source-preflight').mkdir()
    preflight = _parallel(source_preflight,
        [(key, row, inputs['opaque_cases'][key], output/'source-preflight')
            for key, row in sorted(inputs['cases'].items())], args.workers)
    bindings = merge_bindings(bindings, {row['path']: row['sha256'] for row in preflight.values()})
    verify_files(bindings)
    verify_producers(output, producers)
    marker = output/'all-sources-replayed.json'
    atomic_json(marker, dict(status='complete_before_any_query', policy=POLICY,
        cases=preflight, suite_design_sha256=sha(design_path), original_replay_occurrences=5880,
        all49_originals_all12_cases=True), exclusive=True)
    bindings = merge_bindings(bindings, {str(marker): sha(marker)})
    review = output/'review'
    review.mkdir()
    audit_path = review/'audit-inputs-frozen.json'
    atomic_json(audit_path, dict(status='frozen_before_any_query', policy=POLICY,
        files=bindings, reference_files=inputs['reference_bindings'], producers=producers,
        regression_policy=REGRESSION_POLICY, video_requested=True,
        all_twelve_sources_replayed=True), exclusive=True)
    bindings = merge_bindings(bindings, {str(audit_path): sha(audit_path)})
    reports = _parallel(audit_case,
        [(key, row, inputs['opaque_cases'][key],
          {stage: cases[key] for stage, cases in inputs['references'].items()},
          inputs['reference_bindings'], review/key, inputs['corpus_sha256'])
            for key, row in sorted(inputs['cases'].items())], args.workers)
    outputs = {}
    for key, report in reports.items():
        outputs = merge_bindings(outputs, verify_case_outputs(review/key, report, video_requested=True))
    verify_files(bindings)
    verify_files(outputs)
    verify_producers(output, producers)
    failed, nonexact = completion_failures(reports)
    fields = ('baseline_comparison', 'reference_comparison', 'regression_detected', 'regression_reasons',
        'full_render_supported', 'worst', 'added_pixel_occurrences', 'added_nonzero_error',
        'added_max_error', 'added_exactness_failed', 'added_source_anchor_occurrences',
        'added_intermediate_occurrences')
    report = dict(status='complete', candidate=str(output), reference=str(ACCEPTED/'review'),
        policy=POLICY, regression_policy=REGRESSION_POLICY, corpus_sha256=inputs['corpus_sha256'],
        audit_inputs_sha256=sha(audit_path), verified_output_bindings=outputs,
        cases_with_regressions=failed, cases_with_nonexact_additions=nonexact,
        elapsed_seconds=time.monotonic()-started,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(review/key/'report.json'),
            **{name: value[name] for name in fields}) for key, value in sorted(reports.items())})
    atomic_json(review/'report.json', report, exclusive=True)
    if failed or nonexact:
        raise RuntimeError('full identity trial completed but failed quality checks; regressions='
            +str(failed)+'; nonexact='+str(nonexact))
    print('All twelve identity cases pass native regression and exact-addition checks; independent review pending', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=2)
    run(parser.parse_args())
