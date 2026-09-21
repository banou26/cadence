"""All-twelve native trial of a conditional clean opaque-component overlay."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from cadence.opaque_component_overlay import overlay_clean_opaque_prior
from probes.accepted_context_stream import iter_accepted_context
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_regression import REGRESSION_POLICY
from probes.opaque_trial_inputs import (ACCEPTED, COLLECTION, load_trial_inputs,
    prepare_trial_case)
from probes.regression_profile_stage import sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack


PROTOCOL = 'probes/opaque_component_trial_protocol.md'
NEW_PRODUCERS = {
    'cadence/opaque_component_overlay.py', 'eval/test_opaque_component_overlay.py',
    'probes/accepted_context_stream.py', 'eval/test_accepted_context_stream.py',
    'probes/accepted_context_stream_protocol.md', 'probes/post_accepted_overlay_audit.py',
    'eval/test_post_accepted_overlay_audit.py', 'probes/post_accepted_overlay_audit_protocol.md',
    'probes/opaque_trial_inputs.py', 'eval/test_opaque_trial_inputs.py',
    'probes/run_opaque_component_trial.py', 'eval/test_opaque_component_trial.py', PROTOCOL,
    'eval/test_opaque_component_trial_orchestration.py',
}
POLICY = dict(schema='clean_opaque_component_native_trial_v1',
    reference='independently accepted complete V24', population='all twelve fixed cases',
    candidate='unchanged source-only opaque-component proposals, minimum two original views',
    overlay='original float32 paint copied after all accepted restoration and overlays',
    material_continuity_assumed=True, opacity_identified=False,
    independent_clean_provenance_required=True, source_replay_passes_per_case=10,
    all_twelve_source_replays_before_any_target=True, query_threshold_tuning=False,
    source_residual_added=False, canonical_coefficients_unchanged=True,
    accepted_supported_pixels_unchanged=True, source_anchors_unchanged=True,
    grain_rgb_and_support_unchanged=True, newly_supported_clean_require_exact_zero=True,
    original_anchor_and_intermediate_counts_separate=True,
    all72_exports_required_even_on_quality_failure=True,
    automatic_real_anime_decomposition=False, artifact_free_guarantee=False)


def source_preflight(task):
    key, row, opaque_item, output = task
    cv2.setNumThreads(1)
    start = time.monotonic()
    _, prepared, proposals, bindings = prepare_trial_case(row, opaque_item)
    report = dict(status='complete_source_only_replay', key=key,
        inherited_passes=prepared.source_report['inherited_original_passes'], opaque_passes=3,
        source_hashes=dict(prepared.fit['source_hashes']),
        source_roster=dict(row[1]['source_roster']), query_target_access=False,
        evidence_bindings=bindings, original_frames_per_pass=49,
        proposal_pixels={identity: int(value.proposal.sum()) for identity, value in proposals.items()},
        elapsed_seconds=time.monotonic()-start)
    path = Path(output)/(key+'.json')
    atomic_json(path, report, exclusive=True)
    print(key+': ten-pass original-only preflight complete', flush=True)
    return key, dict(path=str(path.resolve()), sha256=sha(path), report=report)


def opaque_candidate(proposals, *, clean_confirmed):
    """Capture only replayed source evidence, never the native referee packet."""
    if set(proposals) != {'a', 'b'} or type(clean_confirmed) is not bool:
        raise ValueError('complete source proposal identities and clean contract required')

    def render(view):
        if view.drawing_id not in proposals:
            raise ValueError('query drawing is not in frozen source evidence')
        proposal = proposals[view.drawing_id]
        matrix = np.eye(3)
        matrix[:2, 2] = view.position
        return overlay_clean_opaque_prior(view.image, view.supported,
            proposal.proposal, proposal.source_rgb, matrix, unoccluded=view.unoccluded,
            clean_confirmed=clean_confirmed, material_prior_enabled=True)

    return render


def audit_case(task):
    from probes.post_accepted_overlay_audit import audit_post_accepted_case
    key, row, opaque_item, references, reference_bindings, output, corpus = task
    cv2.setNumThreads(1)
    case, prepared, proposals, bindings = prepare_trial_case(row, opaque_item)
    stream = iter_accepted_context(prepared, case.truth, references,
        reference_bindings=reference_bindings)
    report = audit_post_accepted_case(prepared, stream,
        opaque_candidate(proposals, clean_confirmed=prepared.clean_confirmed),
        Path(output), key=key, corpus_sha256=corpus, policy=POLICY, video=True)
    verify_files(bindings)
    print(key+': opaque native audit complete; added='+str(report['added_pixel_occurrences'])
        +'; nonzero='+str(report['added_nonzero_error']), flush=True)
    return key, report


def _parallel(function, tasks, workers):
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(function, task) for task in tasks]
        for future in as_completed(futures):
            key, report = future.result()
            if key in results:
                raise ValueError('duplicate completed native case')
            results[key] = report
    validate_pack(results)
    return results


def completion_failures(reports):
    from probes.post_accepted_overlay_audit import completion_failures as check_cases
    validate_pack(reports)
    return check_cases(reports)


def run(args):
    start = time.monotonic()
    output = Path(args.out).resolve()
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('fresh native output and one to three workers required')
    inputs = load_trial_inputs()
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('inherited producer changed before candidate freeze')
    design_path = output/'suite-design.json'
    atomic_json(design_path, dict(status='frozen_before_source_replay_or_query', policy=POLICY,
        accepted_run=str(ACCEPTED), source_collection=str(COLLECTION),
        corpus_sha256=inputs['corpus_sha256'], cases=sorted(inputs['cases']),
        input_bindings=inputs['bindings'], producers=producers,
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
    atomic_json(review/'report.json', dict(status='complete', candidate=str(output),
        reference=str(ACCEPTED/'review'), policy=POLICY, regression_policy=REGRESSION_POLICY,
        corpus_sha256=inputs['corpus_sha256'], audit_inputs_sha256=sha(audit_path),
        verified_output_bindings=outputs, cases_with_regressions=failed,
        cases_with_nonexact_additions=nonexact, elapsed_seconds=time.monotonic()-start,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(review/key/'report.json'),
            **{name: report[name] for name in fields}) for key, report in sorted(reports.items())}), exclusive=True)
    if failed or nonexact:
        raise RuntimeError('full opaque trial completed but failed quality checks; regressions='
            +str(failed)+'; nonexact='+str(nonexact))
    print('All twelve opaque cases pass native regression and exact-addition checks; independent review pending', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=2)
    run(parser.parse_args())
