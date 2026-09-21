"""Independent all12 arithmetic and media review of the original-GLS ablation."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from cadence.original_gls_ablation import OriginalGLSAblation
from probes.accepted_context_stream import _plain
from probes.accepted_identity_stream import iter_accepted_identity
from probes.accepted_opaque_stream import iter_accepted_opaque
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_occupancy_graph import array_sha, rgb8
from probes.audit_regression import REGRESSION_POLICY
from probes.opaque_trial_inputs import prepare_trial_case
from probes.original_gls_ablation_inputs import load_inputs
from probes.original_gls_ablation_review_bindings import bind_trial
from probes.original_gls_ablation_review_math import OriginalGLSReviewMath, FIELDS
from probes.regression_profile_stage import read, sha
from probes.review_bucket_pack import require, same_bytes
from probes.review_paired_mean_trial import VideoReader
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_original_gls_ablation import stage_contract, resource_plan as native_resource_plan
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/original_gls_ablation_review_protocol.md'
NEW_PRODUCERS = {
    'probes/review_original_gls_ablation.py', 'eval/test_original_gls_ablation_review.py', PROTOCOL,
    'probes/original_gls_ablation_review_bindings.py', 'eval/test_original_gls_ablation_review_bindings.py',
    'probes/original_gls_ablation_review_math.py', 'eval/test_original_gls_ablation_review_math.py',
    'probes/review_paired_mean_trial.py', 'eval/test_paired_mean_trial_review.py',
    'probes/review_paired_mean_trial_protocol.md', 'probes/review_bucket_pack.py',
}
FAILURES = ('common_newly_bad', 'common_already_bad_amplified', 'newly_supported_bad', 'support_lost')
MAX_MEMORY, MAX_OUTPUT = 16 << 30, 512 << 20
FLAGS = ('full_float32_rgb_hashes_verified', 'full_error_and_support_maps_verified',
    'both_comparisons_recomputed_from_oracle', 'canonical_original_arrays_bit_exact',
    'full_selection_and_arithmetic_verified', 'fresh_source_replay_matches_native_receipt',
    'all_case_bound_files_unchanged')


def canonical_exact(stage, case_path, native):
    for art in ('a', 'b'):
        path = case_path.parent/native['canonical_files'][art]['path']
        with np.load(path, allow_pickle=False) as archive:
            require(len(archive.files) == len(FIELDS) and set(archive.files) == set(FIELDS)
                and all(same_bytes(archive[name], stage['drawings'][art][name]) for name in FIELDS),
                'native canonical archive differs from original GLS fields')


def accepted_pairs(inputs, key, case, prepared, proposals, opaque_bindings):
    references = {name: rows[key] for name, rows in inputs['references'].items()}
    older = iter_accepted_opaque(prepared, case.truth,
        {name: row for name, row in references.items() if name not in ('v25', 'v26')},
        reference_bindings=inputs['reference_bindings'], proposals=proposals,
        opaque_bindings=opaque_bindings, v25_reference=references['v25'])
    return iter_accepted_identity(prepared, older, v26_reference=references['v26'],
        reference_bindings=inputs['reference_bindings'])


def comparison_pixels(key, original, image, supported):
    h, w = supported.shape
    shown = rgb8(image)
    shown[~supported] = [25, 25, 255]
    panel = np.zeros((h+48, 2*w, 3), np.uint8)
    panel[48:, :w], panel[48:, w:] = rgb8(original), shown
    for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'),
            (w+12, 'ORIGINAL-GLS ABLATION (60fps); red = unresolved')):
        cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
    return shown, panel


def aggregate_rows(rows, anchors, worst):
    """Recount the complete independently checked rows, not native status flags."""
    require(len(rows) == 121 and [row['output_index'] for row in rows] == list(range(121))
        and anchors == [dict(source_id=i, original_export_exact=True) for i in range(49)],
        'complete ordered frame and original-source population required')
    totals, statuses = {}, {}
    for label in ('baseline', 'reference'):
        counts = Counter()
        for row in rows:
            counts.update(row[label+'_comparison'])
        totals[label+'_comparison'] = dict(counts)
        reasons = [name for name in FAILURES if counts[name] != 0]
        statuses[label+'_status'] = dict(regression_detected=bool(reasons), regression_reasons=reasons,
            complete_within_error_threshold=counts['current_bad'] == 0 and counts['current_unknown'] == 0)
    reasons = [label+':'+name for label in ('baseline', 'reference')
        for name in statuses[label+'_status']['regression_reasons']]
    maxima = [row['applied_max_error'] for row in rows if row['applied_max_error'] is not None]
    return dict(**totals, **statuses, regression_detected=bool(reasons), regression_reasons=reasons,
        complete_within_error_threshold=statuses['baseline_status']['complete_within_error_threshold'],
        applied_pixel_occurrences=sum(row['applied_pixels'] for row in rows),
        changed_pixel_occurrences=sum(row['changed_pixels'] for row in rows),
        applied_nonzero_error=sum(row['applied_nonzero'] for row in rows),
        applied_bad=sum(row['applied_bad'] for row in rows), applied_max_error=max(maxima) if maxima else None,
        applied_source_anchor_occurrences=sum(row['applied_pixels'] for row in rows if row['coincident_original']),
        coincident_originals_verified=sum(row['coincident_original'] for row in rows),
        full_render_supported=totals['baseline_comparison']['current_unknown'] == 0,
        source_anchors=anchors, worst=worst or dict(maximum=None))


def inspect_case(inputs, pack, key, output, *, prepare=None, pairs=None, math_factory=None):
    """Replay V26 once, check all float32 pixels/maps, then all six actual videos.

    Dependency hooks are for tiny controls. They do not waive the outer all12
    archive closure. Full native float32 RGB is reconstructed and hash-checked;
    it is not falsely described as a saved float32 image archive.
    """
    cv2.setNumThreads(1)
    output = Path(output).resolve()
    proof_path = output/(key+'.json')
    require(not proof_path.exists(), 'fresh independent case proof required')
    case, prepared, proposals, opaque_bindings = (prepare or prepare_trial_case)(
        inputs['cases'][key], inputs['opaque_cases'][key])
    stage = inputs['original_gls_cases'][key]
    contract = stage_contract(stage)
    case_path, native = Path(pack['case_paths'][key]), _plain(pack['reports'][key])
    source_receipt = _plain(pack['source_preflights'][key])
    source_bindings = merge_bindings(prepared.input_bindings, opaque_bindings, stage['bindings'])
    require(contract == _plain(pack['stage_contracts'][key])
        and source_receipt['status'] == 'complete_original_gls_source_preflight'
        and source_receipt['key'] == key and source_receipt['source_ids'] == list(range(49))
        and source_receipt['source_hashes'] == _plain(prepared.fit['source_hashes'])
        and source_receipt['source_roster'] == {str(i): art for i, art in enumerate(prepared.identities)}
        and source_receipt['original_gls'] == contract and source_receipt['target_access'] is False
        and source_receipt['bindings'] == source_bindings
        and source_receipt['inherited_source_replay'] == _plain(prepared.source_report)
        and native['source_replay'] == _plain(prepared.source_report)
        and native['source_hashes'] == _plain(prepared.fit['source_hashes'])
        and native['fixture_kwargs'] == _plain(prepared.fit['fixture_kwargs']),
        'fresh accepted source replay differs from bound native source receipt')
    local = merge_bindings(source_bindings, verify_case_outputs(case_path.parent, native, video_requested=True))
    require(all(pack['bindings'].get(path) == digest for path, digest in local.items()),
        'case replay or native output is absent from the frozen outer binding')
    verify_files(local)
    canonical_exact(stage, case_path, native)
    checker = (math_factory or OriginalGLSReviewMath)(stage['drawings'], outside_known=stage['outside_known'])
    candidate = OriginalGLSAblation(stage['drawings'], outside_known=stage['outside_known'])
    require(_plain(checker.canonical_hashes) == native['original_gls_array_hashes'],
        'independent original canonical snapshot differs')
    frames = (pairs or accepted_pairs)(inputs, key, case, prepared, proposals, opaque_bindings)
    rows, arithmetic, anchors, source_hashes, worst = [], [], [], {}, None
    h, w = prepared.source.screen_shape
    with ExitStack() as stack:
        readers = {}
        for variant in ('exports', 'previews'):
            readers[variant] = {}
            require(set(native[variant]) == {'original', 'result', 'comparison'}, 'all six native videos required')
            for role, item in native[variant].items():
                count, rate = (49, '24') if role == 'original' else (121, '60')
                height, width = (h+48, 2*w) if role == 'comparison' else (h, w)
                require(item['frames'] == count and item['rate'] == rate
                    and item['height'] == height and item['width'] == width and item['codec'] == 'h264'
                    and item['pixel_format'] == ('gbrp' if variant == 'exports' else 'yuv420p'),
                    'native media roles must use the complete fixed clocks and geometry')
                reader = VideoReader(item)
                stack.callback(reader.close)
                readers[variant][role] = reader
        for index, (frame, packet) in enumerate(frames):
            require(index < 121 and packet.accepted.output_index == index, 'complete ordered accepted V26 frames required')
            result = candidate(packet)
            saved = native['frames'][index]
            with np.load(case_path.parent/saved['error_map']['path'], allow_pickle=False) as archive:
                require(len(archive.files) == 2 and set(archive.files) == {'error', 'known'}, 'complete error/support map required')
                error, known = archive['error'], archive['known']
            require(same_bytes(result.supported, known), 'native saved support differs from complete replay')
            checked = checker.review(frame, packet, result.image, known, error, applied=result.applied)
            row, proof = checked['frame'], checked['proof']
            require(row == {name: value for name, value in saved.items() if name != 'error_map'},
                'independent complete frame row differs from native result')
            rows.append(row); arithmetic.append(proof)
            if frame.source_changed:
                anchors.append(dict(source_id=packet.accepted.source_id, original_export_exact=True))
                source_hashes[str(packet.accepted.source_id)] = packet.source_fingerprint
                readers['exports']['original'].take(rgb8(frame.original_rgb))
                readers['previews']['original'].take()
            maximum = row['current_max']
            if maximum is not None and (worst is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(known, error, -1).argmax(), known.shape)
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)],
                    drawing_id=packet.accepted.drawing_id)
            shown, panel = comparison_pixels(key, frame.original_rgb, result.image, known)
            for role, pixels in (('result', shown), ('comparison', panel)):
                readers['exports'][role].take(pixels)
                readers['previews'][role].take()
        require(len(rows) == 121 and source_hashes == _plain(prepared.fit['source_hashes']),
            'complete stream and all49 source fingerprints required')
        media = {variant: {role: reader.finish() for role, reader in values.items()}
            for variant, values in readers.items()}
    summary = aggregate_rows(rows, anchors, worst)
    require(all(native[name] == value for name, value in summary.items()), 'independent native case aggregation differs')
    require(stage_contract(stage) == contract, 'original GLS input stage changed during independent review')
    canonical_exact(stage, case_path, native)
    verify_files(local)
    proof = dict(status='complete_independent_original_gls_case', key=key, frames=rows,
        independent_raw_arithmetic=arithmetic, media=media, summary=summary,
        source_hashes=source_hashes, original_rgb8_frames_verified=49,
        original_anchor_float32_frames_verified=25, native_videos_verified=6,
        original_stage_array_hashes=_plain(checker.canonical_hashes), case_bindings=local,
        **{flag: True for flag in FLAGS}, native_float32_image_archives_claimed=False,
        accepted_v26_replays=1, artifact_free_claim=False)
    output.mkdir(parents=True, exist_ok=True)
    verify_case_proof(None, proof, key, native)
    atomic_json(proof_path, proof, exclusive=True)
    return proof


def verify_case_proof(path, proof, key, native):
    """Require a complete, disk-bound case proof before outer publication."""
    if path is not None:
        require(read(path) == proof, 'case proof differs from its completed disk body')
    require(proof['status'] == 'complete_independent_original_gls_case' and proof['key'] == key
        and type(proof['native_videos_verified']) is int and proof['native_videos_verified'] == 6
        and proof['original_rgb8_frames_verified'] == 49 and proof['original_anchor_float32_frames_verified'] == 25
        and proof['accepted_v26_replays'] == 1 and proof['artifact_free_claim'] is False
        and proof['native_float32_image_archives_claimed'] is False
        and len(proof['frames']) == len(proof['independent_raw_arithmetic']) == 121
        and proof['source_hashes'] == native['source_hashes']
        and proof['original_stage_array_hashes'] == native['original_gls_array_hashes']
        and all(proof[flag] is True for flag in FLAGS), 'complete independent case proof required')
    for index, (row, raw) in enumerate(zip(proof['frames'], proof['independent_raw_arithmetic'], strict=True)):
        require(type(row['output_index']) is int and row['output_index'] == index
            and row == {name: value for name, value in native['frames'][index].items() if name != 'error_map'}
            and raw['output_index'] == index and raw['source_id'] == row['source_id']
            and raw['drawing_id'] == row['drawing_id']
            and raw['expected_image_sha256'] == raw['actual_image_sha256'] == row['current_sha256']
            and raw['expected_support_sha256'] == raw['actual_support_sha256'] == row['support_sha256']
            and raw['expected_error_sha256'] == raw['actual_error_sha256']
            and raw['expected_applied_mask_sha256'] == row['applied_mask_sha256']
            and raw['selected_pixels_verified'] == row['applied_pixels']
            and raw['screen_pixels_verified'] == row['baseline_comparison']['total_screen_pixels']
            and raw['original_anchor_exact'] is (index % 5 == 0)
            and raw['anchor_arithmetic_used'] is False and raw['target_or_error_used_for_selection'] is False
            and raw['applied_mask_supplied'] is True
            and all(raw[name] is True for name in ('full_selection_verified', 'selected_arithmetic_verified',
                'accepted_support_exact', 'nonselected_rgb_exact', 'error_maps_verified')),
            'independent full-frame arithmetic proof is incomplete or differs')
    expected = aggregate_rows(proof['frames'], proof['summary']['source_anchors'], proof['summary']['worst'])
    require(expected == proof['summary'] and all(native[name] == value for name, value in expected.items()),
        'independent aggregate proof differs from all121 frame rows')
    require(set(proof['media']) == {'exports', 'previews'}, 'all six decoded video proofs required')
    for variant, roles in proof['media'].items():
        require(set(roles) == {'original', 'result', 'comparison'}, 'all three media roles required')
        for role, item in roles.items():
            saved = native[variant][role]
            require(item == dict(frames=saved['frames'], decoded_pixel_sha256=saved['decoded_pixel_sha256'],
                exact_rational_clock=True), 'decoded video proof differs from native bound pixels or clock')
    verify_files(proof['case_bindings'])


def run(args, *, input_loader=None, inspector=None, binder=None):
    started, output = time.monotonic(), Path(args.out).resolve()
    require(not output.exists(), 'fresh independent original GLS review output required')
    trial_path = Path(args.trial).resolve()/'report.json'
    verify_files({str(trial_path): args.trial_sha256})
    require(read(trial_path)['status'] == 'complete_all12_original_gls_supported_ablation',
        'complete all12 native trial required before expensive accepted loading')
    inputs = (input_loader or load_inputs)()
    pack = (binder or bind_trial)(args.trial, args.trial_sha256, inputs)
    plan = native_resource_plan(inputs)
    plan.update(output_planning_bytes=MAX_OUTPUT, original_stage_review=True, fresh_all12_source_pass_before_targets=False)
    require(plan['peak_planning_bytes'] <= MAX_MEMORY and shutil.disk_usage(output.parent).free >= MAX_OUTPUT,
        'independent review memory or disk planning refusal')
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(pack['producers']) | NEW_PRODUCERS)
    require(all(producers[name] == digest for name, digest in pack['producers'].items()),
        'native producer changed before independent review freeze')
    bindings = merge_bindings(pack['bindings'],
        {str(ROOT/name): digest for name, digest in producers.items()},
        {str(output/'producers'/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    frozen = output/'inputs-frozen.json'
    atomic_json(frozen, dict(status='all12_native_source_graphs_and_outputs_bound_before_review_replay',
        trial=str(pack['trial']), trial_report_sha256=args.trial_sha256, bindings=bindings,
        resource_plan=plan, accepted_input_loader_calls=1,
        reviewer_fresh_sources_replayed_per_case=True, reviewer_fresh_all12_sources_before_first_target=False), exclusive=True)
    bindings = merge_bindings(bindings, {str(frozen): sha(frozen)})
    results, outputs = {}, {}
    for key in sorted(inputs['cases']):
        proof = (inspector or inspect_case)(inputs, pack, key, output)
        path = output/(key+'.json')
        verify_case_proof(path, proof, key, _plain(pack['reports'][key]))
        require(all(bindings.get(name) == digest for name, digest in proof['case_bindings'].items()),
            'case proof introduced an unbound source or native output')
        outputs[str(path)] = sha(path)
        counts = proof['summary']
        results[key] = dict(path=str(path), sha256=sha(path),
            applied_pixels=counts['applied_pixel_occurrences'], changed_pixels=counts['changed_pixel_occurrences'],
            applied_bad=counts['applied_bad'], current_bad=counts['baseline_comparison']['current_bad'],
            current_unknown=counts['baseline_comparison']['current_unknown'], regression_detected=counts['regression_detected'])
        print(key, 'all121 float32/maps and six videos independently verified', flush=True)
    validate_pack(results)
    failures = [key for key, item in results.items() if item['regression_detected']]
    require(failures == list(pack['summary']['regression_failed_cases']), 'independent all12 regression population differs')
    verify_files(merge_bindings(bindings, outputs))
    verify_producers(output, producers)
    report = dict(status='complete_independent_original_gls_native_review', trial=str(pack['trial']),
        trial_report_sha256=args.trial_sha256, cases=results, cases_with_regressions=failures,
        full_float32_frames_verified=1452, error_support_maps_verified=1452, native_videos_verified=72,
        original_rgb8_frames_verified=588, coincident_original_float32_frames_verified=300,
        original_gls_models_verified=24, canonical_arrays_verified=120, accepted_v26_case_replays=12,
        inherited_prepare_source_passes_per_case=10, accepted_input_loader_calls=1,
        all_native_source_graphs_bound_before_review=True, reviewer_fresh_all12_sources_before_first_target=False,
        independent_chunked_original_gls_arithmetic=True, all_bound_files_unchanged=True,
        bindings=merge_bindings(bindings, outputs), resource_plan=plan,
        artifact_free_claim=False, automatically_promoted=False, elapsed_seconds=time.monotonic()-started,
        limitations=['Supplied backgrounds, visibility, artwork IDs and integer transforms, not automatic anime decomposition.',
            'Native all12 source-first graph is bound before review; fresh source replay is performed per reviewed case.',
            'Native float32 RGB is reconstructed and hash-checked, not read from nonexistent float32 image archives.',
            'Lossless RGB8 is compared to checked pixels; lossy previews are checked against bound decoded hashes and clocks.',
            'Passing consistency review does not imply zero reconstruction error, no unsupported regions, or artifact-free output.'])
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--trial-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
