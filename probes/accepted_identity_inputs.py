"""Accepted V26 metadata layered on unchanged inherited archive validation."""
from fractions import Fraction
from pathlib import Path

from probes import identity_trial_inputs as previous
from probes import run_composite_identity_trial as accepted_runner
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_regression import REGRESSION_POLICY
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.review_bucket_pack import SCENES
from probes.run_bucket_regression import verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = ROOT/'work/regression/runs/v26-composite-identity-v1'
PREVIOUS = previous.ACCEPTED
INDEPENDENT = ROOT/'work/regression/v26-diagnostics/independent-v1/report.json'
PINS = {
    str(ACCEPTED/'review/report.json'): '57058ebe3ec49824b1db55f9850e2b6384a421c26bba45efbc383351f5b928dd',
    str(INDEPENDENT): '9253b63e6615aec6df8bb4165770efa3da9ce8c962e328ac3453bdc3141386cb',
}
PROTOCOL = 'probes/accepted_identity_inputs_protocol.md'
NEW_PRODUCERS = {'probes/accepted_identity_inputs.py', 'eval/test_accepted_identity_inputs.py', PROTOCOL}
NATIVE_NEW_PRODUCERS = frozenset(accepted_runner.NEW_PRODUCERS)
REVIEW_EXTRA_PRODUCERS = {
    'work/regression/v26-diagnostics/review.py', 'work/regression/v26-diagnostics/test_review.py',
    'work/regression/v26-diagnostics/PROTOCOL.md', 'work/regression/v26-diagnostics/source_identity_review.py',
    'probes/review_bucket_pack.py', 'work/regression/v24-diagnostics/verify_all_exports.py',
    'work/regression/v24-diagnostics/test_verify_all_exports.py',
    'work/regression/runs/v16-context-v1/reels/assemble_reels.py', 'tools/playback.py',
    'eval/test_bucket_pack_review.py', 'work/regression/v25-diagnostics/review.py',
    'work/regression/v25-diagnostics/test_review.py',
}
REVIEW_POLICY = dict(schema='independent_composite_identity_review_v1',
    population='all twelve cases and1452 output maps',
    source_eligibility='all49 bound originals, art, integer position, bitwise B and visibility',
    all_originals_frozen_before_each_case_query_context=True,
    source_anchor_eligibility='whole actual observed original',
    intermediate_eligibility='same held drawing/position, same B bits, both unoccluded',
    exact_added_error_required_for_clean_and_grain=True,
    full_float32_current_rgb_hashes_must_equal_v25=True,
    unexpected_rgb_change_requires_explicit_float32_replay=True,
    original_anchor_and_intermediate_counts_separate=True,
    actual_lossless_result_pixels_checked_against_v25_plus_original_copies=True,
    all49_decoded_originals_checked_against_bound_source_pixels=True,
    all72_video_clocks_and_current_only_reels_required=True,
    target_render_called=False, error_driven_mask_selection=False)
_require, _subset, _bound_read = previous._require, previous._subset, previous._bound_read


def _source_closure(inputs, native, independent):
    bindings = independent['bindings']
    design_path, marker_path = ACCEPTED/'suite-design.json', ACCEPTED/'all-sources-replayed.json'
    audit_path = ACCEPTED/'review/audit-inputs-frozen.json'
    design, marker, audit = (_bound_read(path, bindings) for path in (design_path, marker_path, audit_path))
    validate_pack(marker['cases'])
    _require(design['cases'] == sorted(inputs['cases'])
        and design['status'] == 'frozen_before_source_replay_or_query'
        and design['all_twelve_candidates_fixed_before_target'] is True
        and design['accepted_run'] == str(PREVIOUS)
        and design['input_bindings'] == inputs['bindings']
        and design['corpus_sha256'] == inputs['corpus_sha256'] == native['corpus_sha256'],
        'V26 design differs from complete inherited accepted V25 inputs')
    _require(marker['status'] == 'complete_before_any_query'
        and marker['original_replay_occurrences'] == 5880 and marker['all49_originals_all12_cases'] is True
        and marker['suite_design_sha256'] == sha(design_path)
        and audit['status'] == 'frozen_before_any_query' and audit['all_twelve_sources_replayed'] is True
        and audit['video_requested'] is True and audit['reference_files'] == inputs['reference_bindings']
        and native['audit_inputs_sha256'] == sha(audit_path)
        and native['policy'] == design['policy'] == marker['policy'] == audit['policy'] == accepted_runner.POLICY
        and native['regression_policy'] == audit['regression_policy'] == REGRESSION_POLICY
        and design['producers'] == audit['producers'], 'V26 prospective source/audit policy differs')
    expected = merge_bindings(inputs['bindings'], {str(design_path): sha(design_path), str(marker_path): sha(marker_path)})
    for key, item in marker['cases'].items():
        path = ACCEPTED/'source-preflight'/(key+'.json')
        old_path = PREVIOUS/'source-preflight'/(key+'.json')
        old = _bound_read(old_path, inputs['bindings'])
        row = _bound_read(path, bindings)
        _require(item['path'] == str(path) and item['sha256'] == bindings.get(str(path)) and item['report'] == row
            and {k: v for k, v in row.items() if k != 'elapsed_seconds'}
                == {k: v for k, v in old.items() if k != 'elapsed_seconds'}
            and row['key'] == key and row['status'] == 'complete_source_only_replay'
            and row['query_target_access'] is False and row['original_frames_per_pass'] == 49
            and row['inherited_passes'] == 7 and row['opaque_passes'] == 3,
            'V26 source preflight differs from complete bound V25 original evidence')
        expected = merge_bindings(expected, {str(path): item['sha256']})
    _require(audit['files'] == expected, 'complete V26 audit input closure differs')
    producers = design['producers']
    _require(set(producers) == set(inputs['producers']) | NATIVE_NEW_PRODUCERS,
        'complete V26 native producer roster differs')
    _subset(inputs['producers'], producers, 'V26 inherited producer bytes differ')
    snapshots = ACCEPTED/'producers'
    _require({str(p.relative_to(snapshots)) for p in snapshots.rglob('*') if p.is_file()} == set(producers),
        'V26 native snapshot roster differs')
    verify_producers(ACCEPTED, producers)
    return merge_bindings(expected, producer_bindings(ACCEPTED, producers),
        {str(audit_path): native['audit_inputs_sha256']}), producers


def _references(inputs, native, independent):
    references, outputs = {}, {}
    for key in sorted(inputs['cases']):
        item = native['cases'][key]
        path = ACCEPTED/'review'/key/'report.json'
        report = _bound_read(path, independent['bindings'])
        _require(item['report_path'] == key+'/report.json' and item['report_sha256'] == sha(path)
            and report['scene_id']+'-'+report['condition'] == key
            and report['policy'] == accepted_runner.POLICY and report['regression_policy'] == REGRESSION_POLICY
            and report['corpus_sha256'] == inputs['corpus_sha256']
            and report['fixture_kwargs'] == inputs['cases'][key][7]['fixture_kwargs']
            and report['source_hashes'] == inputs['cases'][key][7]['source_hashes']
            and report['clock'] == dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121)
            and all(item[name] == report[name] for name in previous.PACK_FIELDS)
            and report['added_nonzero_error'] == 0 and report['added_exactness_failed'] is False
            and report['regression_detected'] is False and report['regression_reasons'] == []
            and all(report[name] is True for name in ('canonical_coefficients_unchanged',
                'accepted_supported_output_exact', 'grain_supported_pixels_unchanged',
                'all49_original_sources_verified', 'all121_accepted_frames_consumed',
                'candidate_received_only_identity_view', 'eligibility_independently_recounted', 'added_original_bits_verified')),
            'V26 complete native case acceptance differs')
        _require([row['source_id'] for row in report['source_anchors']] == list(range(49))
            and all(row['original_exact'] is True for row in report['source_anchors']),
            'V26 all49 original preservation registry differs')
        outputs = merge_bindings(outputs, verify_case_outputs(path.parent, report, video_requested=True))
        old = inputs['references']['v25'][key][1]
        _require(len(old['frames']) == 121, 'complete inherited V25 frame hashes required')
        for index, row in enumerate(report['frames']):
            _require(row['output_index'] == index and row['source_id'] == index*24//60
                and row['drawing_id'] == inputs['cases'][key][1]['source_roster'][str(row['source_id'])]
                and row['coincident_original'] is (index % 5 == 0)
                and row['current_sha256'] == row['accepted_sha256'] == old['frames'][index]['current_sha256']
                and row['accepted_support_sha256'] == old['frames'][index]['support_sha256'],
                'V26 original clock or full RGB/V25 support hash relationship differs')
        references[key] = path, report
    _require(outputs == native['verified_output_bindings'], 'complete V26 native output closure differs')
    return references, outputs


def _reviewer_closure(independent, required, producers):
    bindings = independent['bindings']
    frozen_path = INDEPENDENT.parent/'inputs-frozen.json'
    frozen = _bound_read(frozen_path, bindings)
    _require(frozen['status'] == 'bound_before_postrender_recount'
        and frozen['review'] == str(ACCEPTED/'review') and frozen['reference'] == str(PREVIOUS/'review'),
        'V26 independent pre-recount freeze differs')
    _subset(required, frozen['bindings'], 'V26 independent pre-recount freeze omitted complete native closure')
    _subset(frozen['bindings'], bindings, 'V26 independent frozen bytes differ')
    path = INDEPENDENT.parent.parent/'reviewer-policy-v1/verifier-frozen.json'
    verifier = _bound_read(path, bindings)
    _require(verifier['status'] == 'frozen_before_complete_native_outputs'
        and verifier['frozen_before_any_native_frame'] is True and verifier['run'] == str(ACCEPTED)
        and verifier['cases'] == sorted(independent['cases'])
        and verifier['expected_maps'] == 1452 and verifier['expected_videos'] == 72 and verifier['expected_reels'] == 2
        and verifier['review_policy'] == independent['review_policy'] == REVIEW_POLICY
        and set(verifier['executables']) == {'ffmpeg', 'ffprobe'}, 'prospective V26 reviewer contract differs')
    _subset(verifier['bindings'], frozen['bindings'], 'V26 reviewer producer closure omitted')
    snapshots = path.parent/'producers'
    expected = {}
    for name in set(producers) | REVIEW_EXTRA_PRODUCERS:
        source, copied = str(ROOT/name), str(snapshots/name)
        digest = verifier['bindings'].get(source)
        _require(digest is not None and verifier['bindings'].get(copied) == digest,
            'V26 reviewer producer or corresponding snapshot omitted')
        expected[copied] = digest
    _require(verifier['snapshots'] == expected
        and {str(p) for p in snapshots.rglob('*') if p.is_file()} == set(expected),
        'complete V26 reviewer snapshot registry differs')
    for tool in verifier['executables'].values():
        _require(tool['path'] in verifier['bindings'], 'V26 reviewer executable binding omitted')


def _map_review(independent, references, inputs):
    for key, item in independent['cases'].items():
        path = INDEPENDENT.parent/(key+'.json')
        _require(item['path'] == path.name and item['sha256'] == independent['bindings'].get(str(path)),
            'V26 independent map-review case binding differs')
        detail, report = _bound_read(path, independent['bindings']), references[key][1]
        _require(detail['scene_id']+'-'+detail['condition'] == key
            and detail['frames_verified'] == 121 and [r['output_index'] for r in detail['frames']] == list(range(121))
            and detail['reference_counts'] == report['reference_comparison']
            and detail['baseline_counts_report_aggregation_only'] == report['baseline_comparison']
            and detail['added_by_time'] == report['added_by_time'] and detail['added_max_error'] == report['added_max_error']
            and detail['added_nonzero_error'] == 0 and detail['strict_added_exactness_failed'] is False
            and detail['regression_detected'] is False and detail['independent_identity_checks_failed'] is False
            and detail['explicit_float32_replay_required'] is False
            and all(detail[name] == [] for name in ('unexpected_rgb_hash_frames', 'eligibility_mismatch_frames',
                'full_error_map_change_frames', 'lossless_pixel_mismatch_frames'))
            and all(detail[name] is True for name in ('canonical_array_bytes_equal',
                'errors_outside_added_support_byte_equal', 'all_full_rgb_hashes_equal_to_v25',
                'lossless_pixels_checked', 'all49_original_fingerprints_verified'))
            and detail['reported_source_anchor_flags_checked'] == 49
            and detail['coincident_source_rgb_hashes_matched'] == 25
            and detail['independent_original_source_passes'] == 2 and detail['original_rgb8_frames_verified'] == 49
            and detail['lossless_result_pairs_verified'] == 121, 'V26 independent original/map/pixel acceptance differs')
        for index, frame in enumerate(detail['frames']):
            row = report['frames'][index]
            _require(frame['source_fingerprint'] == inputs['cases'][key][7]['source_hashes'][str(row['source_id'])]
                and frame['added_pixels'] == frame['expected_added_pixels'] == row['added_pixels']
                and frame['added_nonzero_error'] == row['added_nonzero'] == 0
                and frame['added_max_error'] == row['added_max_error']
                and frame['eligibility_mismatch_pixels'] == frame['lossless_pixel_mismatches'] == 0
                and frame['full_rgb_hash_equal_to_v25'] is True
                and frame['errors_outside_added_support_byte_equal'] is True
                and (index % 5 != 0 or frame['original_rgb_sha256'] == row['current_sha256']),
                'V26 independent per-frame source/eligibility/pixel relation differs')


def verify_media_receipts(independent, references, *, accepted, independent_path):
    """Verify complete version-bound decode/reel metadata without invoking codecs."""
    bindings = independent['bindings']
    path = independent_path.parent/'all-exports/report.json'
    _require(independent['exports'] == dict(path=str(path), sha256=bindings.get(str(path)),
        videos_verified=72, decoded_frames_verified=6984), 'independent all72 export binding differs')
    exports = _bound_read(path, bindings)
    _require(exports['status'] == 'complete' and exports['videos_verified'] == 72
        and exports['decoded_frames_verified'] == 6984 and len(exports['videos']) == 72
        and exports['every_video_fully_decoded'] is True and exports['every_frame_exact_clock_and_dimensions'] is True,
        'complete all72 decoded export receipt required')
    seen, total = set(), 0
    for item in exports['videos']:
        detail_path = inside(item['path'], path.parent)
        _require(bindings.get(str(detail_path)) == item['sha256'], 'video detail binding differs')
        record = _bound_read(detail_path, bindings)
        key, role, variant = record['case'], record['role'], record['variant']
        identity = key, role, variant
        _require(key in references and role in ('original', 'result', 'comparison')
            and variant in ('exports', 'previews') and identity not in seen
            and detail_path.name == key+'-'+role+'-'+variant+'.json', 'unique complete video population differs')
        seen.add(identity)
        source = references[key][1][variant][role]
        count, rate = (49, 24) if role == 'original' else (121, 60)
        width, height = (3840, 1128) if role == 'comparison' else (1920, 1080)
        decoded = record['decoded']
        _require(record['path'] == source['path'] and record['file_sha256'] == source['file_sha256']
            and bindings.get(record['path']) == record['file_sha256'] and item['frames'] == count
            and record['spec'] == dict(width=width, height=height, frames=count, rate=rate,
                codec='h264', pixel_format='gbrp' if variant == 'exports' else 'yuv420p')
            and decoded['frames'] == count and decoded['rate'] == str(rate)
            and decoded['width'] == width and decoded['height'] == height
            and decoded['duration_rational'] == str(Fraction(count, rate))
            and decoded['exact_rational_timestamps'] == [str(Fraction(i, rate)) for i in range(count)]
            and decoded['full_decode_count_matches'] is True and decoded['all_frame_dimensions_match'] is True,
            'video accepted source or complete rational clock differs')
        total += count
    _require(total == 6984, 'complete decoded frame population differs')
    path = accepted/'reels/report.json'
    _require(independent['reels']['path'] == str(path)
        and independent['reels']['sha256'] == bindings.get(str(path)), 'current-only reel binding differs')
    reels, frozen = _bound_read(path, bindings), _bound_read(path.parent/'inputs-frozen.json', bindings)
    _require(reels['status'] == 'complete' and reels['current_candidate_only'] is True
        and reels['complete_decoded_pixel_equality'] is True and reels['scene_order'] == list(SCENES)
        and reels['outputs'] == independent['reels']['outputs'] and set(reels['outputs']) == {'clean', 'grain'}
        and frozen['status'] == 'frozen' and frozen['scene_order'] == list(SCENES)
        and set(frozen['sources']) == {'clean', 'grain'}, 'complete current-only reel receipt differs')
    for condition, reel in reels['outputs'].items():
        _require(len(reel['segments']) == 6, 'all six reel segments required')
        sources = []
        for index, scene in enumerate(SCENES):
            key = scene+'-'+condition
            source = references[key][1]['previews']['comparison']
            sources.append(dict(scene_id=scene, case_id=key, path=source['path'], file_sha256=source['file_sha256'],
                expected_decoded_pixel_sha256=source['decoded_pixel_sha256']))
            segment = reel['segments'][index]
            _require(segment['scene_id'] == scene and segment['frames'] == 121
                and segment['first_output_frame'] == index*121 and segment['last_output_frame'] == (index+1)*121-1
                and segment['input_pixel_sha256'] == segment['output_pixel_sha256'] == source['decoded_pixel_sha256']
                and segment['all_frames_array_equal'] is True and segment['matches_completed_review_pixel_hash'] is True,
                'reel segment does not bind this accepted version')
        _require(frozen['sources'][condition] == sources and reel['frames'] == 726 and reel['rate'] == '60'
            and reel['duration_rational'] == '121/10'
            and reel['exact_timestamps'] == [str(Fraction(i, 60)) for i in range(726)]
            and reel['all_frames_array_equal'] is True and reel['exact_rational_timestamps'] is True
            and reel['input_pixel_sha256'] == reel['output_pixel_sha256'] and reel['reencoded'] is False
            and reel['path'] == str(path.parent/(condition+'-six-comparison-preview.mp4'))
            and bindings.get(reel['path']) == reel['file_sha256']
            and str(path.parent/(condition+'-six.ffconcat')) in bindings
            and _bound_read(path.parent/(condition+'-verification.json'), bindings) == reel,
            'complete reel source/clock/output closure differs')


def load_trial_inputs():
    """Authenticate accepted V26 and return prior inputs plus references['v26'].

    No source factory, query provider, renderer or codec is invoked. Inherited
    V25 loaders retain their own archived-schema checks; no globals or accepted
    reference paths are reassigned to make old version-specific checks apply.
    Those inherited checks decode bound accepted error/support, canonical and
    prior-evidence arrays. This new V26 layer adds no array decoding.
    """
    native = previous.previous.require_pin(ACCEPTED/'review/report.json', PINS)
    independent = previous.previous.require_pin(INDEPENDENT, PINS)
    inputs = previous.load_trial_inputs()
    validate_pack(inputs['cases']); validate_pack(native['cases']); validate_pack(independent['cases'])
    _require(set(inputs['references']) == {'v16', 'v21', 'v23', 'v24', 'v25'}
        and native['status'] == 'complete' and native['candidate'] == str(ACCEPTED)
        and native['reference'] == str(PREVIOUS/'review')
        and native['cases_with_regressions'] == [] and native['cases_with_nonexact_additions'] == [],
        'complete independently accepted V26 reference differs')
    _require(independent['status'] == 'complete' and independent['review'] == str(ACCEPTED/'review')
        and independent['reference'] == str(PREVIOUS/'review')
        and all(independent[name] == [] for name in ('cases_with_regressions', 'cases_with_nonzero_added_error',
            'cases_with_independent_identity_failures'))
        and all(independent[name] is True for name in ('all_added_support_exact', 'quality_passed',
            'all_bound_files_unchanged', 'all_full_rgb_hashes_equal_to_v25',
            'eligibility_regenerated_from_complete_bound_originals', 'all_lossless_result_pixels_match_v25_plus_original_copies'))
        and independent['explicit_float32_replay_required'] is False
        and independent['frames_verified'] == 1452 and independent['canonical_arrays_verified'] == 144
        and independent['coincident_original_rgb_hashes_verified'] == 300
        and independent['full_float32_rgb_hash_comparisons'] == 1452
        and independent['independent_original_fingerprints_verified'] == 588
        and independent['decoded_original_frames_against_sources_verified'] == 588
        and independent['lossless_result_pairs_verified'] == 1452, 'complete V26 independent acceptance required')
    source_bindings, producers = _source_closure(inputs, native, independent)
    references, outputs = _references(inputs, native, independent)
    required = merge_bindings(source_bindings, outputs,
        {str(ACCEPTED/'review/report.json'): PINS[str(ACCEPTED/'review/report.json')]})
    _subset(required, independent['bindings'], 'V26 independent proof omitted complete native closure')
    _reviewer_closure(independent, required, producers)
    _map_review(independent, references, inputs)
    verify_media_receipts(independent, references, accepted=ACCEPTED, independent_path=INDEPENDENT)
    bindings = merge_bindings(inputs['bindings'], required, independent['bindings'], PINS)
    verify_files(bindings)
    return dict(inputs, references=dict(inputs['references'], v26=references),
        reference_bindings=merge_bindings(inputs['reference_bindings'], outputs,
            {str(ACCEPTED/'review/report.json'): PINS[str(ACCEPTED/'review/report.json')]}),
        bindings=bindings, producers=merge_bindings(inputs['producers'], producers))
