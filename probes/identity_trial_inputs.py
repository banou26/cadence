"""Fixed accepted-V25 inputs for the prospective composite identity trial."""
from fractions import Fraction
from pathlib import Path

from probes import opaque_trial_inputs as previous
from probes import run_opaque_component_trial as accepted_runner
from probes.audit_null_component_regression import verify_case_outputs
from probes.audit_regression import REGRESSION_POLICY, verify_reference
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.review_bucket_pack import SCENES
from probes.run_bucket_regression import verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = ROOT/'work/regression/runs/v25-clean-opaque-prior-v1'
INDEPENDENT = ROOT/'work/regression/v25-diagnostics/independent-v1/report.json'
PINS = {
    str(ACCEPTED/'review/report.json'): '95d313ff6057851d011a236b3d77ef320ee0a006c08779145c183d90adfbcbc6',
    str(INDEPENDENT): '740ea071c053a12077882643a22ce52e6d09422bdd2aed9c41a246cce2a06eb2',
}
PACK_FIELDS = ('baseline_comparison', 'reference_comparison', 'regression_detected',
    'regression_reasons', 'full_render_supported', 'worst', 'added_pixel_occurrences',
    'added_nonzero_error', 'added_max_error', 'added_exactness_failed',
    'added_source_anchor_occurrences', 'added_intermediate_occurrences')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _subset(required, bound, message):
    _require(all(bound.get(path) == digest for path, digest in required.items()), message)


def _bound_read(path, bindings):
    path = Path(path).resolve()
    _require(str(path) in bindings and sha(path) == bindings[str(path)],
        'accepted child artifact missing or changed: '+str(path))
    return read(path)


def _source_closure(inputs, native):
    design_path = ACCEPTED/'suite-design.json'
    marker_path = ACCEPTED/'all-sources-replayed.json'
    audit_path = ACCEPTED/'review/audit-inputs-frozen.json'
    design, marker, audit = map(read, (design_path, marker_path, audit_path))
    validate_pack(marker['cases'])
    _require(design['cases'] == sorted(inputs['cases'])
        and design['status'] == 'frozen_before_source_replay_or_query'
        and design['all_twelve_candidates_fixed_before_target'] is True
        and design['accepted_run'] == str(previous.ACCEPTED)
        and design['source_collection'] == str(previous.COLLECTION)
        and design['input_bindings'] == inputs['bindings']
        and design['corpus_sha256'] == inputs['corpus_sha256'] == native['corpus_sha256'],
        'V25 design differs from the complete inherited acceptance/source closure')
    _require(marker['status'] == 'complete_before_any_query'
        and marker['original_replay_occurrences'] == 5880
        and marker['all49_originals_all12_cases'] is True
        and marker['suite_design_sha256'] == sha(design_path)
        and audit['status'] == 'frozen_before_any_query'
        and audit['all_twelve_sources_replayed'] is True and audit['video_requested'] is True
        and audit['reference_files'] == inputs['reference_bindings']
        and native['audit_inputs_sha256'] == sha(audit_path)
        and native['policy'] == design['policy'] == marker['policy'] == audit['policy'] == accepted_runner.POLICY
        and native['regression_policy'] == audit['regression_policy'] == REGRESSION_POLICY
        and design['producers'] == audit['producers'], 'V25 prospective source/audit contract differs')
    expected = merge_bindings(inputs['bindings'],
        {str(design_path): sha(design_path), str(marker_path): sha(marker_path)})
    for key, item in marker['cases'].items():
        path = ACCEPTED/'source-preflight'/(key+'.json')
        row, original = item['report'], inputs['cases'][key]
        evidence_item = inputs['opaque_cases'][key]
        evidence_path = Path(evidence_item['report_path']).resolve()
        evidence = _bound_read(evidence_path, inputs['bindings'])
        evidence_bindings = {str(evidence_path): evidence_item['report_sha256']}
        for roles in evidence['files'].values():
            for role in (roles['evidence'], roles['report']):
                evidence_bindings[str(inside(role['path'], evidence_path.parent))] = role['sha256']
        _require(item['path'] == str(path) and sha(path) == item['sha256'] and read(path) == row
            and row['status'] == 'complete_source_only_replay' and row['key'] == key
            and row['query_target_access'] is False and row['original_frames_per_pass'] == 49
            and row['inherited_passes'] == 7 and row['opaque_passes'] == 3
            and row['source_hashes'] == original[7]['source_hashes']
            and row['source_roster'] == original[1]['source_roster']
            and row['evidence_bindings'] == evidence_bindings
            and row['proposal_pixels'] == {art: detail['proposal_pixels']
                for art, detail in evidence_item['summaries'].items()}, 'V25 complete original-only preflight differs')
        _subset(evidence_bindings, inputs['bindings'], 'V25 source evidence absent from inherited bindings')
        expected = merge_bindings(expected, {str(path): item['sha256']})
    _require(audit['files'] == expected, 'V25 complete audit input closure differs')
    producers = design['producers']
    _require(set(producers) == set(inputs['producers']) | accepted_runner.NEW_PRODUCERS,
        'V25 producer roster differs')
    _subset(inputs['producers'], producers, 'V25 inherited producer bytes differ')
    snapshots = ACCEPTED/'producers'
    _require({str(path.relative_to(snapshots)) for path in snapshots.rglob('*') if path.is_file()}
        == set(producers), 'V25 producer snapshot registry differs')
    verify_producers(ACCEPTED, producers)
    return merge_bindings(expected, producer_bindings(ACCEPTED, producers),
        {str(audit_path): native['audit_inputs_sha256']}), producers


def _map_review(independent, references):
    validate_pack(independent['cases'])
    bindings = independent['bindings']
    for key, item in independent['cases'].items():
        path = INDEPENDENT.parent/(key+'.json')
        _require(item['path'] == path.name and bindings.get(str(path)) == item['sha256'],
            'independent map-review case registry differs')
        detail, report = _bound_read(path, bindings), references[key][1]
        _require(detail['scene_id']+'-'+detail['condition'] == key
            and detail['frames_verified'] == 121 and len(detail['frames']) == 121
            and [row['output_index'] for row in detail['frames']] == list(range(121))
            and detail['reference_counts'] == report['reference_comparison']
            and detail['baseline_counts_report_aggregation_only'] == report['baseline_comparison']
            and detail['added_by_time'] == report['added_by_time']
            and detail['added_max_error'] == report['added_max_error']
            and detail['added_nonzero_error'] == 0
            and detail['strict_added_exactness_failed'] is False and detail['regression_detected'] is False
            and detail['canonical_array_bytes_equal'] is True
            and detail['errors_outside_added_support_byte_equal'] is True
            and detail['reported_source_anchor_flags_checked'] == 49
            and detail['coincident_source_rgb_hashes_matched'] == 25
            and detail['grain_maps_and_recorded_rgb_hashes_unchanged'] is (report['condition'] == 'grain'),
            'independent V25 map acceptance differs from native case')


def _media_review(independent, references):
    bindings = independent['bindings']
    path = INDEPENDENT.parent/'all-exports/report.json'
    item = independent['exports']
    _require(item == dict(path=str(path), sha256=bindings.get(str(path)),
        videos_verified=72, decoded_frames_verified=6984), 'independent video report binding differs')
    exports = _bound_read(path, bindings)
    _require(exports['status'] == 'complete' and exports['videos_verified'] == 72
        and exports['decoded_frames_verified'] == 6984 and len(exports['videos']) == 72
        and exports['every_video_fully_decoded'] is True
        and exports['every_frame_exact_clock_and_dimensions'] is True, 'all72 video acceptance required')
    seen, total = set(), 0
    for item in exports['videos']:
        record_path = inside(item['path'], path.parent)
        _require(bindings.get(str(record_path)) == item['sha256'], 'video detail binding differs')
        record = _bound_read(record_path, bindings)
        key, role, variant = record['case'], record['role'], record['variant']
        identity = key, role, variant
        _require(key in references and role in ('original', 'result', 'comparison')
            and variant in ('exports', 'previews') and identity not in seen
            and record_path.name == key+'-'+role+'-'+variant+'.json', 'video population differs')
        seen.add(identity)
        source = references[key][1][variant][role]
        count, rate = (49, 24) if role == 'original' else (121, 60)
        width, height = (3840, 1128) if role == 'comparison' else (1920, 1080)
        expected_spec = dict(width=width, height=height, frames=count, rate=rate,
            codec='h264', pixel_format='gbrp' if variant == 'exports' else 'yuv420p')
        decoded = record['decoded']
        _require(record['path'] == source['path'] and record['file_sha256'] == source['file_sha256']
            and bindings.get(record['path']) == record['file_sha256']
            and record['spec'] == expected_spec and item['frames'] == count
            and decoded['frames'] == count and decoded['rate'] == str(rate)
            and decoded['width'] == width and decoded['height'] == height
            and decoded['duration_rational'] == str(Fraction(count, rate))
            and decoded['exact_rational_timestamps'] == [str(Fraction(i, rate)) for i in range(count)]
            and decoded['full_decode_count_matches'] is True and decoded['all_frame_dimensions_match'] is True,
            'video source/clock/decoded acceptance differs')
        total += count
    _require(total == 6984, 'complete decoded video frame population differs')
    reel_path = ACCEPTED/'reels/report.json'
    _require(independent['reels']['path'] == str(reel_path)
        and independent['reels']['sha256'] == bindings.get(str(reel_path)), 'reel report binding differs')
    reels = _bound_read(reel_path, bindings)
    frozen = _bound_read(reel_path.parent/'inputs-frozen.json', bindings)
    _require(reels['status'] == 'complete' and reels['current_candidate_only'] is True
        and reels['complete_decoded_pixel_equality'] is True and reels['scene_order'] == list(SCENES)
        and set(reels['outputs']) == {'clean', 'grain'}
        and reels['outputs'] == independent['reels']['outputs']
        and frozen['status'] == 'frozen' and frozen['scene_order'] == list(SCENES)
        and set(frozen['sources']) == {'clean', 'grain'}, 'complete current-only reel acceptance differs')
    for condition, reel in reels['outputs'].items():
        expected_sources = []
        for index, scene in enumerate(SCENES):
            key = scene+'-'+condition
            source = references[key][1]['previews']['comparison']
            expected_sources.append(dict(scene_id=scene, case_id=key, path=source['path'],
                file_sha256=source['file_sha256'], expected_decoded_pixel_sha256=source['decoded_pixel_sha256']))
            segment = reel['segments'][index]
            _require(segment['scene_id'] == scene and segment['frames'] == 121
                and segment['first_output_frame'] == index*121 and segment['last_output_frame'] == (index+1)*121-1
                and segment['input_pixel_sha256'] == segment['output_pixel_sha256'] == source['decoded_pixel_sha256']
                and segment['all_frames_array_equal'] is True
                and segment['matches_completed_review_pixel_hash'] is True, 'reel segment/source relationship differs')
        _require(frozen['sources'][condition] == expected_sources and len(reel['segments']) == 6
            and reel['frames'] == 726 and reel['rate'] == '60' and reel['duration_rational'] == '121/10'
            and reel['exact_timestamps'] == [str(Fraction(i, 60)) for i in range(726)]
            and reel['all_frames_array_equal'] is True and reel['exact_rational_timestamps'] is True
            and reel['input_pixel_sha256'] == reel['output_pixel_sha256'] and reel['reencoded'] is False
            and reel['path'] == str(reel_path.parent/(condition+'-six-comparison-preview.mp4'))
            and bindings.get(reel['path']) == reel['file_sha256']
            and str(reel_path.parent/(condition+'-six.ffconcat')) in bindings
            and _bound_read(reel_path.parent/(condition+'-verification.json'), bindings) == reel,
            'reel full current-only source/clock/output closure differs')


def load_trial_inputs():
    """Verify pinned metadata/files only; never construct sources or query truth."""
    native = previous.require_pin(ACCEPTED/'review/report.json', PINS)
    independent = previous.require_pin(INDEPENDENT, PINS)
    inputs = previous.load_trial_inputs()
    validate_pack(inputs['cases'])
    validate_pack(native['cases'])
    _require(native['status'] == 'complete' and native['cases_with_regressions'] == []
        and native['cases_with_nonexact_additions'] == [] and native['candidate'] == str(ACCEPTED)
        and native['reference'] == str(previous.ACCEPTED/'review'), 'fixed native V25 acceptance differs')
    source_bindings, producers = _source_closure(inputs, native)
    references, reference_bindings = verify_reference(ACCEPTED/'review',
        {key: (row[6], row[7]) for key, row in inputs['cases'].items()},
        corpus_sha256=inputs['corpus_sha256'])
    outputs = {}
    for key, (path, report) in references.items():
        _require(path == ACCEPTED/'review'/key/'report.json'
            and report['policy'] == accepted_runner.POLICY
            and all(native['cases'][key][name] == report[name] for name in PACK_FIELDS)
            and report['added_nonzero_error'] == 0 and report['added_exactness_failed'] is False
            and report['regression_detected'] is False
            and all(report[name] is True for name in ('canonical_coefficients_unchanged',
                'accepted_supported_output_exact', 'grain_pixels_and_support_unchanged',
                'all49_original_sources_verified', 'all121_accepted_frames_consumed')),
            'V25 case acceptance or native summary differs')
        outputs = merge_bindings(outputs, verify_case_outputs(path.parent, report, video_requested=True))
    _require(outputs == native['verified_output_bindings'], 'complete V25 output closure differs')
    required = merge_bindings(source_bindings, reference_bindings, outputs,
        {str(ACCEPTED/'review/report.json'): PINS[str(ACCEPTED/'review/report.json')]})
    _require(independent['status'] == 'complete' and independent['review'] == str(ACCEPTED/'review')
        and independent['reference'] == str(previous.ACCEPTED/'review')
        and independent['cases_with_regressions'] == [] and independent['cases_with_nonzero_added_error'] == []
        and all(independent[name] is True for name in
            ('all_added_support_exact', 'quality_passed', 'all_bound_files_unchanged'))
        and independent['frames_verified'] == 1452 and independent['canonical_arrays_verified'] == 144
        and independent['coincident_original_rgb_hashes_verified'] == 300
        and independent['grain_full_rgb_hashes_verified'] == 726, 'complete independent V25 acceptance required')
    _subset(required, independent['bindings'], 'independent review omitted complete native closure')
    frozen_path = INDEPENDENT.parent/'inputs-frozen.json'
    frozen = _bound_read(frozen_path, independent['bindings'])
    _require(frozen['status'] == 'bound_before_postrender_recount'
        and frozen['review'] == str(ACCEPTED/'review')
        and frozen['reference'] == str(previous.ACCEPTED/'review'), 'independent input freeze differs')
    _subset(required, frozen['bindings'], 'independent input freeze omitted native closure')
    _subset(frozen['bindings'], independent['bindings'], 'independent frozen input bytes differ')
    verifier_path = INDEPENDENT.parent.parent/'reviewer-policy-v1/verifier-frozen.json'
    verifier = _bound_read(verifier_path, independent['bindings'])
    _require(verifier['status'] == 'frozen_before_complete_native_outputs'
        and verifier['run'] == str(ACCEPTED) and verifier['cases'] == sorted(inputs['cases'])
        and verifier['expected_maps'] == 1452 and verifier['expected_videos'] == 72
        and verifier['expected_reels'] == 2 and set(verifier['executables']) == {'ffmpeg', 'ffprobe'},
        'prospective independent reviewer freeze differs')
    _subset(verifier['bindings'], frozen['bindings'], 'independent reviewer producer closure omitted')
    snapshots = verifier_path.parent/'producers'
    _require(set(verifier['snapshots']) == {str(p) for p in snapshots.rglob('*') if p.is_file()},
        'independent reviewer snapshot registry differs')
    for path, digest in verifier['snapshots'].items():
        source = ROOT/Path(path).relative_to(snapshots)
        _require(verifier['bindings'].get(path) == verifier['bindings'].get(str(source)) == digest,
            'independent reviewer producer snapshot bytes differ')
    _require(all(row['path'] in verifier['bindings'] for row in verifier['executables'].values()),
        'independent reviewer executable binding missing')
    _map_review(independent, references)
    _media_review(independent, references)
    bindings = merge_bindings(inputs['bindings'], required, independent['bindings'], PINS)
    verify_files(bindings)
    return dict(inputs, references=dict(inputs['references'], v25=references),
        reference_bindings=merge_bindings(inputs['reference_bindings'], reference_bindings),
        bindings=bindings, producers=merge_bindings(inputs['producers'], producers))
