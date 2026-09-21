"""Stream-copy current original-GLS comparisons after completed native review.

This is a presentation adapter, not another numerical audit. Explicitly pinned
independent-review receipts own source replay, model arithmetic and map checks.
This adapter checks their current case/media associations and the actual reel
pixels, clocks and EOF, without loading accepted archives or rendering frames.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil

from probes import fable_paired_mean_reels as media


ROOT = Path(__file__).resolve().parents[1]
SCENE_ORDER = media.SCENE_ORDER
CONDITIONS = media.CONDITIONS
KEYS = frozenset(scene+'-'+condition for scene in SCENE_ORDER for condition in CONDITIONS)
ROLES = ('original', 'result', 'comparison')
CLOCK = dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121)
NATIVE_STATUS = 'complete_all12_original_gls_supported_ablation'
REVIEW_STATUS = 'complete_independent_original_gls_native_review'
CASE_FLAGS = (
    'full_float32_rgb_hashes_verified', 'full_error_and_support_maps_verified',
    'both_comparisons_recomputed_from_oracle', 'canonical_original_arrays_bit_exact',
    'full_selection_and_arithmetic_verified', 'fresh_source_replay_matches_native_receipt',
    'all_case_bound_files_unchanged',
)
PRODUCERS = (
    'probes/original_gls_reels.py', 'eval/test_original_gls_reels.py',
    'probes/original_gls_reels_protocol.md', *media.PRODUCERS,
)
Refused = media.Refused


def require(value, message):
    if not value:
        raise Refused(message)


def digest(value):
    require(isinstance(value, str) and len(value) == 64
        and all(c in '0123456789abcdef' for c in value), 'explicit SHA256 required')
    return value


def graph(value):
    require(isinstance(value, dict), 'explicit binding graph required')
    for path, expected in value.items():
        require(isinstance(path, str) and str(Path(path).resolve()) == path,
            'binding paths must be absolute and normalized')
        digest(expected)
    return dict(value)


def subset(small, large, message):
    require(all(large.get(path) == expected for path, expected in small.items()), message)


def verify_files(bindings):
    for path, expected in bindings.items():
        require(Path(path).is_file() and media.sha256(path) == expected,
            'bound file absent or changed: '+str(path))


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=1, sort_keys=True, allow_nan=False)
        stream.write('\n')


def bind_trial(trial, trial_sha256, review, review_sha256):
    """Bind scoped presenter inputs using the already-completed review as trust.

    Full historical/map binding dictionaries are joined, but only the scoped
    reports and 72 media files are rehashed. No canonical/map arrays are read,
    no numerical proof is rerun, and no accepted-input loader is called.
    """
    trial, review = Path(trial).resolve(), Path(review).resolve()
    scoped = {}

    def checked(path, expected):
        path = Path(path).resolve()
        binding = {str(path): digest(expected)}
        subset({name: value for name, value in binding.items() if name in scoped}, scoped,
            'conflicting scoped file bindings')
        verify_files(binding)
        scoped.update(binding)
        return json.loads(path.read_text())

    top_path, independent_path = trial/'report.json', review/'report.json'
    top = checked(top_path, trial_sha256)
    independent = checked(independent_path, review_sha256)
    require(top['status'] == NATIVE_STATUS and set(top['cases']) == KEYS
        and top['policy']['schema'] == 'all12_original_gls_supported_region_ablation_v1',
        'completed all12 single-policy original GLS trial required')
    require(independent['status'] == REVIEW_STATUS and set(independent['cases']) == KEYS
        and independent['trial'] == str(trial) and independent['trial_report_sha256'] == trial_sha256,
        'completed independent review of this exact native root required')
    for name, value in dict(full_float32_frames_verified=1452, error_support_maps_verified=1452,
            native_videos_verified=72, original_rgb8_frames_verified=588,
            coincident_original_float32_frames_verified=300, original_gls_models_verified=24,
            canonical_arrays_verified=120, accepted_v26_case_replays=12, accepted_input_loader_calls=1).items():
        require(type(independent[name]) is int and independent[name] == value,
            'incomplete independent review accounting: '+name)
    require(independent['all_native_source_graphs_bound_before_review'] is True
        and independent['independent_chunked_original_gls_arithmetic'] is True
        and independent['all_bound_files_unchanged'] is True
        and independent['artifact_free_claim'] is False and independent['automatically_promoted'] is False,
        'completed unpromoted independent review required')
    summary_path = trial/'review'/'report.json'
    require(top['review_report']['path'] == str(summary_path), 'native summary must belong to this trial')
    summary = checked(summary_path, top['review_report']['sha256'])
    require({k: v for k, v in top.items() if k != 'review_report'} == summary,
        'native top and current summary differ')
    require(summary['all_inputs_unchanged'] is True and summary['all12_sources_before_targets'] is True
        and summary['source_preservation_failed_cases'] == []
        and summary['independent_native_review_required'] is True
        and summary['automatically_promoted'] is False, 'native completion contract differs')
    native_inputs, outputs = graph(summary['input_bindings']), graph(summary['verified_output_bindings'])
    reviewed = graph(independent['bindings'])
    subset(native_inputs, reviewed, 'independent review omits native input bindings')
    subset(outputs, reviewed, 'independent review omits native output bindings')
    subset({str(top_path): trial_sha256, str(summary_path): top['review_report']['sha256']}, reviewed,
        'independent review is not bound to the current native reports')
    freeze_path = review/'inputs-frozen.json'
    freeze = checked(freeze_path, reviewed[str(freeze_path)])
    require(freeze['status'] == 'all12_native_source_graphs_and_outputs_bound_before_review_replay'
        and freeze['trial'] == str(trial) and freeze['trial_report_sha256'] == trial_sha256
        and freeze['accepted_input_loader_calls'] == 1,
        'independent review freeze belongs to a different or incomplete trial')
    initial = graph(freeze['bindings'])
    subset(native_inputs, initial, 'native inputs were not bound before review')
    subset(outputs, initial, 'native outputs were not bound before review')
    subset({str(top_path): trial_sha256, str(summary_path): top['review_report']['sha256']}, initial,
        'native roots were not bound before review')
    # Source receipt bodies remain the numerical review's responsibility.
    for path in (trial/'suite-design.json', trial/'all-sources-frozen.json',
            trial/'review'/'audit-inputs-frozen.json',
            *(trial/'source-preflight'/(key+'.json') for key in sorted(KEYS))):
        checked(path, native_inputs[str(path)])
    entries, cases, expected_outputs, proof_bindings = {}, {}, {}, {}
    for key in sorted(KEYS):
        folder = trial/'review'/key
        entry = summary['cases'][key]
        require(entry['report_path'] == key+'/report.json', 'case report role differs: '+key)
        path = folder/'report.json'
        native = checked(path, entry['report_sha256'])
        scene, condition = key.rsplit('-', 1)
        require(native['status'] == 'complete' and native['scene_id'] == scene
            and native['condition'] == condition and native['role'] == 'regression'
            and native['policy'] == summary['policy'] and native['clock'] == CLOCK
            and native['corpus_sha256'] == summary['corpus_sha256']
            and native['regression_policy'] == summary['regression_policy'],
            'current case identity or policy differs: '+key)
        require(entry == dict(report_path=key+'/report.json', report_sha256=entry['report_sha256'],
            applied_pixel_occurrences=native['applied_pixel_occurrences'],
            changed_pixel_occurrences=native['changed_pixel_occurrences'],
            reference_comparison=native['reference_comparison'],
            regression_detected=native['regression_detected']), 'native case summary differs: '+key)
        case_graph = {str(path): entry['report_sha256']}
        require(set(native['canonical_files']) == {'a', 'b'} and len(native['frames']) == 121,
            'incomplete native output registry: '+key)
        for art, item in native['canonical_files'].items():
            require(item['path'] == 'current-'+art+'.npz', 'canonical output role differs: '+key)
            case_graph[str(folder/item['path'])] = digest(item['sha256'])
        for index, row in enumerate(native['frames']):
            item = row['error_map']
            require(type(row['output_index']) is int and row['output_index'] == index
                and item['path'] == f'maps/{index:05d}.npz', 'native map output role differs: '+key)
            case_graph[str(folder/item['path'])] = digest(item['sha256'])
        proof_entry = independent['cases'][key]
        proof_path = review/(key+'.json')
        require(proof_entry['path'] == str(proof_path), 'independent case proof role differs: '+key)
        proof = checked(proof_path, proof_entry['sha256'])
        proof_bindings[str(proof_path)] = proof_entry['sha256']
        require(proof['status'] == 'complete_independent_original_gls_case' and proof['key'] == key
            and proof['native_videos_verified'] == 6 and proof['original_rgb8_frames_verified'] == 49
            and proof['original_anchor_float32_frames_verified'] == 25 and proof['accepted_v26_replays'] == 1
            and proof['artifact_free_claim'] is False and all(proof[name] is True for name in CASE_FLAGS)
            and proof['source_hashes'] == native['source_hashes']
            and proof['original_stage_array_hashes'] == native['original_gls_array_hashes']
            and len(proof['frames']) == len(proof['independent_raw_arithmetic']) == 121,
            'incomplete or mismatched independent case receipt: '+key)
        require({'applied_pixel_occurrences', 'changed_pixel_occurrences', 'applied_bad',
                'baseline_comparison', 'reference_comparison', 'regression_detected'} <= set(proof['summary'])
            and all(native.get(name) == value for name, value in proof['summary'].items())
            and proof_entry == dict(path=str(proof_path), sha256=proof_entry['sha256'],
                applied_pixels=native['applied_pixel_occurrences'], changed_pixels=native['changed_pixel_occurrences'],
                applied_bad=native['applied_bad'], current_bad=native['baseline_comparison']['current_bad'],
                current_unknown=native['baseline_comparison']['current_unknown'],
                regression_detected=native['regression_detected']), 'independent case counts differ: '+key)
        h, w = native['exports']['original']['height'], native['exports']['original']['width']
        require(type(h) is int and type(w) is int and min(h, w) > 0, 'positive media geometry required')
        require(set(proof['media']) == {'exports', 'previews'}, 'all six independent media proofs required')
        for variant in ('exports', 'previews'):
            require(set(native[variant]) == set(proof['media'][variant]) == set(ROLES),
                'all three current media roles required: '+key)
            for role, item in native[variant].items():
                suffix = '-rgb8.mp4' if variant == 'exports' else '-preview.mp4'
                target = folder/(role+suffix)
                count, rate = (49, 24) if role == 'original' else (121, 60)
                height, width = (h+48, 2*w) if role == 'comparison' else (h, w)
                require(item['path'] == str(target) and type(item['frames']) is int
                    and item['frames'] == count and Fraction(str(item['rate'])) == rate
                    and item['height'] == height and item['width'] == width and item['codec'] == 'h264'
                    and item['pixel_format'] == ('gbrp' if variant == 'exports' else 'yuv420p'),
                    'current media role, clock or format differs: '+key+' '+role)
                require(proof['media'][variant][role] == dict(frames=count,
                    decoded_pixel_sha256=item['decoded_pixel_sha256'], exact_rational_clock=True),
                    'media pixels or clock differ from independent proof: '+key+' '+role)
                digest(item['decoded_pixel_sha256'])
                if variant == 'exports':
                    require(item['decoded_pixels_exact'] is True
                        and item['decoded_pixel_sha256'] == item['input_pixel_sha256'],
                        'RGB8 export must declare exact input pixels')
                else:
                    raw = native['exports'][role]
                    require(item['source'] == raw['path'] and item['source_file_sha256'] == raw['file_sha256']
                        and item['source_decoded_pixel_sha256'] == raw['decoded_pixel_sha256']
                        and item['frame_count_preserved'] is True and item['timing_preserved'] is True
                        and item['decoded_pixels_exact'] is False, 'preview source role differs: '+key+' '+role)
                case_graph[str(target)] = digest(item['file_sha256'])
                scoped[str(target)] = item['file_sha256']
        subset(case_graph, graph(proof['case_bindings']), 'independent proof omits own native outputs: '+key)
        subset(graph(proof['case_bindings']), initial, 'case proof introduced unbound native inputs: '+key)
        expected_outputs.update(case_graph)
        preview = native['previews']['comparison']
        require(not any(c in preview['path'] for c in "'\n\r"), 'unsafe ffconcat path')
        entries[key] = dict(case=key, path=Path(preview['path']), file_sha256=preview['file_sha256'],
            decoded_pixel_sha256=preview['decoded_pixel_sha256'],
            geometry={name: preview[name] for name in media.GEOMETRY_KEYS})
        cases[key] = dict(regression_detected=native['regression_detected'],
            current_bad=native['baseline_comparison']['current_bad'],
            current_unknown=native['baseline_comparison']['current_unknown'],
            applied_bad=native['applied_bad'])
    require(expected_outputs == outputs, 'complete current native output graph differs')
    require(not (set(initial) & ({str(freeze_path)} | set(proof_bindings)))
        and reviewed == dict(initial, **{str(freeze_path): scoped[str(freeze_path)]}, **proof_bindings),
        'independent review final binding union differs')
    failures = sorted(key for key, value in cases.items() if value['regression_detected'])
    require(summary['regression_failed_cases'] == independent['cases_with_regressions'] == failures,
        'ordinary quality failure accounting differs')
    verify_files(scoped)
    return dict(trial=str(trial), trial_sha256=trial_sha256, review=str(review),
        review_sha256=review_sha256, bindings=scoped, entries=entries, cases=cases,
        cases_with_regressions=failures, policy=summary['policy'])


def run(args, *, assembler=None):
    output = Path(args.out).resolve()
    require(not output.exists(), 'fresh reel output directory required')
    output.mkdir(parents=True)
    completed, frozen, rehashed, all_rechecked = {}, {}, [], False
    report = dict(schema='original_gls_current_reels_v1', trial=str(Path(args.trial).resolve()),
        trial_sha256=args.trial_sha256, review=str(Path(args.review).resolve()),
        review_sha256=args.review_sha256, scene_order=list(SCENE_ORDER), complete_pair=False,
        artifact_free_claim=False, automatically_promoted=False,
        numerical_review_rerun=False, numerical_review_trusted=False,
        full_historical_graph_rehashed=False)
    try:
        pack = bind_trial(args.trial, args.trial_sha256, args.review, args.review_sha256)
        report.update(numerical_review_trusted=True, policy=pack['policy'], cases=pack['cases'],
            cases_with_regressions=pack['cases_with_regressions'])
        frozen = dict(pack['bindings'])
        for name in PRODUCERS:
            source, target = ROOT/name, output/'producers'/name
            expected = media.sha256(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            frozen[str(source)] = frozen[str(target)] = expected
        verify_files(frozen)
        freeze_path = output/'inputs-frozen.json'
        write_json(freeze_path, dict(status='all12_reviewed_current_media_bound_before_reels',
            trial=pack['trial'], trial_sha256=args.trial_sha256, review=pack['review'],
            review_sha256=args.review_sha256, bindings=frozen))
        frozen[str(freeze_path)] = media.sha256(freeze_path)
        for condition in CONDITIONS:
            entries = [pack['entries'][scene+'-'+condition] for scene in SCENE_ORDER]
            item = (assembler or media.assemble)(entries, output, condition)
            require(item['condition'] == condition and item['path'] == str(output/(condition+'-reel.mp4'))
                and item['frames'] == 726 and item['pixels_match_inputs'] is True
                and item['decoded_pixel_sha256'] == item['expected_pixel_sha256'],
                'assembler returned an incomplete reel proof')
            completed[condition] = item
            listing = Path(item['listing'])
            require(listing == output/(condition+'-inputs.txt'), 'assembler listing role differs')
            frozen[str(listing)] = media.sha256(listing)
        verify_files(frozen)
        for condition in CONDITIONS:
            item = completed[condition]
            verify_files({item['path']: digest(item['file_sha256'])})
            rehashed.append(condition)
        all_rechecked = True
        report.update(status='complete_current_original_gls_reel_pair', complete_pair=True)
    except Exception as error:
        report.update(status='refused' if isinstance(error, Refused) else 'failed',
            error_type=type(error).__name__, reason=str(error))
    report.update(reels=completed, frozen_inputs=frozen, reels_assembled=list(completed),
        reel_hashes_rechecked_after_pair=all_rechecked, reels_rehashed=rehashed,
        all_scoped_inputs_rechecked_after_pair=all_rechecked,
        present_reels={condition: dict(path=str(output/(condition+'-reel.mp4')),
            file_sha256=media.sha256(output/(condition+'-reel.mp4')))
            for condition in CONDITIONS if (output/(condition+'-reel.mp4')).is_file()})
    write_json(output/'report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--trial-sha256', required=True)
    parser.add_argument('--review', type=Path, required=True, help='completed independent review directory')
    parser.add_argument('--review-sha256', required=True, help='SHA256 of independent report.json')
    parser.add_argument('--out', type=Path, required=True)
    result = run(parser.parse_args())
    raise SystemExit(0 if result['complete_pair'] else 1)
