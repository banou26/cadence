"""Evaluate frozen region/RGB proposals only after both full packs authenticate.

This is an all-population fixture geometry diagnostic, not a tracker, model
selector, renderer, or evidence of recovered descriptor/layer identity. Every
hypothesis, empty pair and unassigned correspondence remains in the archive.
The fixed one-native-pixel threshold is never fitted to these results.
"""
import argparse
from copy import deepcopy
from pathlib import Path

import cv2

from eval.region_motion_pair import evaluate_frozen_pair
from eval.region_motion_truth import fixture_pair_truth
from probes import collect_rgb_motion_baseline as rgb
from probes import collect_region_motion_pack as region
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json, sha, validate_pack


RGB_PINS = {
    'probes/collect_rgb_motion_baseline.py': '7b01891c7715470d6c919a8a7cdd90a354ac545833b69a83fbb97c2e84aee221',
    'eval/test_rgb_motion_baseline.py': '617112bd1e5d63825aea5217909c25f928c73c2b4cd35510ee33a2f1caeddfc1',
}
PRODUCERS = tuple(sorted(set(rgb.PRODUCERS) | {
    'probes/score_region_motion_pack.py', 'eval/test_region_motion_evaluation_pack.py',
    'eval/region_motion_metrics.py', 'eval/test_region_motion_metrics.py',
    'eval/region_motion_truth.py', 'eval/test_region_motion_truth.py',
    'eval/region_motion_pair.py', 'eval/test_region_motion_pair.py',
    'probes/region_motion_evaluation_protocol.md',
}))
POLICY = dict(schema='frozen_region_rgb_fixture_geometry_v1', native_pixel_threshold=1.,
    cases=12, sources_per_case=49, pairs_per_case_per_method=181,
    methods=['region', 'rgb'], all_inputs_authenticated_before_truth=True,
    source_originals_reproduced_before_each_case_scoring=True,
    geometry_domain='union of both endpoint positive-contribution pixel-center hulls',
    correspondence_scope='center labels and geometry, not descriptor generating-layer ownership',
    aggregate_error_statistics='counts and maxima; no pooled percentile claim',
    contribution_count_scope='pixel occurrences across pair endpoints; repeated originals are counted repeatedly',
    all_proposals_retained=True, proposals_selected_or_changed=False,
    persistent_identity_evaluated=False, trajectories_evaluated=False,
    native_rendering_performed=False, layer_identity_certified=False, artifact_free_claim=False)
METHODS = ('region', 'rgb')
_require, _json, _document = rgb._require, rgb._json, rgb._document


def load_inputs(region_report, rgb_report, *, region_sha256, rgb_sha256):
    """Authenticate both full graphs without constructing fixtures or reading truth."""
    inputs = rgb.load_region_inputs(region_report, expected_sha256=region_sha256)
    path = Path(rgb_report).resolve()
    _require(path.name == 'report.json' and rgb._digest(rgb_sha256), 'explicit RGB root report SHA256 required')
    verify_files({str(path): rgb_sha256})
    root, report = path.parent, _document(path)
    validate_pack(report['cases'])
    _require(report['status'] == 'complete_all12_source_only_rgb_motion_baseline'
        and _json(report['counts']) == _json(dict(cases=12, sources=588, pairs=2172))
        and report['all_region_inputs_unchanged'] is True and report['proposal_only'] is True
        and all(report[name] is False for name in ('independently_validated', 'layer_instances_inferred',
            'drawing_ids_inferred', 'original_images_regenerated', 'truth_accessed')),
        'complete proposal-only RGB baseline required')
    graph, observed = dict(report['output_bindings']), {}
    _require(all(type(name) is str and str(Path(name).resolve()) == name
        and Path(name).is_relative_to(root) and rgb._digest(value) for name, value in graph.items()),
        'absolute suite-owned RGB output bindings required')

    def bind(file, expected=None):
        file = Path(file).resolve()
        value = graph.get(str(file))
        _require(file.is_relative_to(root) and rgb._digest(value)
            and (expected is None or value == expected), 'RGB file association differs: '+str(file))
        verify_files({str(file): value})
        observed[str(file)] = value
        return file

    design = _document(bind(root/'design.json'))
    settings = dict(rgb.MOTION_SETTINGS, **rgb.RGB_SETTINGS)
    _require(_json(design) == _json(report['design'])
        and design['injected_callbacks'] is False
        and _json(design['policy']) == _json(rgb.POLICY)
        and design['source_report'] == inputs['source_report']
        and design['source_report_sha256'] == region_sha256
        and _json(design['source_design']) == _json(inputs['design'])
        and _json(design['settings']) == _json(settings)
        and _json(design['dependencies']) == _json(rgb._dependencies())
        and _json(design['source_producer_pins']) == _json(rgb.UPSTREAM_PINS)
        and design['cases'] == sorted(inputs['cases'])
        and _json(design['input_bindings']) == _json(inputs['input_bindings'])
        and _json(report['input_bindings']) == _json(inputs['input_bindings']),
        'default non-injected RGB source/settings/dependency contract differs')
    _require(_json(inputs['design']['cases']) == _json(region.specs(tuple(inputs['design']['screen_shape']))),
        'exact declared six-scene clean/grain fixture specs required')
    producers = dict(report['producers'])
    _require(set(producers) == set(rgb.PRODUCERS)
        and all(producers.get(name) == value for name, value in RGB_PINS.items())
        and all(producers.get(name) == value for name, value in inputs['source_producers'].items()),
        'exact reviewed RGB and inherited source producer closure required')
    verify_producers(root, producers)
    cases = {}
    for key, entry in sorted(report['cases'].items()):
        source = inputs['cases'][key]
        directory = root/key
        _require(entry['path'] == key+'/report.json', 'RGB case report path differs')
        case_path = bind(directory/'report.json', entry['sha256'])
        case = _document(case_path)
        _require(case['status'] == 'complete_source_only_rgb_motion_baseline' and case['key'] == key
            and _json(case['source_region_case_report']) == _json(dict(path=source['path'], sha256=source['sha256']))
            and type(case['source_frames']) is int and case['source_frames'] == 49
            and type(case['source_fps']) is int and case['source_fps'] == 24
            and len(case['sources']) == 49 and len(case['pairs']) == 181
            and _json(case['settings']) == _json(settings) and case['proposal_only'] is True
            and all(case[name] is False for name in ('independently_validated', 'layer_instances_inferred',
                'drawing_ids_inferred', 'original_images_regenerated', 'truth_accessed')),
            'complete matching RGB case and proposal-only clock required')
        for original, row in zip(source['report']['sources'], case['sources'], strict=True):
            expected = {name: original[name] for name in ('source_id', 'time_numerator', 'time_denominator',
                'original_pixel_sha256', 'analysis_pixel_sha256', 'resize')}
            expected['analysis_file'] = dict(original['analysis_file'],
                path=str(Path(source['directory'])/original['analysis_file']['path']))
            _require(_json(row) == _json(expected), 'RGB and region archived source/resize identities differ')
        case_graph = {}
        for (first, second), row in zip(region.pair_roster(), case['pairs'], strict=True):
            _require(type(row['source_id']) is int and row['source_id'] == first
                and type(row['target_id']) is int and row['target_id'] == second
                and type(row['baseline']) is int and row['baseline'] == second-first
                and all(type(row[name]) is int and row[name] >= 0
                    for name in ('correspondence_count', 'motion_count'))
                and set(row['files']) == {'metadata', 'arrays'}, 'complete ordered RGB pair population required')
            for role, suffix in (('metadata', '.json'), ('arrays', '.npz')):
                item = row['files'][role]
                _require(item['path'] == f'pairs/pair-{first:03d}-{second:03d}'+suffix,
                    'RGB artifact role/filename differs')
                file = bind(directory/item['path'], item['sha256'])
                case_graph[str(file)] = item['sha256']
            payload = _document(directory/row['files']['metadata']['path'])
            _require(payload['proposal_only'] is True
                and all(payload[name] is False for name in ('independently_validated', 'layer_instances_inferred',
                    'drawing_ids_inferred', 'original_images_regenerated'))
                and payload['correspondence']['source_pixel_sha256'] == case['sources'][first]['analysis_pixel_sha256']
                and payload['correspondence']['target_pixel_sha256'] == case['sources'][second]['analysis_pixel_sha256']
                and payload['geometric_status'] == row['geometric_status'] == payload['discovery']['status']
                and all(_json(payload['discovery']['diagnostics'].get(name)) == _json(value)
                    for name, value in rgb.DIAGNOSTIC_SETTINGS.items()),
                'RGB pair endpoint/default fitter diagnostics differ')
        counts = dict(sources=49, pairs=181,
            correspondences=sum(row['correspondence_count'] for row in case['pairs']),
            motions=sum(row['motion_count'] for row in case['pairs']),
            empty_pairs=sum(row['correspondence_count'] == 0 for row in case['pairs']))
        _require(_json(counts) == _json(case['counts']) == _json(entry['counts'])
            and case_graph == case['output_bindings'], 'RGB complete artifact/count closure differs')
        cases[key] = dict(directory=str(directory), report=case, path=str(case_path), sha256=entry['sha256'])
    _require(observed == graph, 'complete RGB root output closure differs')
    producer_files = {str(ROOT/name): value for name, value in producers.items()}
    producer_files.update({str(root/'producers'/name): value for name, value in producers.items()})
    bindings = merge_bindings(inputs['input_bindings'], graph, producer_files, {str(path): rgb_sha256})
    verify_files(bindings)
    return dict(region=inputs, rgb=cases, rgb_report=str(path), rgb_report_sha256=rgb_sha256,
        input_bindings=bindings)


def _new_summary():
    return dict(pairs=0, correspondences=0, proposals=0, empty_pairs=0, unassigned_correspondences=0,
        no_compatible_motion=0, one_compatible_motion=0, multiple_compatible_motions=0,
        known_center_label_disagreements=0, proposals_without_compatible_slot=0,
        checked_proposals_without_compatible_slot=0, unchecked_proposals=0,
        proposals_with_no_evaluable_slot=0, categories={}, slots={})


def _sum_counts(target, values):
    for name, count in values.items():
        target[name] = target.get(name, 0) + count


def _add_error(target, value):
    target['count'] += value['count']
    target['above_threshold'] += value['above_threshold']
    if value['maximum'] is not None:
        target['maximum'] = value['maximum'] if target['maximum'] is None else max(target['maximum'], value['maximum'])


def _accumulate(summary, result):
    centers, geometry = result['centers'], result['motion_geometry']
    summary['pairs'] += 1
    summary['correspondences'] += result['correspondence_count']
    summary['proposals'] += result['proposal_count']
    summary['empty_pairs'] += int(result['correspondence_count'] == 0)
    summary['unassigned_correspondences'] += len(result['unassigned_correspondence_indices'])
    for name in ('no_compatible_motion', 'one_compatible_motion', 'multiple_compatible_motions',
                 'known_center_label_disagreements'):
        summary[name] += centers[name]
    _sum_counts(summary['categories'], centers['category_counts'])
    nonempty = any(not row['empty_support_geometry'] for row in geometry['slots'].values())
    for proposal in geometry['proposals']:
        checked = proposal['spatial_geometry_check_passed']
        compatible = any(row['geometrically_compatible'] for row in proposal['slots'].values())
        summary['unchecked_proposals'] += int(not checked)
        summary['proposals_without_compatible_slot'] += int(nonempty and not compatible)
        summary['checked_proposals_without_compatible_slot'] += int(nonempty and checked and not compatible)
        summary['proposals_with_no_evaluable_slot'] += int(not nonempty)
    for slot, row in geometry['slots'].items():
        if slot not in summary['slots']:
            summary['slots'][slot] = dict(pair_occurrences=0, nonempty_geometry_pairs=0, empty_geometry_pairs=0,
                missing_compatible_motion_pairs=0, missing_checked_compatible_motion_pairs=0,
                endpoint_artwork_changed_pairs=0, interval_exposure_changed_pairs=0,
                source_pixel_occurrences={}, target_pixel_occurrences={}, expected_center_counts={},
                **{name: dict(count=0, above_threshold=0, maximum=None) for name in
                    ('all_match_geometry', 'source_center_labelled_geometry', 'same_center_slot_geometry')})
        aggregate, center = summary['slots'][slot], centers['slots'][slot]
        aggregate['pair_occurrences'] += 1
        aggregate['nonempty_geometry_pairs'] += int(not row['empty_support_geometry'])
        aggregate['empty_geometry_pairs'] += int(row['empty_support_geometry'])
        aggregate['missing_compatible_motion_pairs'] += int(int(slot) in geometry['nonempty_slots_without_compatible_proposal'])
        aggregate['missing_checked_compatible_motion_pairs'] += int(int(slot) in geometry['nonempty_slots_without_checked_compatible_proposal'])
        aggregate['endpoint_artwork_changed_pairs'] += int(center['endpoint_artwork_changed'])
        aggregate['interval_exposure_changed_pairs'] += int(slot == '1' and
            result['truth_metadata']['target_exposure_changed_within_interval'])
        for endpoint in ('source', 'target'):
            _sum_counts(aggregate[endpoint+'_pixel_occurrences'], result[endpoint+'_counts'][slot])
        _sum_counts(aggregate['expected_center_counts'], {name: center[name] for name in
            ('source_center_matches', 'expected_center_same_slot', 'expected_center_other_slot',
             'expected_center_ambiguous', 'expected_center_outside')})
        for name in ('all_match_geometry', 'source_center_labelled_geometry', 'same_center_slot_geometry'):
            _add_error(aggregate[name], center[name])


def _default_factory(spec):
    from eval.regression_fixture import make_regression_case
    return make_regression_case(**spec['fixture_kwargs'])


def _verify_originals(case, source):
    _require(tuple(case.source_ids) == region.SOURCE_IDS and case.source_fps == 24,
        'fresh truth fixture source clock differs')
    shape = tuple(source['report']['spec']['fixture_kwargs']['screen_shape'])
    _require(tuple(case.screen_shape) == shape, 'fresh truth fixture screen shape differs')
    hashes = {}
    for row in source['report']['sources']:
        value = region.pixel_sha(region._image(case, row['source_id'], shape))
        _require(value == row['original_pixel_sha256'], 'fresh original image differs from frozen region source')
        hashes[str(row['source_id'])] = value
    return hashes


def _case(key, inputs, output, factory, truth_factory, global_summary):
    output.mkdir()
    source = inputs['region']['cases'][key]
    case = factory(deepcopy(source['report']['spec']))
    original_hashes = _verify_originals(case, source)
    summaries = {method: _new_summary() for method in METHODS}
    outputs, pairs = {}, []
    for index, (first, second) in enumerate(region.pair_roster()):
        truth = truth_factory(case, first, second)
        methods = {}
        for method in METHODS:
            origin = source if method == 'region' else inputs['rgb'][key]
            row = origin['report']['pairs'][index]
            proposal = region._load(Path(origin['directory']), row['files'])
            result = evaluate_frozen_pair(proposal, source['report']['sources'][first],
                source['report']['sources'][second], truth, threshold=1.)
            _require(result['correspondence_count'] == row['correspondence_count']
                and result['proposal_count'] == row['motion_count'], 'decoded proposal counts differ from archived pair')
            _accumulate(summaries[method], result)
            _accumulate(global_summary[method], result)
            result['frozen_input_pair'] = dict(directory=origin['directory'], files=deepcopy(row['files']))
            item = region._save(output, f'{method}/pair-{first:03d}-{second:03d}', result)
            outputs.update({str(output/member['path']): member['sha256'] for member in item.values()})
            methods[method] = dict(files=item, correspondence_count=result['correspondence_count'],
                proposal_count=result['proposal_count'])
        pairs.append(dict(source_id=first, target_id=second, baseline=second-first, methods=methods))
    _require(_verify_originals(case, source) == original_hashes, 'original replay changed after truth scoring')
    verify_files(outputs)
    report = dict(status='complete_frozen_region_rgb_case_geometry', key=key, pairs=pairs,
        original_hashes=original_hashes, originals_reproduced_before_truth=True,
        originals_reverified_after_scoring=True, counts=dict(sources=49, pairs=181, method_pairs=362),
        summary=summaries, output_bindings=outputs, policy=deepcopy(POLICY))
    atomic_json(output/'report.json', report, exclusive=True)
    return report


def run(region_report, rgb_report, output, *, region_sha256, rgb_sha256,
        case_factory=None, truth_factory=None):
    """Score the fixed full population; callbacks are explicitly labeled test hooks."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    stage, key, completed, outputs = 'authenticate_both_full_packs', None, {}, {}
    try:
        inputs = load_inputs(region_report, rgb_report, region_sha256=region_sha256, rgb_sha256=rgb_sha256)
        snapshot = _json(inputs)
        producers = freeze_producers(output, PRODUCERS)
        design = dict(policy=deepcopy(POLICY), region_report=inputs['region']['source_report'],
            region_sha256=region_sha256, rgb_report=inputs['rgb_report'], rgb_sha256=rgb_sha256,
            input_bindings=deepcopy(inputs['input_bindings']), cases=sorted(inputs['region']['cases']),
            dependencies=rgb._dependencies(), injected_testing_hooks=dict(
                case_factory=case_factory is not None, truth_factory=truth_factory is not None))
        atomic_json(output/'design.json', design, exclusive=True)
        outputs[str(output/'design.json')] = sha(output/'design.json')
        summary = {method: _new_summary() for method in METHODS}
        for key in sorted(inputs['region']['cases']):
            stage = 'reproduce_originals_then_score_case'
            report = _case(key, inputs, output/key, _default_factory if case_factory is None else case_factory,
                fixture_pair_truth if truth_factory is None else truth_factory, summary)
            path = output/key/'report.json'
            outputs = merge_bindings(outputs, report['output_bindings'], {str(path): sha(path)})
            completed[key] = dict(path=key+'/report.json', sha256=sha(path), counts=report['counts'])
            atomic_json(output/'progress.json', dict(stage=stage, completed=completed))
        stage, key = 'final_freeze', None
        validate_pack(completed)
        _require(_json(inputs) == snapshot, 'authenticated in-memory source metadata changed')
        _require(all(row['pairs'] == 2172 for row in summary.values()), 'complete two-method pair denominator required')
        verify_files(inputs['input_bindings'])
        verify_files(outputs)
        verify_producers(output, producers)
        result = dict(status='complete_all12_frozen_region_rgb_geometry_evaluation', design=design,
            cases=completed, counts=dict(cases=12, sources=588, pairs_per_method=2172, method_pairs=4344),
            summary=summary, producers=producers, input_bindings=inputs['input_bindings'], output_bindings=outputs,
            all_inputs_authenticated_before_truth=True, all_inputs_and_outputs_unchanged=True,
            source_originals_reproduced=True, testing_hooks_used=case_factory is not None or truth_factory is not None,
            persistent_identity_evaluated=False, trajectories_evaluated=False,
            proposals_selected_or_changed=False, native_rendering_performed=False,
            layer_identity_certified=False, artifact_free_claim=False)
        atomic_json(output/'report.json', result, exclusive=True)
        return result
    except Exception as error:
        atomic_json(output/'partial.json', dict(status='incomplete', stage=stage, key=key,
            completed=completed, error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region-report', type=Path, required=True)
    parser.add_argument('--region-sha256', required=True)
    parser.add_argument('--rgb-report', type=Path, required=True)
    parser.add_argument('--rgb-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.region_report, args.rgb_report, args.out,
        region_sha256=args.region_sha256, rgb_sha256=args.rgb_sha256)


if __name__ == '__main__':
    main()
