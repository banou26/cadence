"""Compare frozen image-only motion ablations without selecting new proposals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.probe_hd_entry_motion import file_hash, pixel_hash, write_json


def summarize_evaluation(evaluation):
    """Keep all sufficiently witnessed candidates, including wrong/rejected ones."""
    continuity = {}
    for layer in ('background', 'target', 'occluder'):
        rows = [r for r in evaluation['three_observation_continuity'] if r['layer'] == layer]
        continuity[layer] = dict(attempted=len(rows),
            passing_sources=[r['source'] for r in rows if r['supported_validated_path_present']],
            failing_sources=[r['source'] for r in rows if not r['supported_validated_path_present']],
            cross_redraw_attempted=sum(r['crossed_redraw'] for r in rows),
            cross_redraw_passing=sum(r['crossed_redraw'] and r['supported_validated_path_present'] for r in rows))
    tolerance = evaluation['geometry_tolerance_native_pixels']
    minimum = evaluation['minimum_center_labeled_witnesses']
    selected = Counter()
    target_rows, contamination = [], []
    for pair in evaluation['pairs']:
        selected_layers = None
        for candidate in pair['hypotheses']:
            scores = candidate['layer_scores']
            geometric_layers = [name for name, score in scores.items()
                if score['center_labeled_witnesses'] >= minimum
                and score['prediction_error_p90'] <= tolerance]
            supported_layers = [name for name, score in scores.items() if score['supported_candidate_present']]
            if candidate['hypothesis'] == pair['selected_hypothesis']:
                selected_layers = geometric_layers
            if scores['target']['center_labeled_witnesses'] >= minimum:
                target_rows.append(dict(source=pair['source'], target=pair['target'],
                    hypothesis=candidate['hypothesis'], validated=candidate['validated'],
                    selected_by_source_extractor=candidate['hypothesis'] == pair['selected_hypothesis'],
                    original_pair_status=pair['original_status'], **scores['target']))
            for layer, score in scores.items():
                if (score['center_labeled_witnesses'] >= minimum
                        and score['prediction_error_p90'] > tolerance and geometric_layers):
                    contamination.append(dict(source=pair['source'], target=pair['target'],
                        hypothesis=candidate['hypothesis'], validated=candidate['validated'],
                        mismatched_center_layer=layer, geometrically_supported_layers=geometric_layers,
                        fully_supported_layers=supported_layers, **score))
        label = 'unavailable' if selected_layers is None else '+'.join(selected_layers) or 'unassigned'
        selected[(pair['original_status'], label)] += 1
    return dict(candidate_counts=evaluation['summary'], continuity=continuity,
        source_selected_candidate_classification=[dict(status=status, geometric_center_labels=label, count=count)
            for (status, label), count in sorted(selected.items())],
        target_model_error_rows=target_rows,
        mixed_support_rows=contamination,
        mixed_support_scope='A retained model agrees with one center-labeled region but disagrees with another; '
                            'this is support contamination, not semantic layer assignment or proof of descriptor ownership.',
        target_error_scope='Every candidate with enough target-center witnesses is retained; no oracle minimum or winner is selected.')


def verify_run(path):
    report = json.loads((path / 'report.json').read_text())
    if report['status'] != 'complete' or not report['all_hypotheses_frozen_before_any_truth_scoring']:
        raise ValueError('completed, frozen-before-truth run required')
    for name, digest in report['producers'].items():
        if file_hash(path / 'producers' / name) != digest:
            raise ValueError(f'archived producer changed: {name}')
    result = {}
    for case in ('clean', 'grain'):
        base = path / case
        manifest = json.loads((base / 'source-manifest.json').read_text())
        for row in manifest:
            if file_hash(row['path']) != row['file_sha256']:
                raise ValueError('archived source file changed')
            pixels = np.load(row['path'], mmap_mode='r', allow_pickle=False)
            if pixel_hash(pixels) != row['pixel_sha256']:
                raise ValueError('archived source pixels changed')
        for name, key in (('source-manifest.json', 'source_manifest_sha256'),
                          ('frozen-extraction.json', 'frozen_extraction_sha256')):
            if file_hash(base / name) != report['cases'][case][key]:
                raise ValueError('source or extraction binding changed')
        frozen = json.loads((base / 'frozen-extraction.json').read_text())
        for part in frozen['registrations']:
            for kind in ('registration', 'identity'):
                if kind + '_file' in part and file_hash(base / part[kind + '_file']) != part[kind + '_sha256']:
                    raise ValueError('frozen graph changed')
        result[case] = dict(manifest=manifest, frozen=frozen,
            evaluation=json.loads((base / 'evaluation.json').read_text()))
    return report, result


def compare_runs(baseline, candidate, *, allow_analysis_bandwidth_change=False):
    left_report, left = verify_run(baseline)
    right_report, right = verify_run(candidate)
    changed_producers = sorted(name for name in left_report['producers'].keys() | right_report['producers'].keys()
        if left_report['producers'].get(name) != right_report['producers'].get(name))
    permitted_revision = {'probes/probe_hd_entry_motion.py', 'eval/test_hd_entry_motion_probe.py'}
    if changed_producers and (not allow_analysis_bandwidth_change or not set(changed_producers) <= permitted_revision):
        raise ValueError('resolution ablation requires unchanged producers')
    cases = {}
    for case in ('clean', 'grain'):
        a, b = left[case], right[case]
        signature = lambda rows: [(r['source_index'], r['pixel_sha256'], r['shape'], r['dtype']) for r in rows]
        if signature(a['manifest']) != signature(b['manifest']):
            raise ValueError('ablation inputs differ')
        for key in ('registration_config', 'baselines'):
            if a['frozen'][key] != b['frozen'][key]:
                raise ValueError('ablation extraction parameters differ')
        left_analysis = dict(a['frozen']['analysis']['config'])
        right_analysis = dict(b['frozen']['analysis']['config'])
        if allow_analysis_bandwidth_change:
            left_analysis.pop('spatial_sigma')
            right_analysis.pop('spatial_sigma')
        if left_analysis != right_analysis:
            raise ValueError('undeclared analysis parameter change')
        for key in ('geometry_tolerance_native_pixels', 'minimum_center_labeled_witnesses'):
            if a['evaluation'][key] != b['evaluation'][key]:
                raise ValueError('evaluation gate changed')
        cases[case] = dict(source_count=len(a['manifest']), all_source_files_and_pixels_verified=True,
            analysis_shapes=[a['frozen']['analysis_shape'], b['frozen']['analysis_shape']],
            analysis_configs=[a['frozen']['analysis']['config'], b['frozen']['analysis']['config']],
            baseline=summarize_evaluation(a['evaluation']), candidate=summarize_evaluation(b['evaluation']))
    return dict(baseline=str(baseline.resolve()), candidate=str(candidate.resolve()),
        producer_sha256=file_hash(Path(__file__)), input_producers_identical=not changed_producers,
        changed_producers=changed_producers, declared_analysis_bandwidth_change=allow_analysis_bandwidth_change,
        native_evaluation_threshold_unchanged=True, cases=cases,
        limitations=['Extraction parameters are unchanged in analysis-pixel units: effective native thresholds, '
                     'smoothing, spatial bins and descriptor footprints therefore differ.',
                     'The feature cap remains4000; resolution changes feature competition, not just localization.',
                     'Truth labels are post-freeze diagnostics and never select or replace hypotheses.',
                     'No whole-shot target trajectory, semantic assignment or renderer is produced.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-analysis-bandwidth-change', action='store_true',
        help='permit only the probe/its test revision and spatial_sigma change; all core producers and registration gates must match')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must be new')
    result = compare_runs(args.baseline, args.candidate,
                          allow_analysis_bandwidth_change=args.allow_analysis_bandwidth_change)
    archive = args.out.with_name(args.out.stem + '-producers')
    archive.mkdir()
    producers = {}
    for name in ('probes/compare_hd_entry_motion.py', 'eval/test_hd_entry_motion_comparison.py'):
        target = archive / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
        producers[name] = file_hash(target)
    result['comparison_producer_archive'] = str(archive.resolve())
    result['comparison_producers'] = producers
    write_json(args.out, result)
    print(json.dumps(dict(output=str(args.out), inputs_and_graphs_verified=True), indent=2))


if __name__ == '__main__':
    main()
