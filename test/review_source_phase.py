"""Full-shot position-only control with frozen drawing RGB, alpha, and plate."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, encode, manifest, metrics, require, review_outputs
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from result_paths import RESULT_ROOT, validate_result_directory
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


def phase_registry(scene, report, source_rows):
    require(report['status'] == 'complete_source_phase_fit_control', 'completed phase-fit control required')
    expected = {(layer['layer'], p['state'], p['frame']): p for layer in scene['layers']
                for p in layer['placements']}
    sources = {(row['layer'], row['state']): row for row in source_rows}
    require(len(sources) == len(source_rows) and set(sources) == {key[:2] for key in expected},
            'exact original source-state roster required')
    rows = report['placements']
    keys = [(row['layer'], row['state'], row['frame']) for row in rows]
    require(len(set(keys)) == len(keys) and set(keys) == set(expected), 'exact phase-placement roster required')
    result = {}
    for key, row in zip(keys, rows):
        reference = expected[key]
        source = sources[key[:2]]
        require(row['home'] == source['home'] and key[2] in source['run'],
                'phase control source home or held run differs')
        require([row['x'], row['y']] == [reference['x'], reference['y']], 'frozen integer placement differs')
        sampling = np.asarray(row['selected_sampling_phase'], np.float64)
        translation = np.asarray(row['selected_translation'], np.float64)
        require(sampling.shape == translation.shape == (2,) and np.isfinite(sampling).all()
                and np.isfinite(translation).all() and np.array_equal(sampling, -translation),
                'sampling phase must be the negative physical translation')
        require(np.max(np.abs(sampling)) <= .75 and type(row['accepted']) is bool,
                'bounded phase and boolean acceptance required')
        if not row['accepted'] or row['frame'] == row['home']:
            require(np.array_equal(sampling, [0., 0.]), 'refusals and source homes must keep exact zero phase')
        result[key] = tuple(float(v) for v in sampling)
    return result


def summarize(rows):
    sums = ('compared_pixels', 'before_unknown_pixels', 'after_unknown_pixels', 'newly_unknown_pixels',
            'newly_observed_pixels', 'changed_composite_pixels', 'new_bad_over30', 'new_bad_over10',
            'healed_over30', 'healed_over10', 'before_over30', 'after_over30', 'before_over10', 'after_over10',
            'newly_observed_over30', 'newly_observed_over10', 'before_error_sum', 'after_error_sum',
            'newly_observed_error_sum', 'positive_error_increase_sum')
    result = {key: sum(row[key] or 0 for row in rows) for key in sums}
    for prefix in ('before', 'after'):
        result[prefix+'_mean_max_channel_error'] = result[prefix+'_error_sum']/result['compared_pixels'] \
            if result['compared_pixels'] else None
    result['newly_observed_mean_error'] = result['newly_observed_error_sum']/result['newly_observed_pixels'] \
        if result['newly_observed_pixels'] else None
    return result


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'reuse separate existing diagnostics directory')
    scene, plate_path, _, placements, bindings = manifest(layers)
    fit_path = output/'source-phase-fit.json'
    fitted = json.loads(fit_path.read_bytes())
    source_path = layers/'source-report.json'
    require(fitted['input_bindings'].get(str(source_path)) == digest(source_path),
            'source provenance differs from phase fitting')
    source = json.loads(source_path.read_bytes())
    require(source['status'] == 'complete_unpromoted_source_silhouette_hypothesis',
            'original source-state provenance required')
    registry = phase_registry(scene, fitted, source['state_rows'])
    require(all(fitted['input_bindings'].get(name) == checksum for name, checksum in bindings.items()),
            'phase control belongs to different layers')
    verify(fitted['input_bindings'])
    verify(fitted.get('output_bindings', {}))
    bindings.update(fitted['input_bindings'])
    bindings[str(fit_path)] = digest(fit_path)
    originals = [shot/f'f{index:05d}.png' for index in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals,
            'matching complete source frame roster required')
    for path in originals:
        checksum = digest(path)
        require(fitted['input_bindings'].get(str(path)) == checksum, 'source changed since phase fitting')
        bindings[str(path)] = checksum
    for name in ('review_source_phase.py', 'test_review_source_phase.py', 'source_phase_render.py',
                 'test_source_phase_render.py', 'compare_layers.py', 'plate_alpha.py',
                 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    outputs = review_outputs(output, ['source-phase-comparison.mp4', 'source-phase-comparison-report.json',
                                      'source-phase-worst.png'], bindings)
    by_frame = {}
    for layer in scene['layers']:
        for p in layer['placements']:
            by_frame.setdefault(p['frame'], []).append((layer['layer'], p['state'], p['frame']))
    verify(bindings)
    outputs['source-phase-comparison-report.json'].unlink(missing_ok=True)
    plate, coverage = read_plate(plate_path)
    width, height = scene['size']
    cache = lru_cache(maxsize=8)(lambda path: picture(path, 4))
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    rows, worst = [], {}

    def frames():
        for index, path in enumerate(originals):
            original = picture(path, 3).astype(np.float32)/257
            require(original.shape == (height, width, 3), 'source dimensions differ')
            before, before_alpha = sample_plate(plate, coverage, *scene['plate']['at'][index], height, width)
            after, after_alpha = before.copy(), before_alpha.copy()
            for (state_path, x, y), key in zip(placements.get(index, []), by_frame.get(index, []), strict=True):
                state = cache(state_path)
                over_state(before, before_alpha, state, x, y)
                sampled = phase_sample(state, *registry[key])
                over_phase(after, after_alpha, sampled, x, y)
            row = dict(frame=index, **metrics(original, before, after, before_alpha, after_alpha))
            rows.append(row)
            rank = (row['new_bad_over30'], row['new_bad_over10'], row['positive_error_increase_sum'])
            if not worst or rank > tuple(worst['rank']):
                require(cv2.imwrite(str(outputs['source-phase-worst.png']), comparison_frame(
                    [original, checkerboard(before, before_alpha), checkerboard(after, after_alpha)],
                    width, exact_height=height, labels=('ORIGINAL', 'INTEGER DRAWINGS', 'FRACTIONAL DRAWINGS'))),
                    'could not write phase regression review')
                worst.update(frame=index, rank=list(rank))
            print(f'phase review: {index+1}/{len(originals)}', flush=True)
            yield comparison_frame([original, checkerboard(after, after_alpha)], width, exact_height=height,
                                   labels=('ORIGINAL', 'EXPERIMENTAL SUBPIXEL PLACEMENT'))

    try:
        movie = encode(outputs['source-phase-comparison.mp4'], frames(), (height+32, 2*width, 3), len(originals))
        verify(bindings)
        result = dict(status='complete_unpromoted_source_phase_review', frames=rows, totals=summarize(rows),
            movie=movie, worst=worst, input_bindings=bindings,
            output_bindings={str(path): digest(path) for name, path in outputs.items()
                             if name != 'source-phase-comparison-report.json'},
            scope=dict(current_candidate_changed=False, stored_source_rgb_changed=False,
                       stored_alpha_changed=False, plate_changed=False, state_roster_changed=False,
                       physical_placement_changed=any(any(v != 0 for v in p) for p in registry.values()),
                       interpolation='One source drawing resampled geometrically in premultiplied color; no cross-drawing blend.',
                       retimed=False, selection_by_recomposition=False, artifact_free_claim=False,
                       limitation='Fractionally resampled binary masks are not recovered physical alpha mattes.'))
        outputs['source-phase-comparison-report.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        return result
    finally:
        cache.cache_clear()
        cv2.setNumThreads(old_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    print(json.dumps(run(args.shot, args.layers, args.out)['totals']))
