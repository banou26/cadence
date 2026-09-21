"""Review the observed-plate control without changing its producer or accepted layers."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, encode, manifest, metrics, require, review_outputs
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from result_paths import RESULT_ROOT, validate_result_directory
from support_diagnostic import digest, picture, verify


def authenticated_candidate(directory, current_bindings):
    report_path = directory / 'source-edge-context-plate-report.json'
    candidate = directory / 'source-edge-context-plate.png'
    report = json.loads(report_path.read_bytes())
    require(report['status'] == 'unpromoted_source_observed_plate_context_hypothesis',
            'completed source plate context hypothesis required')
    require(all(report['input_bindings'].get(name) == checksum for name, checksum in current_bindings.items()),
            'plate hypothesis extraction differs from current selected layers')
    require(report['output_bindings'].get(str(candidate)) == digest(candidate), 'candidate plate binding differs')
    verify(report['input_bindings'])
    verify(report['output_bindings'])
    return candidate, report, {**current_bindings, **report['input_bindings'],
                              str(candidate): digest(candidate), str(report_path): digest(report_path)}


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostic directory required')
    scene, plate_path, _, placements, bindings = manifest(layers)
    candidate, hypothesis, bindings = authenticated_candidate(output, bindings)
    paths = sorted(shot.glob('f*.png'))
    require(scene['shot'] == shot.name and [p.name for p in paths]
            == [f'f{i:05d}.png' for i in range(scene['frames'])], 'original source roster differs')
    bindings.update({str(path): digest(path) for path in paths})
    for name in ('render_source_plate_context.py', 'test_render_source_plate_context.py', 'compare_layers.py',
                 'plate_alpha.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    prefix = 'source-edge-context-plate'
    outputs = review_outputs(output, [prefix + suffix for suffix in
        ('-comparison.mp4', '-evaluation.json', '-worst.png', '-review-report.json')], bindings)
    plates = [read_plate(path) for path in (plate_path, candidate)]
    require(plates[0][0].shape == plates[1][0].shape, 'plate atlas geometry changed')
    width, height = scene['size']
    rows, worst = [], {}

    @lru_cache(maxsize=8)
    def state(path):
        return picture(path, 4)

    def frames():
        for index, path in enumerate(paths):
            original = picture(path, 3).astype(np.float32) / 257.
            require(original.shape == (height, width, 3), 'source dimensions differ')
            colors, opacity = [], []
            for plate in plates:
                color, alpha = sample_plate(*plate, *scene['plate']['at'][index], height, width)
                for name, x, y in placements.get(index, []):
                    over_state(color, alpha, state(name), x, y)
                colors.append(color)
                opacity.append(alpha)
            row = metrics(original, *colors, *opacity)
            rows.append(dict(row, frame=index))
            common = (opacity[0] == 1) & (opacity[1] == 1)
            errors = [np.abs(color - original).max(axis=2) for color in colors]
            increase = np.where(common, errors[1] - errors[0], -np.inf)
            y, x = map(int, np.unravel_index(increase.argmax(), increase.shape))
            if common.any() and (not worst or float(increase[y, x]) > worst['increase']):
                y0, y1, x0, x1 = max(0, y - 72), min(height, y + 73), max(0, x - 72), min(width, x + 73)
                crop = np.s_[y0:y1, x0:x1]
                panel = comparison_frame([original[crop], checkerboard(colors[0], opacity[0])[crop],
                    checkerboard(colors[1], opacity[1])[crop]], 145, exact_height=y1 - y0,
                    labels=(f'ORIGINAL F{index} {x},{y}', 'CURRENT PLATE', 'SOURCE CONTEXT'))
                require(cv2.imwrite(str(outputs[prefix + '-worst.png']), panel), 'failed to save worst crop')
                worst.update(frame=index, source_xy=[x, y], increase=float(increase[y, x]),
                    before_error=float(errors[0][y, x]), after_error=float(errors[1][y, x]),
                    source_BGR=original[y, x].tolist(), before_BGR=colors[0][y, x].tolist(),
                    after_BGR=colors[1][y, x].tolist())
            if index % 20 == 0:
                print(json.dumps(dict(frame=index, new_over30=row['new_bad_over30'],
                                      healed_over30=row['healed_over30'])), flush=True)
            yield comparison_frame([original, checkerboard(colors[1], opacity[1])], width, exact_height=height,
                                   labels=('ORIGINAL', 'EXPERIMENTAL OBSERVED PLATE'))

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        video = encode(outputs[prefix + '-comparison.mp4'], frames(), (height + 32, width * 2, 3), len(paths))
    finally:
        cv2.setNumThreads(threads)
    require(len(rows) == len(paths), 'incomplete evaluated sequence')
    verify(bindings)
    keys = ('compared_pixels', 'before_unknown_pixels', 'after_unknown_pixels', 'newly_unknown_pixels',
        'newly_observed_pixels', 'changed_composite_pixels', 'before_over10', 'after_over10', 'new_bad_over10',
        'healed_over10', 'newly_observed_over10', 'before_over30', 'after_over30', 'new_bad_over30', 'healed_over30',
        'newly_observed_over30', 'before_error_sum', 'after_error_sum', 'newly_observed_error_sum',
        'positive_error_increase_sum')
    totals = {key: sum(row[key] or 0 for row in rows) for key in keys}
    totals['newly_observed_mean_max_channel_error'] = (totals['newly_observed_error_sum'] /
        totals['newly_observed_pixels'] if totals['newly_observed_pixels'] else None)
    report = dict(status='complete_unpromoted_full_sequence_plate_context_evaluation', frames=len(rows),
        totals=totals, worst=worst, rows=rows, input_layer_masks_and_placements_unchanged=True,
        source_control_thresholds_unchanged=True, selected_evidence_frames=hypothesis['selected_frames'],
        quality_claim=False, video=video, input_bindings=bindings,
        output_bindings={str(path): digest(path) for name, path in outputs.items()
            if path.exists() and name.endswith(('.mp4', '.png'))})
    outputs[prefix + '-evaluation.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    report['evaluation_sha256'] = digest(outputs[prefix + '-evaluation.json'])
    outputs[prefix + '-review-report.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(totals=totals, worst=worst, video=video['path'])), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
