"""Source-pinned ownership witnesses for the expanded clear-view fringe trial."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from audit_source_phase_joint import POINTS, POINT_SOURCE_SHA256, alpha_at, population_score
from compare_layers import comparison_frame, manifest, metrics, require, review_outputs
from layer_files import state_paths
from plate_alpha import checkerboard, read_plate, sample_plate
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry
from source_ownership_controls import (
    FLAT_REGIONS_SHA256, REGRESSION_SOURCE_SHA256, SOURCE_SHA256,
    frozen_witnesses, population_of, regression_witnesses,
)
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    review_path = output/'source-clear-outline-review.json'
    review = json.loads(review_path.read_bytes())
    require(review['status'] == 'complete_unpromoted_source_clear_outline_review', 'completed clear-view review required')
    verify(review['input_bindings'])
    verify(review['output_bindings'])
    scene, _, _, _, inputs = manifest(layers)
    require(all(review['input_bindings'].get(name) == value for name, value in inputs.items()),
            'current layers differ from clear-view review')
    bindings = {**review['input_bindings'], str(review_path): digest(review_path)}
    paths = [output/'source-clear-outline.json', output/'source-clear-outline.npz',
             output/'source-phase-fit.json', layers/'source-report.json', output/'source-edge-context-plate.png']
    require(all(bindings.get(str(path)) == digest(path) for path in paths), 'review misses an exact render dependency')
    proposal = json.loads(paths[0].read_bytes())
    rows = {(row['layer'], row['state']): row for row in proposal['states']}
    source_rows = json.loads(paths[3].read_bytes())['state_rows']
    phases = phase_registry(scene, json.loads(paths[2].read_bytes()), source_rows)
    controls, _ = frozen_witnesses(output/'source-ownership-controls.json')
    controls.extend(regression_witnesses(output/'source-composite-regression.json'))
    controls.extend(dict(row, population='point', frozen_source_box=None) for row in POINTS)
    for path in (output/'source-ownership-controls.json', output/'source-composite-regression.json'):
        bindings[str(path)] = digest(path)
    for name in ('audit_source_clear_outline.py', 'test_audit_source_clear_outline.py', 'audit_source_phase_joint.py',
                 'source_ownership_controls.py', 'reconstruct.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    require(digest(Path(reconstruct.__file__)) == FLAT_REGIONS_SHA256, 'witness source-region producer differs')
    files = review_outputs(output, ('source-clear-outline-audit.json', 'source-clear-outline-audit.png'), bindings)
    originals = {**SOURCE_SHA256, **REGRESSION_SOURCE_SHA256, **POINT_SOURCE_SHA256}
    width, height = scene['size']
    plate = read_plate(paths[4])
    results, panels, replayed = [], [], []
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)

    @lru_cache(maxsize=8)
    def saved(path):
        return picture(path, 4)

    try:
        with np.load(paths[1], allow_pickle=False) as masks:
            for frame in sorted({control['frame'] for control in controls}):
                path = shot/f'f{frame:05d}.png'
                require(digest(path) == originals[frame] == bindings.get(str(path)), 'reviewed original source changed')
                raw = picture(path, 3)
                original = raw.astype(np.float32)/257.
                chosen = [c for c in controls if c['frame'] == frame]
                regions = reconstruct.flat_regions(raw)[1] if any(c['population'] != 'point' for c in chosen) \
                    else np.zeros((height, width), np.int32)
                before, before_alpha = sample_plate(*plate, *scene['plate']['at'][frame], height, width)
                after, after_alpha = before.copy(), before_alpha.copy()
                layer_alpha = {}
                for layer in scene['layers']:
                    states = state_paths(layers, layer)
                    for place in (p for p in layer['placements'] if p['frame'] == frame):
                        key = layer['layer'], place['state']
                        state, row = saved(states[key[1]]), rows[key]
                        alphas = []
                        for name, color, alpha in (('prior', before, before_alpha), ('accepted', after, after_alpha)):
                            fringe = expand_mask(masks[row['masks'][name]], row['shape'])
                            sampled = phase_sample(add_fringe(state, fringe), *phases[*key, frame])
                            over_phase(color, alpha, sampled, place['x'], place['y'])
                            full = np.zeros((height, width), np.float32)
                            alpha_at(full, sampled.alpha, place['x']+sampled.offset[0], place['y']+sampled.offset[1])
                            alphas.append(full)
                        layer_alpha[layer['layer']] = alphas
                numerical = metrics(original, before, after, before_alpha, after_alpha)
                require(numerical == review['frames'][frame]['metrics'], 'independent sparse frame replay differs')
                replayed.append(frame)
                for control in chosen:
                    selection = population_of(regions, control, control['frozen_source_box'])
                    pair = layer_alpha.get(control['layer'], [np.zeros((height, width), np.float32)]*2)
                    error = [np.abs(image-original).max(axis=2)[selection] for image in (before, after)]
                    row = dict(name=control['name'], frame=frame, layer=control['layer'], expected=control['expected'],
                        previous_joint=population_score(pair[0], selection), new=population_score(pair[1], selection),
                        previous_mean_error=float(error[0].mean()), new_mean_error=float(error[1].mean()),
                        previous_known=int((before_alpha[selection] == 1).sum()), new_known=int((after_alpha[selection] == 1).sum()))
                    if 'point' in control:
                        x, y = control['point']
                        row['point'] = [x, y]
                        left, top = max(0, min(width-129, x-64)), max(0, min(height-129, y-64))
                        crop = np.s_[top:top+129, left:left+129]
                        panels.append(comparison_frame([original[crop], checkerboard(before, before_alpha)[crop],
                                                        checkerboard(after, after_alpha)[crop]], 129, exact_height=129,
                            labels=(f'F{frame} {x},{y}', 'PREVIOUS JOINT', 'CLEAR-VIEW EDGE')))
                    results.append(row)
                print(f'clear-view ownership audit: frame{frame}', flush=True)
    finally:
        saved.cache_clear()
        cv2.setNumThreads(old_threads)
    verify(bindings)
    require(cv2.imwrite(str(files['source-clear-outline-audit.png']), np.concatenate(panels)), 'failed to write native witnesses')
    result = dict(status='complete_source_clear_outline_witness_audit', controls=results, exact_replayed_frames=replayed,
        input_bindings=bindings, output_bindings={str(files['source-clear-outline-audit.png']): digest(files['source-clear-outline-audit.png'])},
        scope=dict(evaluation_only=True, manual_points_used_for_inference=False, current_changed=False,
            caveat='Sparse source-pinned controls are not whole-shot ownership truth; original six regions are source homes. '
                'Pixel errors on partially unsupported data are diagnostic, not measured observed-image accuracy.'))
    files['source-clear-outline-audit.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
