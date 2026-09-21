"""Sparse source-reviewed ownership checks of the unpromoted joint reconstruction.

Evaluation locations never enter registration, plate recovery, or mask inference.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import comparison_frame, manifest, require, review_outputs
from layer_files import state_paths
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry
from source_ownership_controls import (
    FLAT_REGIONS_SHA256, REGRESSION_SOURCE_SHA256, SOURCE_SHA256,
    frozen_witnesses, population_of, regression_witnesses,
)
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


POINTS = (
    dict(name='coat-contour-f93', frame=93, layer=1, point=[569, 913], expected='foreground'),
    dict(name='coat-contour-f94', frame=94, layer=1, point=[568, 913], expected='foreground'),
    dict(name='canvas-fold-f88', frame=88, layer=1, point=[658, 673], expected='background'),
    dict(name='canvas-lower-fold-f68', frame=68, layer=1, point=[896, 765], expected='background'),
    dict(name='awning-structure-f36', frame=36, layer=1, point=[1184, 672], expected='background'),
)
POINT_SOURCE_SHA256 = {
    36: 'c81e67424f040895ea667676162fae3d9075e61edd49a47ee16547e0dbcbd110',
    68: '3d6405d52686b483c4b25928771d24cbf32b3ba6272891b69066922a88789aa7',
    88: '8f4d77e8dea5e237876ec8fc43fcb5493b7d590402d6a8fecb2f3ffc4288cec5',
    93: '2611c6c92500909b131a9355cf3238729c09ae41150ab3354e8013790c9d5187',
    94: 'b4c1932cb7fd8842d2bf12151b418fcd47434d8f3e7b5d0a66a4e9555b278f92',
}


def alpha_at(canvas, values, x, y):
    """Place one already sampled layer's alpha; there is one state per frame/layer."""
    require(canvas.ndim == values.ndim == 2 and canvas.dtype == values.dtype == np.float32,
            'float32 alpha planes required')
    h, w = canvas.shape
    sh, sw = values.shape
    left, top, right, bottom = max(0, x), max(0, y), min(w, x+sw), min(h, y+sh)
    if right > left and bottom > top:
        canvas[top:bottom, left:right] = values[top-y:bottom-y, left-x:right-x]


def population_score(alpha, selected):
    require(alpha.shape == selected.shape and alpha.dtype == np.float32 and selected.dtype == bool,
            'matching float32 alpha and boolean witness population required')
    values = alpha[selected]
    return dict(pixels=len(values), present_pixels=int((values > 0).sum()),
                opaque_pixels=int((values == 1).sum()), alpha_mass=float(values.sum(dtype=np.float64)))


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing diagnostics directory required')
    joint_path = output/'source-phase-joint-report.json'
    joint = json.loads(joint_path.read_bytes())
    require(joint['status'] == 'complete_unpromoted_source_phase_joint_review', 'complete joint review required')
    verify(joint['input_bindings'])
    verify(joint['output_bindings'])
    scene, current_plate, _, _, checked = manifest(layers)
    require(all(joint['input_bindings'].get(name) == value for name, value in checked.items()),
            'joint review belongs to different layers')
    bindings = {**joint['input_bindings'], str(joint_path): digest(joint_path)}
    proposal_path, archive = output/'source-supported-outline.json', output/'source-supported-outline.npz'
    source_path, fit_path = layers/'source-report.json', output/'source-phase-fit.json'
    plate_path = output/'source-edge-context-plate.png'
    for path in (proposal_path, archive, plate_path, source_path, fit_path):
        require(bindings.get(str(path)) == digest(path), 'joint review omits an exact candidate dependency')
    proposal = json.loads(proposal_path.read_bytes())
    proposal_rows = {(row['layer'], row['state']): row for row in proposal['states']}
    provenance = json.loads(source_path.read_bytes())['state_rows']
    homes = {(row['layer'], row['state']): row['home'] for row in provenance}
    registry = phase_registry(scene, json.loads(fit_path.read_bytes()), provenance)

    witness_path, regression_path = output/'source-ownership-controls.json', output/'source-composite-regression.json'
    controls, _ = frozen_witnesses(witness_path)
    controls.extend(regression_witnesses(regression_path))
    controls.extend(dict(row, population='point', frozen_source_box=None) for row in POINTS)
    for path in (witness_path, regression_path):
        bindings[str(path)] = digest(path)
    for name in ('audit_source_phase_joint.py', 'test_audit_source_phase_joint.py',
                 'source_ownership_controls.py', 'reconstruct.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    require(digest(Path(reconstruct.__file__)) == FLAT_REGIONS_SHA256, 'source witness segmentation changed')
    outputs = review_outputs(output, ('source-phase-joint-audit.json', 'source-phase-joint-audit.png'), bindings)
    verify(bindings)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    plates = [read_plate(current_plate), read_plate(plate_path)]
    width, height = scene['size']
    rows, panels = [], []
    source_hashes = {**SOURCE_SHA256, **REGRESSION_SOURCE_SHA256, **POINT_SOURCE_SHA256}

    @lru_cache(maxsize=8)
    def state(path):
        return picture(path, 4)

    try:
        with np.load(archive, allow_pickle=False) as masks:
            for frame in sorted({row['frame'] for row in controls}):
                path = shot/f'f{frame:05d}.png'
                require(bindings.get(str(path)) == digest(path), 'reviewed source differs from joint input')
                if frame in source_hashes:
                    require(digest(path) == source_hashes[frame], 'original immutable witness changed')
                source = picture(path, 3)
                original = source.astype(np.float32)/257.
                selected = [row for row in controls if row['frame'] == frame]
                regions = reconstruct.flat_regions(source)[1] if any(row['population'] != 'point' for row in selected) \
                    else np.zeros((height, width), np.int32)
                before, old_coverage = sample_plate(*plates[0], *scene['plate']['at'][frame], height, width)
                after, new_coverage = sample_plate(*plates[1], *scene['plate']['at'][frame], height, width)
                alpha, membership = {}, {}
                for layer in scene['layers']:
                    files = state_paths(layers, layer)
                    places = [p for p in layer['placements'] if p['frame'] == frame]
                    for place in places:
                        key = layer['layer'], place['state']
                        row = proposal_rows[key]
                        saved = state(files[key[1]])
                        added = expand_mask(masks[row['masks']['proposed']], row['shape'])
                        before_alpha, after_alpha = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
                        phase = registry[*key, frame]
                        moved = phase_sample(add_fringe(saved, added), *phase)
                        over_state(before, old_coverage, saved, place['x'], place['y'])
                        over_phase(after, new_coverage, moved, place['x'], place['y'])
                        alpha_at(before_alpha, saved[..., 3].astype(np.float32)/65535., place['x'], place['y'])
                        alpha_at(after_alpha, moved.alpha, place['x']+moved.offset[0], place['y']+moved.offset[1])
                        alpha[layer['layer']] = before_alpha, after_alpha
                        membership[layer['layer']] = dict(state=key[1], home=homes[key], selected_sampling_phase=list(phase))
                for control in selected:
                    lid = control['layer']
                    population = population_of(regions, control, control['frozen_source_box'])
                    before_alpha, after_alpha = alpha.get(lid, (np.zeros((height, width), np.float32),)*2)
                    scores = [population_score(values, population) for values in (before_alpha, after_alpha)]
                    errors = [np.abs(image-original).max(axis=2)[population] for image in (before, after)]
                    row = dict(name=control['name'], frame=frame, layer=lid, expected=control['expected'],
                        current=scores[0], joint=scores[1], membership=membership.get(lid),
                        known_current=int((old_coverage[population] == 1).sum()),
                        known_joint=int((new_coverage[population] == 1).sum()),
                        current_mean_error=float(errors[0].mean()), joint_mean_error=float(errors[1].mean()))
                    if 'point' in control:
                        x, y = control['point']
                        row['point'] = [x, y]
                        left, top = max(0, min(width-129, x-64)), max(0, min(height-129, y-64))
                        crop = np.s_[top:top+129, left:left+129]
                        panels.append(comparison_frame([original[crop], checkerboard(before, old_coverage)[crop],
                                                        checkerboard(after, new_coverage)[crop]],
                            129, exact_height=129, labels=(f'F{frame} {x},{y}', 'CURRENT', 'JOINT TRIAL')))
                    rows.append(row)
                print(f'joint ownership audit: frame{frame}', flush=True)
    finally:
        state.cache_clear()
        cv2.setNumThreads(old_threads)
    verify(bindings)
    require(cv2.imwrite(str(outputs['source-phase-joint-audit.png']), np.concatenate(panels)),
            'could not write native joint witnesses')
    result = dict(status='complete_evaluation_only_joint_witness_audit', controls=rows,
        scope=dict(evaluation_only=True, current_changed=False, inference_uses_witnesses=False,
            artifact_free_claim=False, limitation='Sparse reviewed ownership, not a full-shot alpha ground truth. '
                'Source-home controls do not test fractional motion. Error on partly unknown pixels is only diagnostic.'),
        input_bindings=bindings, output_bindings={str(outputs['source-phase-joint-audit.png']):
                                                digest(outputs['source-phase-joint-audit.png'])})
    outputs['source-phase-joint-audit.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
