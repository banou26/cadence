"""Evaluation-only source sampling-phase trace; never edit or select layer masks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from support_diagnostic import digest, picture, verify


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics', *,
        layer_id=1, evaluation_frame=94, point=(568, 913)):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    report_path = output / 'source-supported-outline.json'
    mask_path = output / 'source-supported-outline.npz'
    report = json.loads(report_path.read_bytes())
    require(report['status'] == 'complete_unpromoted_source_supported_outline_control',
            'completed supported-outline control required')
    verify(report['input_bindings'])
    verify(report['output_bindings'])
    require(report['output_bindings'].get(str(mask_path)) == digest(mask_path), 'outline mask binding differs')
    scene, _, _, _, bindings = manifest(layers)
    require(all(report['input_bindings'].get(name) == value for name, value in bindings.items()),
            'current manifest or layer files differ from supported control')
    bindings.update(report['input_bindings'])
    bindings.update({str(report_path): digest(report_path), str(mask_path): digest(mask_path),
                     str(Path(__file__).resolve()): digest(Path(__file__).resolve())})
    layer = next(layer for layer in scene['layers'] if layer['layer'] == layer_id)
    placement = next(p for p in layer['placements'] if p['frame'] == evaluation_frame)
    index = placement['state']
    row = next(row for row in report['states'] if (row['layer'], row['state']) == (layer_id, index))
    home, origin = row['home'], row['origin']
    height, width = row['shape']
    with np.load(mask_path, allow_pickle=False) as data:
        proposed = np.unpackbits(data[row['masks']['proposed']], axis=-1)[:, :width].astype(bool)
        accepted = np.unpackbits(data[row['masks']['accepted']], axis=-1)[:, :width].astype(bool)
    require(proposed.shape == accepted.shape == (height, width), 'state mask dimensions differ')
    px, py = point[0] - placement['x'], point[1] - placement['y']
    require(0 <= px < width and 0 <= py < height and proposed[py, px],
            'reviewed point must belong to a proposed source fringe')
    _, labels = cv2.connectedComponents(proposed.astype(np.uint8), connectivity=8)
    component = int(labels[py, px])
    component_mask = labels == component
    ys, xs = np.nonzero(component_mask)
    source_path = state_paths(layers, layer)[index]
    source = picture(source_path, 4)[..., :3].astype(np.float32) / 257.
    members = [p for p in layer['placements'] if p['state'] == index]
    sources = [shot / f'f{p["frame"]:05d}.png' for p in members]
    for path in sources:
        require(report['input_bindings'].get(str(path)) == digest(path), 'held original binding differs')
    files = review_outputs(output, ('source-supported-outline-phase.json', 'source-supported-outline-phase.png'), bindings)
    files['source-supported-outline-phase.json'].unlink(missing_ok=True)
    left, top, right, bottom = max(0, px - 72), max(0, py - 72), min(width, px + 73), min(height, py + 73)
    gy, gx = np.mgrid[top:bottom, left:right].astype(np.float32)
    rows, panels = [], []
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for member, path in zip(members, sources):
            frame = member['frame']
            original = picture(path, 3).astype(np.float32) / 257.
            require(top + member['y'] >= 0 and left + member['x'] >= 0
                    and bottom + member['y'] <= original.shape[0] and right + member['x'] <= original.shape[1],
                    'review crop must be fully visible')
            camera_delta = np.asarray(scene['plate']['at'][frame]) - scene['plate']['at'][home]
            placement_delta = np.asarray([member['x'], member['y']]) - origin
            phase = camera_delta + placement_delta
            mx, my = (xs.astype(np.float32) + phase[0]).astype(np.float32).reshape(1, -1), \
                     (ys.astype(np.float32) + phase[1]).astype(np.float32).reshape(1, -1)
            fractional = cv2.remap(source, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]
            actual = original[ys + member['y'], xs + member['x']]
            errors = [np.abs(actual - version).max(axis=1) for version in (source[ys, xs], fractional)]
            scores = []
            for error in errors:
                worst = int(error.argmax())
                scores.append(dict(mean_max_channel_codes=float(error.mean()), max_channel_codes=float(error.max()),
                    over30_pixels=int((error > 30).sum()),
                    worst_source_xy=[int(xs[worst] + origin[0]), int(ys[worst] + origin[1])],
                    worst_screen_xy=[int(xs[worst] + member['x']), int(ys[worst] + member['y'])]))
            rows.append(dict(frame=frame, camera_pose=scene['plate']['at'][frame],
                supplied_camera_delta=camera_delta.tolist(), frozen_placement=[member['x'], member['y']],
                frozen_placement_delta=placement_delta.tolist(), supplied_sampling_phase=phase.tolist(),
                integer_source_copy=scores[0], camera_phase_source_copy=scores[1]))
            current = original[top+member['y']:bottom+member['y'], left+member['x']:right+member['x']]
            mapped = cv2.remap(source, gx + np.float32(phase[0]), gy + np.float32(phase[1]),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            marked = current.copy()
            marked[component_mask[top:bottom, left:right]] = (255, 0, 255)
            panels.append(comparison_frame([current, source[top:bottom, left:right], mapped, marked],
                right - left, exact_height=bottom - top,
                labels=(f'ORIGINAL F{frame}', 'INTEGER RGB', 'PHASE RGB', 'REJECTED EDGE')))
            del original
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    require(cv2.imwrite(str(files['source-supported-outline-phase.png']), np.concatenate(panels)),
            'could not write native source phase diagnostic')
    result = dict(status='complete_evaluation_only_source_sampling_phase_trace',
        layer=layer_id, state=index, source_home=home, reviewed_frame=evaluation_frame,
        reviewed_screen_xy=list(point), reviewed_home_xy=[px + origin[0], py + origin[1]],
        component=component, component_pixels=len(xs), accepted_component_pixels=int(accepted[component_mask].sum()),
        producer_component=next(c for c in row['components'] if c['component'] == component), rows=rows,
        scope=dict(evaluation_only=True, inference_refit=False, inferred_motion=False, threshold_changes=False,
            applied=False, masks_modified=False, poses_modified=False, source_homes_modified=False,
            formula='sampling phase = supplied frame camera pose - home camera pose '
                    '+ frozen frame layer placement - chosen original crop origin',
            limitation='This is a local source RGB sampling diagnostic, not a rendered alpha-matte correction. '
                       'Supplied camera phase is not certified object motion; remaining error can include noise, '
                       'registration, raster filtering and background-dependent mixed fringe colors.'),
        input_bindings=bindings, output_bindings={str(files['source-supported-outline-phase.png']):
                                                digest(files['source-supported-outline-phase.png'])})
    files['source-supported-outline-phase.json'].write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(component=component, pixels=len(xs), rows=rows)), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1] / 'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    parser.add_argument('--layer', type=int, default=1)
    parser.add_argument('--frame', type=int, default=94)
    parser.add_argument('--point', type=int, nargs=2, default=(568, 913))
    args = parser.parse_args()
    run(args.shot, args.layers, args.out, layer_id=args.layer, evaluation_frame=args.frame, point=args.point)
