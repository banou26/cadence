"""Independent native edge/coverage diagnosis of a frozen source-phase review."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, manifest, metrics, require, review_outputs
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_phase import phase_registry
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


def over_field(canvas, alpha, x, y, contribution=None):
    height, width = canvas.shape
    sh, sw = alpha.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + sw), min(height, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    crop, area = np.s_[y0-y:y1-y, x0-x:x1-x], np.s_[y0:y1, x0:x1]
    value = alpha if contribution is None else contribution
    canvas[area] = value[crop] + canvas[area] * (1 - alpha[crop])


def coverage_loss(before, after, bounds):
    require(before.shape == after.shape == bounds.shape and before.ndim == 2,
            'matching scene coverage and visible source-boundary contribution required')
    lost = (before == 1) & (after < 1)
    deficit = (1 - after[lost]).astype(np.float64)
    return dict(pixels=int(lost.sum()), missing_opacity_mass=float(deficit.sum()),
        full_zero=int((lost & (after == 0)).sum()), near_one_roundoff=int((lost & (after >= 1 - 1e-6)).sum()),
        opacity_under_quarter=int((lost & (after < .25)).sum()),
        opacity_quarter_to_threequarters=int((lost & (after >= .25) & (after < .75)).sum()),
        opacity_threequarters_to_one=int((lost & (after >= .75)).sum()),
        source_crop_boundary_pixels=int((lost & (bounds > 0)).sum()),
        internal_matte_boundary_pixels=int((lost & (bounds == 0)).sum()))


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostic directory required')
    receipt_path = output/'source-phase-comparison-report.json'
    receipt = json.loads(receipt_path.read_bytes())
    verify(receipt['input_bindings'])
    verify(receipt['output_bindings'])
    scene, plate_path, _, placements, bindings = manifest(layers)
    require(all(receipt['input_bindings'].get(name) == value for name, value in bindings.items()),
            'selected layer inputs differ from frozen phase review')
    bindings = {**receipt['input_bindings'], str(receipt_path): digest(receipt_path)}
    fitted = json.loads((output/'source-phase-fit.json').read_bytes())
    sources = json.loads((layers/'source-report.json').read_bytes())['state_rows']
    registry = phase_registry(scene, fitted, sources)
    source_rows = {(row['layer'], row['state']): row for row in sources}
    for name in ('source_phase_damage.py', 'test_source_phase_damage.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    outputs = review_outputs(output, ['source-phase-damage.json', 'source-phase-damage.png'], bindings)
    by_frame = {}
    for layer in scene['layers']:
        for row in layer['placements']:
            by_frame.setdefault(row['frame'], []).append((layer['layer'], row['state'], row['frame']))
    width, height = scene['size']
    plate, plate_alpha = read_plate(plate_path)
    rows, candidates = [], []
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)

    @lru_cache(maxsize=8)
    def state(path):
        return picture(path, 4)

    try:
        for frame in range(scene['frames']):
            path = shot/f'f{frame:05d}.png'
            require(bindings.get(str(path)) == digest(path), 'original source differs')
            original = picture(path, 3).astype(np.float32)/257.
            before, old_alpha = sample_plate(plate, plate_alpha, *scene['plate']['at'][frame], height, width)
            plate_color, plate_coverage = before.copy(), old_alpha.copy()
            after, new_alpha = before.copy(), old_alpha.copy()
            old_fg, new_fg, source_bounds, original_bounds = [np.zeros((height, width), np.float32) for _ in range(4)]
            overlap = np.zeros((height, width), np.float32)
            rendered = []
            for (state_path, x, y), key in zip(placements.get(frame, []), by_frame.get(frame, []), strict=True):
                drawing = state(state_path)
                phase = registry[key]
                sampled = phase_sample(drawing, *phase)
                over_state(before, old_alpha, drawing, x, y)
                over_phase(after, new_alpha, sampled, x, y)
                native_alpha = drawing[..., 3].astype(np.float32)/65535.
                over_field(old_fg, native_alpha, x, y)
                over_field(new_fg, sampled.alpha, x+sampled.offset[0], y+sampled.offset[1])
                over_field(source_bounds, sampled.alpha, x+sampled.offset[0], y+sampled.offset[1],
                           sampled.alpha * (~sampled.source_whole))
                origin = source_rows[key[:2]]['crop_origin']
                source_x = np.arange(sampled.alpha.shape[1]) + sampled.offset[0] + phase[0] + origin[0]
                source_y = np.arange(sampled.alpha.shape[0]) + sampled.offset[1] + phase[1] + origin[1]
                outside_original = (source_x[None, :] < 0) | (source_x[None, :] > width-1) \
                    | (source_y[:, None] < 0) | (source_y[:, None] > height-1)
                over_field(original_bounds, sampled.alpha, x+sampled.offset[0], y+sampled.offset[1],
                           sampled.alpha * outside_original)
                occupancy = np.zeros((height, width), np.float32)
                over_field(occupancy, native_alpha, x, y)
                over_field(occupancy, sampled.alpha, x+sampled.offset[0], y+sampled.offset[1])
                overlap += occupancy > 0
                rendered.append((key, x, y, phase, sampled, native_alpha))
            reproduced = metrics(original, before, after, old_alpha, new_alpha)
            expected = {key: value for key, value in receipt['frames'][frame].items() if key != 'frame'}
            require(reproduced == expected, f'phase metrics failed exact replay at frame{frame}')
            old_error, new_error = [np.abs(image-original).max(axis=2) for image in (before, after)]
            common = (old_alpha == 1) & (new_alpha == 1)
            bad = common & (old_error <= 30) & (new_error > 30)
            lost = (old_alpha == 1) & (new_alpha < 1)
            interior = (old_fg == 1) & (new_fg == 1) & (source_bounds == 0)
            row = dict(frame=frame, coverage=coverage_loss(old_alpha, new_alpha, source_bounds),
                new_over30=int(bad.sum()), new_over30_opaque_interior=int((bad & interior).sum()),
                new_over30_matte_edge=int((bad & ~interior).sum()),
                new_over30_visible_source_bounds=int((bad & (source_bounds > 0)).sum()),
                new_over30_multilayer_contact=int((bad & (overlap > 1)).sum()),
                visible_source_boundary_pixels=int((source_bounds > 0).sum()),
                source_boundary_contribution_mass=float(source_bounds.sum(dtype=np.float64)),
                source_boundary_under_known_scene=int(((source_bounds > 0) & (new_alpha == 1)).sum()),
                original_image_boundary_pixels=int((original_bounds > 0).sum()),
                original_image_boundary_under_known_scene=int(((original_bounds > 0) & (new_alpha == 1)).sum()))
            rows.append(row)
            # Other agent owns F93/94 and touching-layer diagnosis; this selection is evaluation-only.
            pools = [('new_over30', bad & (overlap <= 1), np.maximum(new_error-old_error, 0)),
                     ('new_unknown', lost & (overlap <= 1), 1-new_alpha),
                     ('source_boundary', (source_bounds > 0) & (overlap <= 1), source_bounds)]
            if frame not in (93, 94):
                for kind, pool, strength in pools:
                    if not pool.any():
                        continue
                    count, labels = cv2.connectedComponents(cv2.dilate(pool.astype(np.uint8),
                        np.ones((3, 3), np.uint8)), connectivity=8)
                    values = np.bincount(labels[pool], weights=strength[pool], minlength=count)
                    for label in np.argsort(values)[-2:][::-1]:
                        if label == 0 or values[label] <= 0:
                            continue
                        component = pool & (labels == label)
                        y, x = map(int, np.unravel_index(np.where(component, strength, -1).argmax(), pool.shape))
                        x0, y0 = max(0, min(width-129, x-64)), max(0, min(height-129, y-64))
                        crop = np.s_[y0:y0+129, x0:x0+129]
                        fg_images = [np.repeat((255*mask[crop])[..., None], 3, axis=2) for mask in (old_fg, new_fg)]
                        panel = comparison_frame([original[crop], checkerboard(before, old_alpha)[crop],
                            checkerboard(after, new_alpha)[crop], *fg_images], 129, exact_height=129,
                            labels=(f'F{frame} {x},{y}', 'INTEGER', 'PHASE', 'OLD FG ALPHA', 'PHASE FG ALPHA'))
                        for column in range(5):
                            cv2.drawMarker(panel, (column*129+x-x0, 32+y-y0), (0, 255, 0),
                                           cv2.MARKER_CROSS, 9, 1)
                        owners = []
                        for key, px, py, phase, sampled, native_alpha in rendered:
                            sx, sy = x-px, y-py
                            tx, ty = sx-sampled.offset[0], sy-sampled.offset[1]
                            old = float(native_alpha[sy, sx]) if 0 <= sy < native_alpha.shape[0] and 0 <= sx < native_alpha.shape[1] else 0.
                            new = float(sampled.alpha[ty, tx]) if 0 <= ty < sampled.alpha.shape[0] and 0 <= tx < sampled.alpha.shape[1] else 0.
                            if old or new:
                                inside = 0 <= ty < sampled.alpha.shape[0] and 0 <= tx < sampled.alpha.shape[1]
                                owners.append(dict(layer=key[0], state=key[1], home=source_rows[key[:2]]['home'],
                                    frozen_placement=[px, py], sampling_phase=list(phase), old_alpha=old, new_alpha=new,
                                    source_xy=[sx+phase[0], sy+phase[1]],
                                    original_source_xy=[sx+phase[0]+source_rows[key[:2]]['crop_origin'][0],
                                                        sy+phase[1]+source_rows[key[:2]]['crop_origin'][1]],
                                    source_whole=bool(sampled.source_whole[ty, tx]) if inside else False,
                                    source_validity=float(sampled.source_validity[ty, tx]) if inside else 0.))
                        candidates.append(dict(kind=kind, frame=frame, source_xy=[x, y],
                            atlas_xy=[x+scene['plate']['at'][frame][0], y+scene['plate']['at'][frame][1]],
                            native_crop=[x0, y0, x0+129, y0+129], component_pixels=int(component.sum()),
                            component_strength=float(values[label]), before_error=float(old_error[y, x]),
                            after_error=float(new_error[y, x]), before_opacity=float(old_alpha[y, x]),
                            after_opacity=float(new_alpha[y, x]), plate_opacity=float(plate_coverage[y, x]),
                            plate_BGR=plate_color[y, x].tolist(), source_BGR=original[y, x].tolist(),
                            before_BGR=before[y, x].tolist(), after_BGR=after[y, x].tolist(), owners=owners, panel=panel))
            if frame % 20 == 0:
                print(json.dumps(row), flush=True)
    finally:
        cv2.setNumThreads(old_threads)
    selected = []
    for kind, number in [('new_over30', 3), ('new_unknown', 2), ('source_boundary', 1)]:
        count = 0
        for row in sorted((r for r in candidates if r['kind'] == kind), key=lambda r: r['component_strength'], reverse=True):
            if any(np.linalg.norm(np.asarray(row['atlas_xy'])-other['atlas_xy']) < 90 for other in selected):
                continue
            selected.append(row)
            count += 1
            if count == number:
                break
    totals = {key: sum(row[key] for row in rows) for key in rows[0] if key not in ('frame', 'coverage')}
    totals['coverage'] = {key: sum(row['coverage'][key] for row in rows) for key in rows[0]['coverage']}
    require(totals['coverage']['pixels'] == receipt['totals']['newly_unknown_pixels']
            and totals['new_over30'] == receipt['totals']['new_bad_over30'], 'full-shot totals differ')
    verify(bindings)
    require(selected and cv2.imwrite(str(outputs['source-phase-damage.png']),
                                    np.concatenate([row['panel'] for row in selected])), 'could not save native diagnostic')
    for row in candidates:
        row.pop('panel')
    result = dict(status='complete_exact_phase_composite_replay_edge_diagnostic', totals=totals, rows=rows,
        selected=selected, selection='Three disjoint atlas neighborhoods by new>30 positive error increase, plus two '
            'disjoint coverage-loss neighborhoods and one visible source-boundary neighborhood if present. '
            'Excludes F93/94 and multilayer-contact pixels covered by another audit.',
        input_bindings=bindings, output_bindings={str(outputs['source-phase-damage.png']): digest(outputs['source-phase-damage.png'])},
        inference_changed=False, current_candidate_changed=False, quality_claim=False,
        caution='Newly unknown pixel count includes any fractional loss, not just fully empty pixels. Source rectangle '
            'support and foreground matte are separate. RGB errors at unknown pixels are not quantitative acceptance metrics.')
    outputs['source-phase-damage.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(totals=totals, selected=selected)), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
