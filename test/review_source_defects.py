"""Review spatially coherent source mismatches; this judge never changes layers."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, digest, manifest, picture, require, review_outputs, verify
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from result_paths import RESULT_ROOT


def defects(original, color, opacity, threshold=30., minimum=12):
    require(original.shape == color.shape and original.ndim == 3 and original.shape[2] == 3
            and opacity.shape == original.shape[:2], 'matching RGB and opacity shapes required')
    require(all(np.isfinite(array).all() for array in (original, color, opacity))
            and np.all((opacity >= 0) & (opacity <= 1)), 'finite colors and valid opacity required')
    require(np.isfinite(threshold) and threshold > 0 and type(minimum) is int and minimum > 0,
            'positive threshold and minimum required')
    error = np.max(np.abs(original.astype(np.float32) - color.astype(np.float32)), axis=2)
    bad = (error > threshold) & (opacity == 1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
    rows = []
    for label in range(1, count):
        x, y, w, h, pixels = map(int, stats[label])
        if pixels < minimum:
            continue
        mask = labels[y:y+h, x:x+w] == label
        local = error[y:y+h, x:x+w]
        values = local[mask]
        peak = np.where(mask, local, -1).argmax()
        py, px = np.unravel_index(peak, mask.shape)
        rows.append(dict(bounds=[x, y, x+w, y+h], pixels=pixels,
                         excess=float((values - threshold).sum(dtype=np.float64)),
                         mean_error=float(values.mean()), max_error=float(values.max()),
                         peak=[x+int(px), y+int(py)]))
    return sorted(rows, key=lambda row: (-row['excess'], row['bounds']))


def select_cases(rows, limit=6, frame_gap=8, margin=24):
    """Prevent adjacent frames and overlapping crops from dominating the review."""
    require(type(limit) is int and limit > 0 and type(frame_gap) is int and frame_gap >= 0
            and type(margin) is int and margin >= 0, 'valid review selection parameters required')
    selected = []
    for row in sorted(rows, key=lambda row: (-row['excess'], row['frame'], row['bounds'])):
        x0, y0, x1, y1 = row['bounds']
        duplicate = False
        for other in selected:
            if abs(row['frame'] - other['frame']) > frame_gap:
                continue
            a0, b0, a1, b1 = other['bounds']
            if max(x0-margin, a0) < min(x1+margin, a1) and max(y0-margin, b0) < min(y1+margin, b1):
                duplicate = True
                break
        if not duplicate:
            selected.append(row)
            if len(selected) == limit:
                break
    return selected


def run(shot, source=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics', *, manifest_name='layers.json'):
    shot, source, output = [Path(path).resolve() for path in (shot, source, output)]
    require(output.is_dir(), 'reuse an existing diagnostics directory')
    scene, plate_path, _, placements, bindings = manifest(source, manifest_name)
    count = scene['frames']
    sources = [shot/f'f{frame:05d}.png' for frame in range(count)]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == sources,
            'matching shot and complete original roster required')
    bindings.update({str(path): digest(path) for path in sources})
    for name in ('review_source_defects.py', 'test_review_source_defects.py', 'compare_layers.py',
                 'plate_alpha.py', 'support_diagnostic.py', 'layer_files.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    products = review_outputs(output, ['source-defects.json', 'source-defects.png'], bindings)
    verify(bindings)
    products['source-defects.json'].unlink(missing_ok=True)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    cache = lru_cache(maxsize=8)(lambda path: picture(path, 4))
    plate, alpha = read_plate(plate_path)
    height, width = scene['size'][1], scene['size'][0]

    def render(frame):
        original = picture(sources[frame], 3).astype(np.float32)/257
        require(original.shape == (height, width, 3), 'source frame shape differs')
        color, opacity = sample_plate(plate, alpha, *scene['plate']['at'][frame], height, width)
        for path, x, y in placements.get(frame, []):
            over_state(color, opacity, cache(path), x, y)
        return original, color, opacity

    try:
        rows, frame_rows = [], []
        for frame in range(count):
            original, color, opacity = render(frame)
            found = defects(original, color, opacity)
            rows.extend(dict(frame=frame, **row) for row in found)
            frame_rows.append(dict(frame=frame, components=len(found),
                                   pixels=sum(row['pixels'] for row in found),
                                   unknown_pixels=int((opacity < 1).sum())))
        selected = select_cases(rows)
        panels = []
        for row in selected:
            original, color, opacity = render(row['frame'])
            px, py = row['peak']
            x, y = max(0, min(width-240, px-120)), max(0, min(height-180, py-90))
            w, h = min(width, 240), min(height, 180)
            here = np.s_[y:y+h, x:x+w]
            row['review_crop'] = [x, y, x+w, y+h]
            row['component_clipped_in_review'] = not (row['bounds'][0] >= x and row['bounds'][1] >= y
                and row['bounds'][2] <= x+w and row['bounds'][3] <= y+h)
            error = np.abs(original[here]-color[here]).max(axis=2)
            shown = np.clip(error/60*255, 0, 255).astype(np.uint8)
            shown = cv2.applyColorMap(shown, cv2.COLORMAP_INFERNO)
            shown[opacity[here] < 1] = 100
            panels.append(comparison_frame([original[here], checkerboard(color[here], opacity[here]), shown],
                w, exact_height=h, labels=(f'ORIGINAL F{row["frame"]}', 'CURRENT LAYERS', 'ERROR; GRAY UNKNOWN')))
        if not panels:
            panels = [np.zeros((64, 720, 3), np.uint8)]
        require(cv2.imwrite(str(products['source-defects.png']), np.concatenate(panels, axis=0)),
                'could not write native defect review')
        verify(bindings)
        report = dict(status='complete_source_defect_census', shot=shot.name, frames=count,
            components=len(rows), selected=selected, frame_rows=frame_rows, input_bindings=bindings,
            output_bindings={str(products['source-defects.png']): digest(products['source-defects.png'])},
            threshold_codes=30, minimum_component_pixels=12,
            scope=dict(inference=False, layer_changes=False, known_pixels_only=True,
                       source_rgb_preserved=True, ownership_truth=False,
                       limitation='Ranks reconstruction mismatch, not layer ownership; subthreshold edges and correlated grain remain unjudged.'))
        products['source-defects.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        return report
    finally:
        cache.cache_clear()
        cv2.setNumThreads(old_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--source', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    parser.add_argument('--manifest', default='layers.json')
    args = parser.parse_args()
    result = run(args.shot, args.source, args.out, manifest_name=args.manifest)
    print(json.dumps(dict(frames=result['frames'], components=result['components'], selected=result['selected'])))
