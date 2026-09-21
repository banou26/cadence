"""Independent evaluation-only audit of source-phase fitting support.

The reviewed background boxes are sparse visual witnesses, not inference masks.
Never import this module into a motion or ownership producer.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from support_diagnostic import digest, picture, verify


# Source-local, half-open boxes reviewed on original home86, not candidate error.
REVIEWED_BACKGROUND_BOXES = {
    (1, 39): (
        ('wagon-wheel-and-wood', (365, 200, 491, 297)),
        ('architecture-behind-heads', (172, 52, 236, 76)),
        ('wagon-canvas-right-of-shoulder', (356, 65, 387, 185)),
    ),
}


def phase_core_samples(rgb, alpha):
    require(rgb.dtype == np.uint16 and rgb.shape == (*alpha.shape, 3)
            and alpha.dtype == bool, 'uint16 BGR and boolean alpha required')
    core = cv2.erode(alpha.astype(np.uint8), np.ones((7, 7), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    analysis = cv2.GaussianBlur(rgb.astype(np.float32) / 257., (5, 5), .8)
    gray = cv2.cvtColor(analysis, cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.
    energy = dx * dx + dy * dy
    texture = core & (np.hypot(dx, dy) >= 2.)
    yy, xx = np.indices(alpha.shape)
    interior = (xx % 16 >= 3) & (xx % 16 <= 12) & (yy % 16 >= 3) & (yy % 16 <= 12)
    parity = (xx // 16 + yy // 16) % 2
    selections = {}
    for name, value in (('train', 0), ('holdout', 1)):
        available = texture & interior & (parity == value)
        flat = np.flatnonzero(available)
        indices = np.linspace(0, len(flat) - 1, min(4096, len(flat)), dtype=int) if len(flat) else np.array([], int)
        selected = np.zeros(alpha.shape, bool)
        selected.flat[flat[indices]] = True
        selections[name] = selected
        selections[name + '_available'] = available
    return dict(core=core, texture=texture, dx=dx, dy=dy, energy=energy, **selections)


def texture_summary(samples, selected):
    count = int(selected.sum())
    gx, gy = samples['dx'][selected].astype(np.float64), samples['dy'][selected].astype(np.float64)
    tensor = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])
    eigenvalues = np.linalg.eigvalsh(tensor / max(1, count))
    return dict(pixels=count, gradient_energy=float(np.trace(tensor)),
                mean_gradient_energy=float(np.trace(tensor) / count) if count else None,
                tensor_eigenvalues=eigenvalues.tolist(),
                eigenvalue_ratio=float(eigenvalues[0] / eigenvalues[1]) if eigenvalues[1] > 0 else None)


def box_mask(shape, boxes):
    result = np.zeros(shape, bool)
    for _, (left, top, right, bottom) in boxes:
        require(0 <= left < right <= shape[1] and 0 <= top < bottom <= shape[0],
                'reviewed box outside chosen source crop')
        result[top:bottom, left:right] = True
    return result


def run(layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    layers, output = Path(layers).resolve(), validate_result_directory(output)
    scene, _, _, _, bindings = manifest(layers)
    receipt_path = layers / 'source-report.json'
    receipt = json.loads(receipt_path.read_bytes())
    homes = {(r['layer'], r['state']): r for r in receipt['state_rows']}
    bindings[str(receipt_path)] = digest(receipt_path)
    for name in ('source_phase_audit.py', 'test_source_phase_audit.py', 'compare_layers.py',
                 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-phase-core-audit.json', 'source-phase-core-ownership.png'), bindings)
    rows, panels = [], []
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for layer in scene['layers']:
            for index, path in enumerate(state_paths(layers, layer)):
                key = layer['layer'], index
                saved = picture(path, 4)
                alpha = saved[..., 3] > 0
                samples = phase_core_samples(saved[..., :3], alpha)
                if key in ((1, 39), (2, 1), (3, 10), (4, 1)):
                    rgb = saved[..., :3].astype(np.float32) / 257.
                    yy, xx = np.indices(alpha.shape)
                    checker = np.where(((xx // 8 + yy // 8) % 2)[..., None], 140, 200)
                    masked = np.where(alpha[..., None], rgb, checker)
                    overlay = rgb.copy()
                    overlay[~alpha] *= .3
                    overlay[samples['core']] = .6 * overlay[samples['core']] + .4 * np.array([30, 200, 30])
                    panels.append(comparison_frame([rgb, masked, overlay], alpha.shape[1], exact_height=alpha.shape[0],
                        labels=(f'L{key[0]} S{index} SOURCE RGB', 'CURRENT MASK', 'GREEN 7x7 CORE')))
                row = dict(layer=key[0], state=index, home=homes[key]['home'],
                           crop_origin=homes[key]['crop_origin'], shape=list(alpha.shape),
                           alpha_pixels=int(alpha.sum()),
                           samples={name: texture_summary(samples, samples[name])
                                    for name in ('core', 'texture', 'train_available', 'holdout_available',
                                                 'train', 'holdout')})
                boxes = REVIEWED_BACKGROUND_BOXES.get(key)
                if boxes:
                    require(row['home'] == 86 and row['crop_origin'] == [245, 568]
                            and row['shape'] == [441, 491], 'reviewed source crop changed')
                    source_names = [name for name in receipt['input_bindings']
                                    if name.endswith(f"/f{row['home']:05d}.png")]
                    require(len(source_names) == 1, 'reviewed original binding not unique')
                    source = Path(source_names[0])
                    require(digest(source) == receipt['input_bindings'][str(source)], 'reviewed original changed')
                    bindings[str(source)] = digest(source)
                    original = picture(source, 3)
                    x, y = row['crop_origin']; h, w = row['shape']
                    require(np.array_equal(saved[..., :3], original[y:y+h, x:x+w]),
                            'reviewed RGB differs from native source')
                    witness = box_mask(alpha.shape, boxes)
                    bg = {}
                    for name in ('core', 'texture', 'train', 'holdout'):
                        score = texture_summary(samples, samples[name] & witness)
                        whole = row['samples'][name]
                        score['pixel_fraction_lower_bound'] = score['pixels'] / whole['pixels'] if whole['pixels'] else None
                        score['gradient_energy_fraction_lower_bound'] = (score['gradient_energy'] / whole['gradient_energy']
                                                                        if whole['gradient_energy'] else None)
                        bg[name] = score
                    row['reviewed_background_lower_bound'] = dict(boxes=boxes, samples=bg,
                        note='Sparse, conservative source-reviewed boxes. Everything outside remains ownership-unclassified.')
                rows.append(row)
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    panel_width = max(panel.shape[1] for panel in panels)
    panels = [cv2.copyMakeBorder(panel, 0, 0, 0, panel_width - panel.shape[1],
                               cv2.BORDER_CONSTANT, value=(32, 32, 32)) for panel in panels]
    require(cv2.imwrite(str(files['source-phase-core-ownership.png']), np.concatenate(panels)),
            'could not write native fitting-core review')
    summary = []
    for layer in scene['layers']:
        selected = [row for row in rows if row['layer'] == layer['layer']]
        summary.append(dict(layer=layer['layer'], states=len(selected),
            min_core_pixels=min(r['samples']['core']['pixels'] for r in selected),
            min_train_pixels=min(r['samples']['train']['pixels'] for r in selected),
            min_holdout_pixels=min(r['samples']['holdout']['pixels'] for r in selected),
            below_64_train=[r['state'] for r in selected if r['samples']['train']['pixels'] < 64],
            below_32_holdout=[r['state'] for r in selected if r['samples']['holdout']['pixels'] < 32],
            train_eigenvalue_ratio_min=min((r['samples']['train']['eigenvalue_ratio'] for r in selected
                                           if r['samples']['train']['eigenvalue_ratio'] is not None), default=None)))
    report = dict(status='complete_independent_source_phase_core_audit', states=rows, layers=summary,
        sampling=dict(core_kernel=[7, 7], constant_zero_erosion_border=True, analysis_gaussian_kernel=[5, 5],
                      analysis_sigma=.8, sobel_kernel=3, sobel_divisor=8., minimum_gradient_codes=2.,
                      block_size=16, selected_block_coordinates=[3, 12], parity_split=True,
                      sample_cap_per_partition=4096, sample_cap_selection='row-major linspace integer indices'),
        input_bindings=bindings,
        output_bindings={str(files['source-phase-core-ownership.png']): digest(files['source-phase-core-ownership.png'])},
        scope=dict(evaluation_only=True, source_rgb_modified=False,
            masks_modified=False, poses_modified=False, manual_regions_in_inference=False,
            limitation='Core geometry and texture rank do not prove foreground ownership. '
                       'Sparse background lower bounds are not a dense purity estimate.'))
    files['source-phase-core-audit.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.layers, args.out)
