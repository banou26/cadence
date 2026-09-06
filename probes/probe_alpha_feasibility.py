#!/usr/bin/env python3
"""Compare physically feasible alpha and a local color prior on frozen inputs.

    ./py probes/probe_alpha_feasibility.py --out work/alpha-feasibility

This is a diagnostic, not a segmentation or rendering change. Real evaluation
uses the saved street-busy source93 blob; synthetic evaluation uses explicit
known camera/masks. Raw temporal alpha is obtained before any prepare-level
feasibility projection. A physical color bound does not establish correct
background content, foreground identity, or geometry.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs
from tools.layered import load_frames


def minimum_alpha(image, background):
    """Return the least alpha permitting I=(1-alpha)B+alphaF with 0<=F<=255.

    For every channel, P=I-(1-alpha)B must satisfy 0<=P<=255alpha.
    The channel constraints give a lower bound, and alpha=1 always remains
    feasible when the input is in range. This independent implementation also
    handles cubic background overshoots; it never clips the observed image.
    """
    positive = np.maximum(image - background, 0) / np.maximum(255 - background, 1e-8)
    negative = np.maximum(background - image, 0) / np.maximum(background, 1e-8)
    return np.clip(np.maximum(positive, negative).max(axis=2), 0, 1)


def variants(image, background, alpha, mask):
    """Construct baseline, feasibility, and optional nearest-opaque-color arms.

    The color prior is deliberately narrow: a nearby opaque source pixel supplies
    F, and alpha minimizes color-line error against B. Only fits within three
    intensity levels per channel and twelve pixels from a seed are used.
    """
    floor = minimum_alpha(image, background)
    physical = np.maximum(alpha, floor)
    prior = physical.copy()
    seeds = (alpha > .995) & binary_erosion(mask)
    used = np.zeros(mask.shape, bool)
    if seeds.any():
        distance, indices = distance_transform_edt(~seeds, return_indices=True)
        foreground = image[indices[0], indices[1]]
        difference = foreground - background
        denominator = np.sum(difference * difference, axis=2)
        fitted = np.clip(np.sum((image - background) * difference, axis=2)
                         / np.maximum(denominator, 1e-6), 0, 1)
        fitted = np.maximum(fitted, floor)
        reconstructed = background + fitted[:, :, None] * difference
        residual = np.abs(image - reconstructed).max(axis=2)
        used = ((alpha > .005) & (alpha < .995) & (distance <= 12)
                & (residual <= 3) & (denominator >= 25))
        prior[used] = fitted[used]
    return dict(original=alpha, feasible=physical, local_color=prior), used


def foreground_violation(image, background, alpha):
    """Measure violation of bounded premultiplied foreground color, before clipping."""
    premultiplied = image - (1 - alpha[:, :, None]) * background
    violation = np.maximum(-premultiplied, premultiplied - 255 * alpha[:, :, None])
    violation = np.maximum(violation, 0)
    return dict(pixels=int((violation.max(axis=2) > .001).sum()), maximum=float(violation.max()))


def real_case(out):
    """Compare fixed renderer inputs on the independently diagnosed source93 blob."""
    saved = ROOT / 'work/real-layered/street-strict'
    diagnosed = ROOT / 'work/confirmed-diagnosis/street-busy-f00093'
    data = np.load(saved / 'analysis.npz')
    report = json.loads((saved / 'report.json').read_text())
    diagnosis = json.loads((diagnosed / 'diagnosis.json').read_text())
    frames, _ = load_frames('work/shots/street-busy', report['size'][0], report['input_frames'])
    masks = np.unpackbits(data['screen_masks'], axis=-1)[..., :frames.shape[2]].astype(bool)
    renderer = LayeredRenderer(frames[::2], CameraPath(data['even_camera']), masks)
    index, time = 46, 46.5
    layer = renderer.prepare(index)
    image, truth = frames[92], frames[93]
    alpha = renderer._temporal_alpha(index, renderer.matte(index), layer.background, layer.inferred)
    arms, used = variants(image, layer.background, alpha, masks[index])
    x, y, width, height = diagnosis['blob_bounds']
    x0, y0 = max(0, x - 24), max(0, y - 16)
    x1, y1 = min(truth.shape[1], x + width + 24), min(truth.shape[0], y + height + 16)
    blob = np.zeros(truth.shape[:2], bool)
    blob[y0:y1, x0:x1] = cv2.imread(str(diagnosed / 'component.png'), cv2.IMREAD_GRAYSCALE) > 0
    results, outputs = {}, {}
    for name, value in arms.items():
        layer.alpha = value
        rendered = renderer.render(time)
        error = np.abs(rendered - truth).mean(axis=2)
        results[name] = dict(blob_mae=float(error[blob].mean()), blob_max=float(error[blob].max()),
                             over_10_pixels=int((error[blob] > 10).sum()),
                             full_frame_mae=float(error.mean()), alpha_mean=float(value[blob].mean()),
                             foreground=foreground_violation(image, layer.background, value))
        outputs[name] = rendered
    results['blob_pixels'] = int(blob.sum())
    results['local_color_prior_pixels'] = int((used & blob).sum())
    np.savez_compressed(out / 'street93-inputs.npz', image=image, truth=truth,
                        background=layer.background, alpha=alpha, mask=masks[index], blob=blob)
    for name, rendered in dict(truth=truth, source=image, **outputs).items():
        crop = np.clip(np.rint(rendered[y0:y1, x0:x1] * 257), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(out / ('street93-' + name + '.png')), crop)
    return results


def synthetic_case():
    """Compare all arms against independent fractional-time, noise-free truth."""
    fixture = LayeredFixture(FixtureConfig(nframes=12))
    source = fixture.source_frames.astype(np.float32) / 257
    matrices = np.repeat(np.eye(3)[None], len(source), axis=0)
    matrices[:, :2] = np.stack([fixture.camera_matrix(t) for t in fixture.source_times])
    masks = np.stack([fixture.render(t).screen_alpha > .5 for t in fixture.source_times])
    renderer = LayeredRenderer(source, CameraPath(matrices), masks)
    outputs = {name: [] for name in ('original', 'feasible', 'local_color')}
    cached, violations = {}, {name: 0 for name in outputs}
    for time in fixture.output_times:
        index = int(np.floor(time))
        if abs(time - round(time)) < 1e-8:
            for name in outputs:
                outputs[name].append(renderer.render(time))
            continue
        layer = renderer.prepare(index)
        if index not in cached:
            raw = renderer._temporal_alpha(index, renderer.matte(index), layer.background, layer.inferred)
            cached[index], _ = variants(source[index], layer.background, raw, masks[index])
            for name, alpha in cached[index].items():
                violations[name] += foreground_violation(source[index], layer.background, alpha)['pixels']
        for name, alpha in cached[index].items():
            layer.alpha = alpha
            outputs[name].append(renderer.render(time))
    result = {}
    for name, output in outputs.items():
        score = evaluate_outputs(fixture, np.stack(output), source_outputs=source)
        result[name] = {key: score[key] for key in ('all_mae', 'background_mae', 'boundary_mae',
                                                  'screen_foreground_mae', 'pose_change_mae')}
        result[name]['invalid_foreground_pixels'] = violations[name]
    return result


def main():
    """Persist real and synthetic diagnostic comparisons, without pipeline edits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('work/alpha-feasibility'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    real = real_case(args.out)
    print('real', json.dumps(real), flush=True)
    synthetic = synthetic_case()
    result = dict(real=real, synthetic_oracle=synthetic,
                  scope='fixed input/background/masks; physical feasibility is not ground truth')
    (args.out / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print('synthetic', json.dumps(synthetic), flush=True)


if __name__ == '__main__':
    main()
