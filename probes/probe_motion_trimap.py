#!/usr/bin/env python3
"""Diagnostic native motion-guided trimap around frozen accepted SAM masks.

The source-only motion score controls a bounded graph-cut uncertainty band.
Accepted eroded interior remains foreground; strong world evidence outside that
interior and all pixels outside the band remain background. Outputs are probes,
never replacements for the frozen production segmentation.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.io import frame_names, load16
from cadence.layers import refine_alpha
from cadence.segmentation import _cut, _evidence


def refine_mask(image, mask, score, band=24, inner=3, smoothness=4, prior=.05):
    """Return a bounded native graph cut and diagnostics, without changing inputs.

    Hard terminals exceed the cost of all four adjacent edges. A postcondition
    checks actual labels, including world constraints, rather than trusting the
    chosen penalty. Image cropping only omits pixels fixed outside the band.
    """
    core = binary_erosion(mask, iterations=inner, border_value=1)
    outer = binary_dilation(mask, iterations=band)
    world = ~outer | ((score <= -1) & ~core)
    yy, xx = np.where(outer)
    if not len(xx):
        return mask.copy(), dict(unknown_pixels=0, core_world_conflicts=0)
    x0, x1 = max(0, xx.min() - 2), min(mask.shape[1], xx.max() + 3)
    y0, y1 = max(0, yy.min() - 2), min(mask.shape[0], yy.max() + 3)
    bounds = (slice(y0, y1), slice(x0, x1))
    data = score.copy() + np.where(mask, prior, -prior)
    hard = 4 * (smoothness + .02) + 1
    data[core], data[world] = hard, -hard
    refined = mask.copy()
    refined[bounds] = _cut(image[bounds], data[bounds], smoothness)
    if not refined[core].all() or refined[world].any():
        raise AssertionError('graph cut violated explicit trimap constraints')
    return refined, dict(unknown_pixels=int((outer & ~core & ~world).sum()),
                         core_world_conflicts=int((core & (score <= -1)).sum()),
                         graph_bounds=[int(x0), int(y0), int(x1), int(y1)],
                         added_pixels=int((refined & ~mask).sum()),
                         removed_pixels=int((mask & ~refined).sum()))


def _panel(image, title):
    result = np.zeros((image.shape[0] + 25, image.shape[1], 3), np.uint8)
    result[25:] = image
    cv2.putText(result, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1)
    return result


def main():
    """Save motion-guided support, alpha, source crops, and evidence changes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('--saved', type=Path, required=True)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--detail', type=Path, required=True)
    parser.add_argument('--band', type=int, default=24)
    parser.add_argument('--inner', type=int, default=3)
    parser.add_argument('--smoothness', type=float, default=4)
    parser.add_argument('--prior', type=float, default=.05)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    saved = json.loads((args.saved / 'report.json').read_text())
    detail = json.loads((args.detail / 'report.json').read_text())
    names = frame_names(args.shot)
    indices = saved['source_window']
    frame = indices.index(saved['source_index'])
    frames = np.stack([load16(str(args.shot / names[i])).astype(np.float32) / 257 for i in indices])
    positions = np.asarray(json.loads(args.motion.read_text())['positions'])
    if positions.ndim == 3:
        positions = positions[0]
    matrices = np.repeat(np.eye(3)[None], len(indices), axis=0)
    matrices[:, :2, 2] = positions[indices]
    score, evidence, _ = _evidence(frames, matrices, frame, 3)
    image = frames[frame]
    mask = np.load(args.saved / 'masks.npz')['masks'][0]
    refined, constraints = refine_mask(image, mask, score, args.band, args.inner, args.smoothness, args.prior)
    baseline_alpha = refine_alpha(image, mask, 3)
    refined_alpha = refine_alpha(image, refined, 3)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / 'refinement.npz', raw_mask=mask, refined_mask=refined,
                        baseline_alpha=baseline_alpha, refined_alpha=refined_alpha, native_score=score)
    report = dict(source_index=saved['source_index'], source_window=indices, evidence=evidence,
                  graph=constraints, band=args.band, inner=args.inner, smoothness=args.smoothness,
                  sam_prior=args.prior, scope='source-evidence diagnostic, not ground-truth accuracy', rois={})
    for name, roi in detail['rois'].items():
        x0, y0, x1, y1 = roi['bounds']
        region = (slice(y0, y1), slice(x0, x1))
        original, motion = mask[region], score[region]
        source = np.rint(image[region]).astype(np.uint8)
        target = args.out / name
        target.mkdir(exist_ok=True)
        overlay_panels, alpha_panels = [_panel(source, 'Source')], [_panel(source, 'Source')]
        rows = {}
        arms = [('Raw large', original.astype(np.float32)), ('Raw + alpha3', baseline_alpha[region]),
                ('Motion trimap', refined[region].astype(np.float32)), ('Trimap + alpha3', refined_alpha[region])]
        for title, value in arms:
            addition = (value > .5) & ~original
            removal = (value <= .5) & original
            rows[title] = dict(added_screen=int((addition & (motion >= 1)).sum()),
                               added_world=int((addition & (motion <= -1)).sum()),
                               added_neutral=int((addition & (abs(motion) < 1)).sum()),
                               added_opaque_screen=int(((value > .95) & ~original & (motion >= 1)).sum()),
                               added_opaque_world=int(((value > .95) & ~original & (motion <= -1)).sum()),
                               removed_screen=int((removal & (motion >= 1)).sum()),
                               removed_world=int((removal & (motion <= -1)).sum()))
            marked = source.copy()
            contours, _ = cv2.findContours((value > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(marked, contours, -1, (0, 230, 255), 1)
            overlay_panels.append(_panel(marked, title))
            alpha_panels.append(_panel(cv2.cvtColor(np.rint(value * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), title))
        report['rois'][name] = rows
        comparison = np.vstack((np.hstack(overlay_panels), np.hstack(alpha_panels)))
        cv2.imwrite(str(target / 'comparison.png'), comparison)
        if source.shape[1] <= 220:
            cv2.imwrite(str(target / 'comparison-2x.png'), cv2.resize(comparison, None, fx=2, fy=2,
                                                                     interpolation=cv2.INTER_NEAREST))
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
