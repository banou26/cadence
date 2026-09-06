#!/usr/bin/env python3
"""Compare native full-image matting radii using frozen source-only detail evidence.

No masks are grown, changed, or fed back to the renderer. ROI bounds only select
reported crops after each full-image solve, so crop boundaries cannot alter alpha.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.io import load16
from cadence.layers import refine_alpha


def main():
    """Persist per-radius evidence counts and lossless visual comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('--saved', type=Path, required=True)
    parser.add_argument('--detail', type=Path, required=True)
    parser.add_argument('--radii', default='3,12')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    saved = json.loads((args.saved / 'report.json').read_text())
    detail = json.loads((args.detail / 'report.json').read_text())
    image = load16(str(args.shot / saved['source_name'])).astype(np.float32) / 257
    mask = np.load(args.saved / 'masks.npz')['masks'][0]
    radii = [int(value) for value in args.radii.split(',')]
    args.out.mkdir(parents=True, exist_ok=True)
    report, panels = {}, {}
    for radius in radii:
        alpha = refine_alpha(image, mask, radius)
        rows = {}
        for name, roi in detail['rois'].items():
            x0, y0, x1, y1 = roi['bounds']
            evidence = np.load(args.detail / name / 'diagnostic.npz')['native_score']
            crop_alpha, crop_mask = alpha[y0:y1, x0:x1], mask[y0:y1, x0:x1]
            strong_screen, strong_world = evidence >= 1, evidence <= -1
            additions = (crop_alpha > .5) & ~crop_mask
            removals = (crop_alpha <= .5) & crop_mask
            row = dict(addition_pixels=int(additions.sum()),
                       added_screen=int((additions & strong_screen).sum()),
                       added_world=int((additions & strong_world).sum()),
                       added_neutral=int((additions & ~strong_screen & ~strong_world).sum()),
                       added_opaque_screen=int(((crop_alpha > .95) & ~crop_mask & strong_screen).sum()),
                       added_opaque_world=int(((crop_alpha > .95) & ~crop_mask & strong_world).sum()),
                       removed_screen=int((removals & strong_screen).sum()),
                       removed_world=int((removals & strong_world).sum()))
            rows[name] = row
            target = args.out / name
            target.mkdir(exist_ok=True)
            cv2.imwrite(str(target / f'alpha-radius{radius}.png'), np.rint(crop_alpha * 65535).astype(np.uint16))
            source = np.rint(image[y0:y1, x0:x1]).astype(np.uint8)
            overlay = source.copy()
            contours, _ = cv2.findContours((crop_alpha > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (0, 230, 255), 1)
            changes = source.copy()
            changes[additions & strong_screen] = (40, 240, 40)
            changes[additions & strong_world] = (240, 100, 40)
            changes[additions & ~strong_screen & ~strong_world] = (180, 40, 180)
            stack = np.vstack((overlay, cv2.cvtColor(np.rint(crop_alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), changes))
            labeled = np.zeros((stack.shape[0] + 24, stack.shape[1], 3), np.uint8)
            labeled[24:] = stack
            cv2.putText(labeled, f'Radius {radius}', (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
            panels.setdefault(name, []).append(labeled)
            cv2.imwrite(str(target / f'radius{radius}-comparison.png'), labeled)
        report[str(radius)] = rows
        print(json.dumps(dict(radius=radius, rois=rows)), flush=True)
    for name, parts in panels.items():
        comparison = np.hstack(parts)
        cv2.imwrite(str(args.out / name / 'radii-comparison.png'), comparison)
        if parts[0].shape[1] <= 220:
            cv2.imwrite(str(args.out / name / 'radii-comparison-2x.png'),
                        cv2.resize(comparison, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
