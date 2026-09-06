#!/usr/bin/env python3
"""Decode mask-tracking previews and inspect source-only motion disagreements."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.io import frame_names, load16
from cadence.segmentation import _evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--source-index', type=int, default=84)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    data = np.load(args.directory / 'tracking.npz')
    indices = data['source_indices'].tolist()
    slot = indices.index(args.source_index)
    source = Path(report['source'])
    names = frame_names(source)
    analysis = []
    current = None
    for index in indices:
        original = load16(str(source / names[index])).astype(np.float32) / 257
        if index == args.source_index:
            current = np.clip(np.rint(original), 0, 255).astype(np.uint8)
        width = min(640, original.shape[1])
        height = round(original.shape[0] * width / original.shape[1])
        analysis.append(cv2.resize(original, (width, height), interpolation=cv2.INTER_AREA))
    score, diagnostics, _ = _evidence(np.stack(analysis), data['analysis_camera'], slot, 3)
    mask = data['masks'][slot]
    small = cv2.resize(mask.astype(np.float32), score.shape[::-1], interpolation=cv2.INTER_AREA) > .8
    world = small & (score < -1)
    screen = small & (score > 1)
    world_native = cv2.resize(world.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    screen_native = cv2.resize(screen.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    overlay = current.copy()
    overlay[world_native] = np.rint(.4 * current[world_native] + .6 * np.array([30, 30, 255])).astype(np.uint8)
    overlay[screen_native] = np.rint(.4 * current[screen_native] + .6 * np.array([30, 255, 30])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (20, 235, 235), 2)
    yy, xx = np.nonzero(mask)
    x0, x1 = max(0, int(xx.min()) - 24), min(mask.shape[1], int(xx.max()) + 25)
    y0, y1 = max(0, int(yy.min()) - 24), min(mask.shape[0], int(yy.max()) + 25)
    cv2.imwrite(str(args.directory / f'motion-conflict-{args.source_index:05d}.png'),
                np.concatenate([current[y0:y1, x0:x1], overlay[y0:y1, x0:x1]], axis=1))
    capture = cv2.VideoCapture(str(args.directory / 'tracking-comparison.mp4'))
    video = dict(opened=capture.isOpened(), width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                 height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps=capture.get(cv2.CAP_PROP_FPS))
    count, variance, changes, previous = 0, [], [], None
    while True:
        ok, image = capture.read()
        if not ok:
            break
        count += 1
        variance.append(float(image.var()))
        if previous is not None:
            changes.append(float(np.abs(image.astype(np.float32) - previous).mean()))
        previous = image.astype(np.float32)
    capture.release()
    video.update(decoded_frames=count, minimum_variance=min(variance),
                 minimum_adjacent_change=min(changes), maximum_adjacent_change=max(changes))
    if count != len(indices) or min(variance) <= 0 or max(changes) <= 0:
        raise RuntimeError('preview did not fully decode or was blank/static')
    result = dict(video=video, inspected_source_index=args.source_index,
                  analysis_mask_pixels=int(small.sum()), strong_world_pixels=int(world.sum()),
                  strong_screen_pixels=int(screen.sum()), evidence=diagnostics,
                  overlay_key='yellow: object contour; red: strong world; green: strong screen',
                  ground_truth_available=False)
    (args.directory / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
