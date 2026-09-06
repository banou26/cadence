"""Measure automatic screen support against independent fixture layer geometry."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.camera import CameraPath
from cadence.segmentation import segment_screen
from eval.layered_fixture import FixtureConfig, LayeredFixture


for camera_kind, noise, jpeg in [('translation', 1.2, None), ('similarity', 1.2, None), ('translation', 6., 65)]:
    fixture = LayeredFixture(FixtureConfig(camera=camera_kind, noise_sigma=noise, jpeg_quality=jpeg))
    frames = fixture.source_frames.astype(np.float32) / 257
    matrices = np.stack([np.vstack((fixture.camera_matrix(i), [0, 0, 1])) for i in range(len(frames))])
    masks, diagnostics = segment_screen(frames, CameraPath(matrices))
    truth = np.stack([fixture.render(i).screen_alpha > .5 for i in range(len(frames))])
    intersection = (masks & truth).sum(axis=(1, 2))
    union = (masks | truth).sum(axis=(1, 2))
    precision = intersection / np.maximum(masks.sum(axis=(1, 2)), 1)
    recall = intersection / np.maximum(truth.sum(axis=(1, 2)), 1)
    print(json.dumps(dict(camera=camera_kind, noise=noise, jpeg=jpeg, iou=(intersection / union).tolist(),
                         precision=float(precision.mean()), recall=float(recall.mean()),
                         fraction=float(masks.mean()))), flush=True)
    out = Path('work/audit_segmentation/fixture')
    out.mkdir(parents=True, exist_ok=True)
    for index in (0, 8):
        overlay = frames[index].copy()
        overlay[masks[index]] = .6 * overlay[masks[index]] + .4 * np.array([30, 200, 255])
        wrong = masks[index] ^ truth[index]
        diff = frames[index].copy()
        diff[wrong] = [0, 0, 255]
        cv2.imwrite(str(out / f'{camera_kind}-noise{noise}-f{index}.png'), np.concatenate((frames[index], overlay, diff), axis=1).astype(np.uint8))
