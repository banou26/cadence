"""Diagnose fresh segmentation on real stable-screen thin structures."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.camera import CameraPath
from cadence.segmentation import _cut, _evidence, segment_screen
from eval.real_layered import stable_regions
from tools.layered import load_frames


z = np.load('work/real-layered/street/analysis.npz')
frames, _ = load_frames('work/shots/street-busy', 640)
source = frames[::2]
camera = CameraPath(z['even_camera'])
index = 25
frame = index // 2
masks, diagnostics = segment_screen(source, camera)
out = Path('work/audit_segmentation')
out.mkdir(exist_ok=True)
np.savez_compressed(out / 'street-even-current.npz', masks=masks,
                    diagnostics=np.array(json.dumps(diagnostics)))
score, row, world_error = _evidence(source, camera.matrices, frame, 3)
for other in (frame - 1, frame + 1):
    other_score, _, _ = _evidence(source, camera.matrices, other, 3)
    difference = np.abs(source[frame] - source[other]).max(axis=2)
    compatible = np.exp(-difference / max(3., 2 * row['noise_floor']))
    score += .35 * np.maximum(other_score - .5, 0) * compatible
score -= .01
raw = _cut(source[frame], score, 4.)
ref = z['metric_reference_camera']
regions = stable_regions(frames[index], frames[index - 1], frames[index + 1],
                         ref[index], ref[index - 1], ref[index + 1])
miss = regions['stable_screen_only'] & ~masks[frame]
matrix = camera.at(index / 2) @ np.linalg.inv(camera.matrices[frame])
camera_only = cv2.warpAffine(source[frame], matrix[:2], (640, 360), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT_101)
miss &= np.abs(camera_only - frames[index]).mean(axis=2) > 10
n, labels, areas, _ = cv2.connectedComponentsWithStats(miss.astype(np.uint8), 8)
for label in sorted(range(1, n), key=lambda j: -areas[j, 4])[:12]:
    region = labels == label
    moved_region = cv2.warpAffine(region.astype(np.uint8), np.linalg.inv(matrix)[:2],
                                  (640, 360), flags=cv2.INTER_NEAREST).astype(bool)
    print(json.dumps(dict(box=areas[label].tolist(), score=np.percentile(score[region], [5, 50, 95]).tolist(),
                          raw_cut_fraction=float(raw[region].mean()),
                          contributing_score=np.percentile(score[moved_region], [5, 50, 95]).tolist(),
                          contributing_raw_fraction=float(raw[moved_region].mean()),
                          contributing_mask_fraction=float(masks[frame][moved_region].mean()),
                          world_error=np.percentile(world_error[region], [5, 50, 95]).tolist())), flush=True)
    if areas[label, 4] == areas[1:, 4].max():
        for other in range(frame - 3, frame + 4):
            if other == frame:
                continue
            transform = camera.matrices[frame] @ np.linalg.inv(camera.matrices[other])
            aligned = cv2.warpAffine(source[other], transform[:2], (640, 360), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
            es = cv2.GaussianBlur(np.abs(source[frame] - source[other]).max(axis=2), (0, 0), .7)
            ew = cv2.GaussianBlur(np.abs(source[frame] - aligned).max(axis=2), (0, 0), .7)
            print(json.dumps(dict(neighbor=other, source_screen=np.percentile(es[moved_region], [5, 50, 95]).tolist(),
                                  source_world=np.percentile(ew[moved_region], [5, 50, 95]).tolist())), flush=True)
overlay = source[frame].copy()
overlay[masks[frame]] = .6 * overlay[masks[frame]] + .4 * np.array([30, 200, 255])
heat = cv2.applyColorMap(np.clip(score * 20 + 128, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
cv2.imwrite(str(out / 'street-even-thin-current.jpg'), np.hstack((source[frame], overlay, heat)).astype(np.uint8))
print(json.dumps(dict(diagnostics=diagnostics[frame], stable_screen_pixels=int(regions['stable_screen_only'].sum()),
                      missed=int(miss.sum()))), flush=True)
