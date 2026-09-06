"""Compare graph solver energies and timings on fixture and real source evidence."""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.camera import CameraPath
from cadence.segmentation import _cut, _evidence
from cadence.shot import Shot
from eval.layered_fixture import FixtureConfig, LayeredFixture
from eval.test_segmentation import cut_energy


def compare(tag, frames, camera, frame):
    score, _, _ = _evidence(frames, camera.matrices, frame, 3)
    score -= .01
    masks, elapsed = {}, {}
    for backend in ('scipy', 'pymaxflow'):
        start = time.monotonic()
        masks[backend] = _cut(frames[frame], score, 4., backend)
        elapsed[backend] = time.monotonic() - start
    energy = {backend: cut_energy(frames[frame], score, mask, 4.) for backend, mask in masks.items()}
    print(json.dumps(dict(tag=tag, frame=frame, seconds=elapsed, energy=energy,
                         different_pixels=int((masks['scipy'] ^ masks['pymaxflow']).sum()),
                         screen_pixels={backend: int(mask.sum()) for backend, mask in masks.items()})), flush=True)
    assert energy['scipy'] == energy['pymaxflow']


fixture = LayeredFixture(FixtureConfig(nframes=6))
frames = fixture.source_frames.astype(np.float32) / 257
camera = CameraPath(np.stack([np.vstack((fixture.camera_matrix(i), [0, 0, 1])) for i in range(len(frames))]))
compare('fixture', frames, camera, 0)
shot = Shot('work/shots/street-busy')
frames = np.stack([cv2.resize(shot.bgr(i).astype(np.float32) / 257, (480, 270), interpolation=cv2.INTER_AREA)
                   for i in range(4)])
positions = np.asarray(json.loads(Path('work/motion/street-busy/motion.json').read_text())['positions'][0])[:4] / 4
for frame in (0, 1):
    compare('street-busy', frames, CameraPath.from_positions(positions), frame)
