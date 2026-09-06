"""Check only enclosed neutral-hole filling against no support completion."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
import cadence.segmentation as segmentation
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs


def run(folder):
    folder = Path(folder)
    saved = json.loads((folder / 'scores.json').read_text())
    fixture = LayeredFixture(FixtureConfig(**saved['config']))
    source = fixture.source_frames.astype(np.float32) / 257
    cached = np.load(folder / 'automatic.npz')
    camera = CameraPath.from_matrices(cached['camera_matrices'])
    original = segmentation._complete_support
    try:
        segmentation._complete_support = lambda support, score, world, floor: original(
            support, score, np.zeros_like(world), floor)
        masks, _ = segmentation.segment_screen(source, camera, complete_redraw_support=True)
    finally:
        segmentation._complete_support = original
    renderer = LayeredRenderer(source, camera, masks)
    output = np.stack([renderer.render(float(t)) for t in fixture.output_times])
    baseline = np.load(folder / 'completion-ab.npz')
    no_completion = baseline['without']
    result = evaluate_outputs(fixture, output)
    result['added_mask_pixels'] = int((masks & ~baseline['screen_masks_without']).sum())
    result['maximum_output_change'] = float(np.abs(output - no_completion).max())
    result['pixels_changed_over10'] = int((np.abs(output - no_completion).mean(axis=3) > 10).sum())
    (folder / 'neutral-holes-scores.json').write_text(json.dumps(result, indent=2) + '\n')
    print(folder.name, json.dumps(result), flush=True)


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        run(folder)
