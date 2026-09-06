"""Fixed-camera support-completion ablations without modifying production code."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
import cadence.segmentation as segmentation
from eval.bench_layered import mask_scores
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs
from eval.real_layered import stable_regions
from tools.layered import load_frames


def run(real=False):
    if real:
        loaded = np.load('work/real-layered/street/analysis.npz')
        frames, _ = load_frames('work/shots/street-busy', 640)
        source = frames[::2]
        camera = CameraPath(loaded['even_camera'])
        fixture = None
        target = frames[25]
        reference = loaded['metric_reference_camera']
        regions = stable_regions(target, frames[24], frames[26], reference[25], reference[24], reference[26])
        truth_mask = regions['stable_screen_only']
        times = [12.5]
        out = ROOT / 'work/audit_segmentation/completion-veto-real'
    else:
        folder = ROOT / 'work/bench/final-seed17-clean'
        report = json.loads((folder / 'scores.json').read_text())
        fixture = LayeredFixture(FixtureConfig(**report['config']))
        source = fixture.source_frames.astype(np.float32) / 257
        loaded = np.load(folder / 'automatic.npz')
        camera = CameraPath.from_matrices(loaded['camera_matrices'])
        truth_mask = np.stack([fixture.render(t).screen_alpha > .5 for t in fixture.source_times])
        times = fixture.output_times
        out = folder / 'completion-veto'
    out.mkdir(parents=True, exist_ok=True)
    arguments = []
    original = segmentation._complete_support

    def capture(*args):
        arguments.append(args)
        return args[0], 0, 0

    try:
        segmentation._complete_support = capture
        base_masks, _ = segmentation.segment_screen(source, camera, complete_redraw_support=True)
    finally:
        segmentation._complete_support = original
    results = {}
    for threshold in (None, -0.5, -0.25, -0.05, 0.0):
        masks = []
        for support, score, world, floor in arguments:
            if threshold is not None:
                world = np.where(score < threshold, 0, world)
            mask, _, _ = original(support, score, world, floor)
            masks.append(mask)
        masks = np.stack(masks)
        renderer = LayeredRenderer(source, camera, masks)
        outputs = np.stack([renderer.render(float(t)) for t in times])
        key = str(threshold)
        if fixture:
            scores = evaluate_outputs(fixture, outputs)
            scores['mask'] = mask_scores(masks, truth_mask)
        else:
            error = np.abs(outputs[0] - target).mean(axis=2)
            scores = dict(stable_screen_mae=float(error[truth_mask].mean()),
                          stable_screen_bad=int((error[truth_mask] > 10).sum()),
                          source24_mask_pixels=int(masks[12].sum()))
            cv2.imwrite(str(out / ('veto-' + key + '.png')), outputs[0].astype(np.uint8))
        results[key] = scores
        np.savez_compressed(out / ('veto-' + key + '.npz'), masks=masks, output=outputs)
        print(('real' if real else 'fixture'), key, json.dumps({k: v for k, v in scores.items() if k != 'mask'}), flush=True)
    np.savez_compressed(out / 'completion-arguments.npz',
                        supports=np.stack([v[0] for v in arguments]),
                        scores=np.stack([v[1] for v in arguments]),
                        world=np.stack([v[2] for v in arguments]),
                        floors=np.array([v[3] for v in arguments]))
    (out / 'scores.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    run('--real' in sys.argv)
