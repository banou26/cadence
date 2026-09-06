"""Test conservative completion against camera observations at fixed masks."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
from cadence.segmentation import _complete_support
from eval.bench_layered import mask_scores
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs
from eval.real_layered import stable_regions
from tools.layered import load_frames


def observation_error(source, camera, supports, radius, sigma):
    count, height, width = source.shape[:3]
    result = np.full((count, height, width), np.inf, np.float32)
    current = [cv2.GaussianBlur(f, (0, 0), sigma) for f in source]
    for frame in range(count):
        for other in range(max(0, frame - radius), min(count, frame + radius + 1)):
            if other == frame:
                continue
            matrix = camera.matrices[frame] @ np.linalg.inv(camera.matrices[other])
            aligned = cv2.warpAffine(source[other], matrix[:2], (width, height),
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            outside_screen = cv2.warpAffine((~supports[other]).astype(np.uint8), matrix[:2],
                                            (width, height), flags=cv2.INTER_NEAREST)
            valid = cv2.erode(outside_screen, np.ones((5, 5), np.uint8)).astype(bool)
            residual = np.abs(current[frame] - cv2.GaussianBlur(aligned, (0, 0), sigma)).max(axis=2)
            result[frame] = np.minimum(result[frame], np.where(valid, residual, np.inf))
    return result


def run(real):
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
    arguments = np.load(out / 'completion-arguments.npz')
    supports, scores = arguments['supports'], arguments['scores']
    world, floors = arguments['world'], arguments['floors']
    results = {}
    for radius, sigma in ((3, .7), (len(source), .7), (len(source), 1.2)):
        key = 'radius%d-sigma%.1f' % (radius, sigma)
        residual = observation_error(source, camera, supports, radius, sigma)
        masks = []
        for support, score, error, robust, floor in zip(supports, scores, world, residual, floors):
            combined = np.where(score < -.25, 0, np.minimum(error, robust))
            mask, _, _ = _complete_support(support, score, combined, floor)
            masks.append(mask)
        masks = np.stack(masks)
        renderer = LayeredRenderer(source, camera, masks)
        outputs = np.stack([renderer.render(float(t)) for t in times])
        if fixture:
            result = evaluate_outputs(fixture, outputs)
            result['mask'] = mask_scores(masks, truth_mask)
        else:
            error = np.abs(outputs[0] - target).mean(axis=2)
            result = dict(stable_screen_mae=float(error[truth_mask].mean()),
                          stable_screen_bad=int((error[truth_mask] > 10).sum()),
                          source24_mask_pixels=int(masks[12].sum()))
            cv2.imwrite(str(out / (key + '.png')), outputs[0].astype(np.uint8))
        results[key] = result
        np.savez_compressed(out / (key + '.npz'), masks=masks, output=outputs, robust_world=residual)
        print(('real' if real else 'fixture'), key, json.dumps({k: v for k, v in result.items() if k != 'mask'}), flush=True)
    (out / 'observations-scores.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    run('--real' in sys.argv)
