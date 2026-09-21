"""Inspect source-to-source motion after saved camera registration; never synthesize a plate."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruct import sample_map, take


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def motion_evidence(first, second, valid, exterior):
    """Motion is diagnostic evidence, not a background verdict or a drawing warp."""
    def gray(frame):
        codes = np.clip(np.rint(frame / 257), 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(cv2.cvtColor(codes, cv2.COLOR_BGR2GRAY), (0, 0), .8)
    a, b = gray(first), gray(second)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = engine.calc(a, b, None)
    backward = engine.calc(b, a, None)
    yy, xx = np.indices(valid.shape, dtype=np.float32)
    mx, my = xx + forward[..., 0], yy + forward[..., 1]
    returned = cv2.remap(backward, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    donor = cv2.remap(second, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    covered = cv2.remap(valid.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT) > .999
    cycle = np.linalg.norm(forward + returned, axis=2)
    mismatch = cv2.boxFilter(np.abs(first - donor).max(axis=2) / 257, -1, (7, 7))
    edge = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    texture = cv2.boxFilter(edge, -1, (15, 15))
    consistent = valid & covered & (cycle < 1.) & (mismatch < 8.)
    anchors = consistent & exterior & (texture > 10.)
    if np.count_nonzero(anchors) < 300:
        raise ValueError('insufficient reliable exterior motion anchors')
    camera_residual = np.median(forward[anchors], axis=0)
    displacement = np.linalg.norm(forward - camera_residual, axis=2)
    return dict(flow=forward, camera_residual=camera_residual, cycle=cycle,
                mismatch=mismatch, texture=texture, consistent=consistent,
                stationary=consistent & (displacement < 1.5),
                moving=consistent & (displacement > 3.), displacement=displacement)


def run(shot, layers, output, target, donor):
    cv2.setNumThreads(1)
    if output.exists():
        raise ValueError('fresh diagnostic output required')
    files = [shot/f'f{i:05d}.png' for i in (target, donor)]
    evidence_path = layers/'plate-evidence.npz'
    producers = [Path(__file__).resolve(), Path(__file__).with_name('reconstruct.py')]
    bindings = {str(p): digest(p) for p in [*files, evidence_path, *producers]}
    with np.load(evidence_path, allow_pickle=False) as archive:
        spots, contested, old_clear = archive['spots'], archive['contested'], archive['clear_seen']
    originals = [cv2.imread(str(path), -1) for path in files]
    if any(frame is None or frame.dtype != np.uint16 or frame.ndim != 3 or frame.shape[2] != 3
           for frame in originals) or originals[0].shape != originals[1].shape:
        raise ValueError('matching 16-bit RGB source frames required')
    h, w = originals[0].shape[:2]
    at = spots[[target, donor]]
    x0, y0 = np.ceil(at.max(axis=0)).astype(int)
    x1, y1 = np.floor(at.min(axis=0) + [w - 1, h - 1]).astype(int)
    if min(x1-x0, y1-y0) < 100:
        raise ValueError('insufficient common view')
    samples = [take(frame, *sample_map(spot, x0, x1, y0, y1))
               for frame, spot in zip(originals, at, strict=True)]
    valid = samples[0][1] & samples[1][1]
    here = contested[y0:y1, x0:x1]
    result = motion_evidence(samples[0][0], samples[1][0], valid, ~here)
    output.mkdir(parents=True)
    np.savez_compressed(output/'motion.npz', **result, bounds_xyxy=[x0, y0, x1, y1], valid=valid)
    panels = []
    first = np.clip(np.rint(samples[0][0]/257), 0, 255).astype(np.uint8)
    overlay = first.copy()
    for mask, color in ((result['stationary'], (40, 210, 40)), (result['moving'], (30, 30, 240))):
        overlay[mask] = np.rint(.55*overlay[mask] + .45*np.array(color)).astype(np.uint8)
    images = [first, np.clip(np.rint(samples[1][0]/257), 0, 255).astype(np.uint8), overlay]
    for image, label in zip(images, (f'TARGET {target}', f'DONOR {donor}', 'GREEN stationary / RED moving')):
        tile = np.full((image.shape[0]+32, image.shape[1], 3), 245, np.uint8)
        tile[32:] = image
        cv2.putText(tile, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(tile)
    cv2.imwrite(str(output/'motion.png'), np.hstack(panels))
    zero = here & (old_clear[y0:y1, x0:x1] == 0)
    report = dict(scope='diagnostic only; stationary does not prove background', target=target, donor=donor,
                  bounds_xyxy=[int(v) for v in (x0, y0, x1, y1)],
                  camera_residual=result['camera_residual'].tolist(),
                  contested_pixels=int(here.sum()), zero_clear_pixels=int(zero.sum()),
                  stationary_zero_clear=int((zero & result['stationary']).sum()),
                  moving_zero_clear=int((zero & result['moving']).sum()), input_bindings=bindings)
    if any(digest(path) != sha for path, sha in bindings.items()):
        raise ValueError('diagnostic input changed')
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'input_bindings'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--target', required=True, type=int)
    parser.add_argument('--donor', required=True, type=int)
    args = parser.parse_args()
    run(args.shot, args.layers, args.out, args.target, args.donor)
