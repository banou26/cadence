#!/usr/bin/env python3
"""Bounded actual-RGB transfer-offset control with both erasure variants."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import probes.render_full_battle as render_module
from probes.probe_full_erase_control import NativeFrames, NativeMasks, ExactEraseRenderer, sha
from cadence.foreground_color_control import estimate_foreground_colors


def affine_coefficients(image, background, observed, alpha):
    """Allow bounded additive offsets; inferred background remains inferred."""
    p = image - (1 - alpha[..., None]) * background
    soft = (alpha > 0) & (alpha < 1)
    infeasible = soft & ((p < 0).any(axis=2) | (p > 255).any(axis=2))
    if infeasible.any():
        estimated = estimate_foreground_colors(image, alpha)
        p[infeasible] = estimated['offset_ml'][infeasible]
    p[alpha == 0] = 0
    p[alpha == 1] = image[alpha == 1]
    return np.clip(p, 0, 255).astype(np.float32), soft & (~observed | infeasible)


def main():
    cv2.setNumThreads(4)
    out = Path('work/video-review/battle-additive-offset-control-v1')
    previous = Path('work/video-review/battle-erase-footprint-control-v1')
    if out.exists():
        raise ValueError('fresh output required')
    previous_report = json.loads((previous / 'report.json').read_text())
    for path, expected in previous_report['input_and_producer_sha256'].items():
        if sha(path) != expected:
            raise ValueError('baseline producer or input changed')
    camera_path = Path('work/video-review/exposure-control-v1/street-busy/report.json')
    placement_path = Path('work/placement/full-shot-instance-v5-held-prior/placements.npz')
    atlas_path = Path('work/observed-background/battle-full-conditional-v1/atlas.npz')
    matte_directory = Path('work/cohort-matte/battle-full-vitmatte-opaque-v2')
    mask_directory = Path('work/semantic/battle-twelve-keyed-gpu-filled-v1')
    camera_report = json.loads(camera_path.read_text())
    with np.load(placement_path, allow_pickle=False) as data:
        motion = {key: data[key].copy() for key in data.files}
    with np.load(atlas_path, allow_pickle=False) as data:
        atlas = {key: data[key].copy() for key in data.files}
    motion['source_pixel_sha256'] = [row['pixel_sha256'] for row in camera_report['source_manifest']]
    frames = NativeFrames(Path(camera_report['source']), camera_report['source_manifest'])
    masks = NativeMasks(mask_directory)
    cameras = np.asarray(camera_report['camera']['matrices'])
    inputs = [Path(__file__), previous / 'report.json']
    inputs += [previous / f'{variant}-{index:05d}.png' for index in (0, 6) for variant in ('baseline', 'no-dilate')]
    hashes = dict(previous_report['input_and_producer_sha256'])
    hashes.update({str(path.resolve()): sha(path) for path in inputs})
    out.mkdir(parents=True)
    old_function = render_module.source_coefficients
    render_module.source_coefficients = affine_coefficients
    extra = render_module.FullRenderer(frames, masks, atlas, motion, cameras, matte_directory)
    exact = ExactEraseRenderer(frames, masks, atlas, motion, cameras, matte_directory)
    rois = {'green_hand': (210, 590, 420, 260), 'left_head': (210, 400, 420, 240),
            'central': (800, 590, 300, 490), 'sky': (100, 280, 420, 220)}
    rows = []
    try:
        for output in (0, 6):
            time = Fraction(output * 400, 1001)
            original = np.rint(frames[int(time)]).astype(np.uint8)
            baseline = cv2.imread(str(previous / f'baseline-{output:05d}.png'), cv2.IMREAD_UNCHANGED)
            a, ledger = extra.render(time)
            b, _ = exact.render(time)
            a, b = np.rint(a).astype(np.uint8), np.rint(b).astype(np.uint8)
            cv2.imwrite(str(out / f'additive-extra-{output:05d}.png'), a)
            cv2.imwrite(str(out / f'additive-exact-{output:05d}.png'), b)
            regions = {}
            for name, (x, y, w, h) in rois.items():
                panels, metrics = [], {}
                for label, pixels in [('Original reference', original), ('Old bounded alpha color', baseline),
                                      ('P + Q, extra erasure', a), ('P + Q, exact erasure', b)]:
                    header = np.zeros((32, w, 3), np.uint8)
                    cv2.putText(header, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
                    crop = pixels[y:y + h, x:x + w]
                    panels.append(np.vstack((header, crop)))
                    if output == 0:
                        metrics[label] = float(np.abs(crop.astype(float) - original[y:y + h, x:x + w]).mean())
                cv2.imwrite(str(out / f'{name}-{output:05d}.png'), np.hstack(panels))
                regions[name] = dict(source0_mae=metrics) if output == 0 else {}
            rows.append(dict(output=output, source_time=str(time), regions=regions,
                             translations_xy=ledger['layer_translations_xy']))
    finally:
        render_module.source_coefficients = old_function
    if any(sha(path) != expected for path, expected in hashes.items()):
        raise ValueError('input or producer changed during control')
    report = dict(status='complete', quality_accepted=False, original_rgb_modified=False,
        changes=['Keep nonnegative bounded P even if P>255*alpha.',
                 'Keep P computed using the inferred atlas when bounded; its support remains inferred.',
                 'Negative/infeasible P retains the previous color-model inference.'],
        background_or_alpha_changed=False, input_and_producer_sha256=hashes, results=rows)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
