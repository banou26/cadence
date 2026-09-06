#!/usr/bin/env python3
"""Re-evaluate source-derived SAM object crops, including unstable seed contours.

All crops and prompts come from recorded automatic source-image proposals.
Motion-consistent candidates are ranked by observed screen support, independent
of inspection crops or rendered results. This is a contour experiment only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import frame_names, load16
from cadence.segmentation import _evidence
from cadence.semantic import _load_predictor, classify_proposal, select_proposals


def run(args):
    saved = json.loads((args.saved / 'report.json').read_text())
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    names = frame_names(args.source)
    frame, window = saved['source_index'], saved['source_window']
    frames = np.stack([load16(str(args.source / names[i])).astype(np.float32) / 257 for i in window])
    height, width = frames.shape[1:3]
    with np.load(args.analysis) as data:
        shape, matrices = data['shape'], data['camera'][window]
    if tuple(shape[1:]) != (height, width):
        raise ValueError('camera cache must have native source geometry')
    size = (min(640, width), round(height * min(640, width) / width))
    images = np.stack([cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in frames])
    scale = np.diag([size[0] / width, size[1] / height, 1.0])
    score, evidence, _ = _evidence(images, scale @ matrices @ np.linalg.inv(scale), window.index(frame), 3)
    seeds = []
    for index, metadata in enumerate(saved['proposals']):
        packed = cv2.imread(str(args.saved / f'raw-{index:03d}.png'))
        if packed is None:
            raise ValueError('raw proposals are required; run probe_semantic.py --raw-proposals')
        mask = packed[..., 1] > 0
        small = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        decision = classify_proposal(small, score)
        if not decision['accepted']:
            continue
        yy, xx = np.nonzero(mask)
        box = np.array([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1], int)
        seeds.append(dict(index=index, bounds=box, mask=small > .5, decision=decision,
                          metadata=metadata))
    seeds.sort(key=lambda row: row['decision']['strong_screen_pixels'], reverse=True)
    chosen = []
    for candidate in seeds:
        if any((candidate['mask'] & old['mask']).sum() >= .85 *
               (candidate['mask'] | old['mask']).sum() for old in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) >= args.max_crops:
            break
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(4)
    predictor, context = _load_predictor(args.checkpoint, args.config, args.repo)
    source = np.clip(np.rint(frames[window.index(frame)]), 0, 255).astype(np.uint8)
    report = dict(status='running', source_index=frame, source_window=window,
                  source_sha256=hashlib.sha256((args.source / names[frame]).read_bytes()).hexdigest(),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  seed_report_sha256=hashlib.sha256((args.saved / 'report.json').read_bytes()).hexdigest(),
                  crop_policy='motion-consistent raw proposals, support-ranked, IoU deduplicated, fixed padding',
                  prompt_policy='unchanged automatic source point plus proposal-derived bounding box',
                  scope='automatic contour experiment, not ground truth or artifact-free output',
                  evidence=evidence, crops=[])
    proposals = []
    with context():
        for seed in chosen:
            box = seed['bounds']
            x0, y0, x1, y1 = np.clip(box + [-args.padding, -args.padding, args.padding, args.padding],
                                     [0, 0, 0, 0], [width, height, width, height]).tolist()
            points = np.array(seed['metadata']['points_xy'], np.float32) - [x0, y0]
            if not ((points[:, 0] >= 0) & (points[:, 0] < x1 - x0)
                    & (points[:, 1] >= 0) & (points[:, 1] < y1 - y0)).all():
                continue
            started = time.perf_counter()
            predictor.set_image(cv2.cvtColor(source[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            logits, quality, _ = predictor.predict(point_coords=points,
                point_labels=np.array(seed['metadata']['point_labels'], np.int32),
                box=box - [x0, y0, x0, y0], normalize_coords=True,
                multimask_output=True, return_logits=True)
            report['crops'].append(dict(seed=seed['index'], bounds=[x0, y0, x1, y1],
                                         seconds=time.perf_counter() - started))
            for variant, (values, confidence) in enumerate(zip(logits, quality)):
                mask = np.zeros((height, width), bool)
                mask[y0:y1, x0:x1] = values > 0
                stability = float((values > 1).sum() / max((values > -1).sum(), 1))
                metadata = dict(seed=seed['index'], variant=variant, crop_bounds=[x0, y0, x1, y1],
                                stability=stability, prompt_inside=bool(values[int(round(points[0, 1])),
                                                                               int(round(points[0, 0]))] > 0))
                number = len(proposals)
                cv2.imwrite(str(args.out / f'proposal-{number:03d}.png'), mask.astype(np.uint8) * 255)
                overlay = source.copy()
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (20, 235, 235), 1)
                cv2.imwrite(str(args.out / f'overlay-{number:03d}.png'), overlay)
                proposals.append((mask, confidence, metadata))
            print(json.dumps(report['crops'][-1]), flush=True)
    selected, decisions = select_proposals(proposals, score)
    mask = np.zeros((height, width), bool)
    for index in selected:
        mask |= proposals[index][0]
    np.savez_compressed(args.out / 'masks.npz', source_indices=np.array([frame]), masks=mask[None])
    report.update(status='complete', selected_proposals=selected, proposals=decisions,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(selected=selected, screen_pixels=int(mask.sum()))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('saved', type=Path)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--padding', type=int, default=64)
    parser.add_argument('--max-crops', type=int, default=12)
    parser.add_argument('--repo', type=Path, default=Path('work/models/sam2'))
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/sam2.1_hiera_large.pt'))
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    args = parser.parse_args()
    if args.padding < 0 or args.max_crops < 1:
        parser.error('padding must be nonnegative and max-crops positive')
    run(args)


if __name__ == '__main__':
    main()
