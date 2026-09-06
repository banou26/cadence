#!/usr/bin/env python3
"""Inspect automatic source-only motion-seeded semantic masks on selected frames.

Each target uses only its contiguous source-neighbor window. No manual object
coordinates, masks, or hidden intermediate frames are supplied to inference.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath
from cadence.io import frame_names, load16
from cadence.semantic import infer_screen_masks


def load_camera_cache(path, source_count, source_shape):
    """Load a native camera path only when cached frame geometry matches sources.

    The layered-export cache records shape as (N,H,W). A matching frame count
    alone cannot identify native coordinates, and unlabelled legacy caches are
    refused rather than silently applying scaled translations to source pixels.
    """
    expected=(source_count,*source_shape)
    if len(expected)!=3 or min(expected)<1:
        raise ValueError('source count and native height/width must be positive')
    with np.load(path) as data:
        if 'shape' not in data:
            raise ValueError('cached camera has no source geometry; use a native layered-export cache')
        if not np.array_equal(data['shape'],expected):
            raise ValueError('cached camera geometry must match native source count, height, and width')
        matrices=data['camera'].copy()
    if matrices.shape!=(source_count,3,3):
        raise ValueError('cached camera must match source count')
    CameraPath(matrices)
    return matrices


def main():
    """Save native masks, source overlays, and every automatic proposal decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('--frames', default='0,24,92', help='comma-separated sorted source indices')
    motion = parser.add_mutually_exclusive_group(required=True)
    motion.add_argument('--motion', type=Path)
    motion.add_argument('--analysis', type=Path, help='native layered-export analysis.npz camera')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_t.yaml')
    parser.add_argument('--max-prompts', type=int, default=24)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--raw-proposals', action='store_true', help='save raw threshold and stability masks')
    parser.add_argument('--radius', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.frames.split(',')]
    names = frame_names(args.shot)
    if not names:
        raise ValueError('no source frames found')
    if args.analysis:
        source_shape=load16(str(args.shot/names[0])).shape[:2]
        matrices=load_camera_cache(args.analysis,len(names),source_shape)
    else:
        data = json.loads(args.motion.read_text())
        positions = np.asarray(data['positions'], np.float64)
        if positions.ndim == 3 and positions.shape[0] == 1:
            positions = positions[0]
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < len(names):
            raise ValueError('probe requires a single native-coordinate camera-position path')
        matrices = CameraPath.from_positions(positions).matrices
    if args.threads < 1:
        raise ValueError('threads must be positive')
    import torch
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for index in indices:
        if not 0 <= index < len(names):
            raise ValueError('target source index is out of range')
        start, end = max(0, index - args.radius), min(len(names), index + args.radius + 1)
        frames = np.stack([load16(str(args.shot / names[i])).astype(np.float32) / 257
                           for i in range(start, end)])
        camera = CameraPath(matrices[start:end], [])
        target = args.out / f'source-{index:05d}'
        target.mkdir(exist_ok=True)
        def save_object(frame, proposal_index, mask, decision):
            cv2.imwrite(str(target / f'object-{proposal_index:03d}.png'), mask.astype(np.uint8) * 255)
        def save_proposal(frame, proposal_index, logits, metadata):
            threshold = metadata['mask_threshold']
            levels = np.stack([logits > threshold - 1, logits > threshold,
                               logits > threshold + 1], axis=-1)
            cv2.imwrite(str(target / f'raw-{proposal_index:03d}.png'), levels.astype(np.uint8) * 255)
        masks, diagnostic = infer_screen_masks(frames, camera, args.checkpoint, args.config,
                                                max_prompts=args.max_prompts, repo=args.repo,
                                                radius=args.radius, frame_indices=[index - start],
                                                object_callback=save_object,
                                                proposal_callback=save_proposal if args.raw_proposals else None)
        row = diagnostic[0]
        row.update(source_index=index, source_name=names[index], source_window=list(range(start, end)))
        np.savez_compressed(target / 'masks.npz', masks=masks, source_index=index)
        cv2.imwrite(str(target / 'mask.png'), masks[0].astype(np.uint8) * 255)
        source = np.rint(frames[index - start]).astype(np.uint8)
        overlay = source.copy()
        contours, _ = cv2.findContours(masks[0].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (40, 230, 230), 2)
        for proposal in row['proposals']:
            if proposal['variant'] == 0:
                point = tuple(np.rint(proposal['points_xy'][0]).astype(int))
                cv2.drawMarker(overlay, point, (60, 230, 60), cv2.MARKER_CROSS, 11, 2)
        cv2.imwrite(str(target / 'overlay.png'), overlay)
        cv2.imwrite(str(target / 'source.png'), source)
        (target / 'report.json').write_text(json.dumps(row, indent=2) + '\n')
        short = {key: row[key] for key in ('source_index', 'status', 'prompt_count', 'proposal_count',
                                         'selected_proposals', 'screen_fraction', 'total_seconds')}
        summary.append(short)
        print(json.dumps(short), flush=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
