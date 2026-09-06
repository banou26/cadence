#!/usr/bin/env python3
"""Build a source-bound full-shot background while placement/matting run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.native_atlas import build_atlas
from probes.recover_observed_backgrounds import reference_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--camera', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('choose a new atlas path')
    report = json.loads(args.camera.read_text())
    cameras = np.asarray(report['camera']['matrices'])
    frames, masks, hashes, mask_hashes = [], [], [], []
    paths = sorted(args.source.glob('f*.png'))
    if len(paths) != len(cameras) or report['status'] != 'complete':
        raise ValueError('complete native camera calibration required')
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if image.dtype != np.uint16 or digest != report['source_manifest'][index]['pixel_sha256']:
            raise ValueError('native source pixel mismatch')
        frames.append(image.astype(np.float32) / 257)
        hashes.append(digest)
        mask_path = args.masks / f'source-{index:05d}' / 'masks.npz'
        with np.load(mask_path, allow_pickle=False) as data:
            value = data['masks']
            if value.dtype != bool or value.shape[1:] != image.shape[:2] or int(data['source_index']) != index:
                raise ValueError('native mask mismatch')
            masks.append(value.any(axis=0))
        mask_hashes.append(hashlib.sha256(mask_path.read_bytes()).hexdigest())
    frames, masks = np.stack(frames), np.stack(masks)
    reference, shape = reference_geometry(cameras, frames.shape[:3])
    cv2.setNumThreads(4)
    atlas = build_atlas(frames, masks, cameras, reference, shape,
        progress=lambda n, total, observed: print(f'atlas {n}/{total} rows; {observed} conditional pixels', flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **atlas)
    binding = dict(source_pixel_sha256=hashes, mask_sha256=mask_hashes,
                   camera=str(args.camera.resolve()), conditional_observed_pixels=int(atlas['observed'].sum()),
                   inferred_pixels=int(atlas['inferred'].sum()),
                   model='masked temporal agreement, single observed donor, explicitly inferred spatial completion')
    args.out.with_suffix('.json').write_text(json.dumps(binding, indent=2) + '\n')
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
