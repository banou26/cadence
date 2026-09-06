#!/usr/bin/env python3
"""Posthoc coverage comparison; evaluation masks never affect reconstruction."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.recover_observed_backgrounds import digest, warp
from probes.trace_background_unknown import at, point


def load(directory):
    result, hashes = {}, {}
    for path in sorted(directory.glob('cohort-*.npz')):
        metadata = json.loads(path.with_suffix('.json').read_text())
        hashes[path.name] = digest(path)
        if hashes[path.name] != metadata['artifact_sha256']:
            raise ValueError('background archive digest differs')
        with np.load(path) as data:
            for slot, index in enumerate(data['source_indices']):
                result[int(index)] = (data['backgrounds'][slot], data['known'][slot], data['camera'][slot])
    return result, hashes


def run(args):
    if args.out.exists():
        raise ValueError('choose a new output')
    first, first_hashes = load(args.first)
    second, second_hashes = load(args.second)
    with np.load(args.masks) as data:
        masks = dict(zip(data['source_indices'].tolist(), data['masks']))
    rows = []
    for index in sorted(first.keys() & second.keys()):
        old, new = first[index], second[index]
        if not np.array_equal(old[2], new[2]):
            raise ValueError('camera differs')
        mask = masks[index].astype(np.uint8)
        band = ((cv2.dilate(mask, np.ones((21, 21), np.uint8)) > 0)
                & (cv2.erode(mask, np.ones((21, 21), np.uint8)) == 0))
        exterior = (cv2.dilate(mask, np.ones((161, 161), np.uint8)) > 0) & ~mask.astype(bool)
        shared = old[1] & new[1]
        rows.append(dict(source=index, full_pixels=int(mask.size),
                         old_known=int(old[1].sum()), new_known=int(new[1].sum()),
                         gained=int((new[1] & ~old[1]).sum()), lost=int((old[1] & ~new[1]).sum()),
                         shared_rgb_mae=float(np.abs(old[0][shared] - new[0][shared]).mean()),
                         band=dict(total=int(band.sum()), old=int((band & old[1]).sum()), new=int((band & new[1]).sum())),
                         exterior80=dict(total=int(exterior.sum()), old=int((exterior & old[1]).sum()), new=int((exterior & new[1]).sum()))))
    render = json.loads((args.render / 'report.json').read_text())
    ledger = render['frame_ledger'][6]
    matrix = np.asarray(ledger['transforms'][0])
    index = ledger['donor']
    points = []
    for xy in ((541, 849), (1827, 1006), (570, 960), (200, 1000)):
        source_xy = point(np.linalg.inv(matrix), xy)
        points.append(dict(output_xy=list(xy), source_xy=source_xy.tolist(),
                           old_complete=bool(at(first[index][1], source_xy) == 1),
                           new_complete=bool(at(second[index][1], source_xy) == 1),
                           old_bgr=at(first[index][0], source_xy).tolist(),
                           new_bgr=at(second[index][0], source_xy).tolist()))
    report = dict(scope='coverage only, not known-background truth or output quality certification',
                  first=str(args.first), second=str(args.second), first_hashes=first_hashes,
                  second_hashes=second_hashes, masks_evaluation_only=str(args.masks),
                  masks_sha256=digest(args.masks), producer_sha256=digest(__file__),
                  per_source=rows, output6_background_points=points)
    args.out.mkdir(parents=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=Path, default=Path('work/observed-background/street-control-camera-relaxed-v1'))
    parser.add_argument('--second', type=Path, default=Path('work/observed-background/street-control-camera-allphase-v1'))
    parser.add_argument('--masks', type=Path, default=Path('work/shot-masks/street0-11-joint-expanded-v3/masks.npz'))
    parser.add_argument('--render', type=Path, default=Path('work/video-review/battle-placement-coarse-relaxed-v1'))
    parser.add_argument('--out', type=Path, default=Path('work/observed-background/street-allphase-coverage-v1'))
    run(parser.parse_args())
