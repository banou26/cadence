#!/usr/bin/env python3
"""Actual-RGB A/B of one extra native erase dilation; no active producer edits."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import load16
from probes.render_full_battle import FullRenderer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NativeFrames:
    def __init__(self, source, manifest):
        self.source, self.manifest, self.cache = source, manifest, {}
        self.shape = (len(manifest), *manifest[0]['shape'])

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        if index not in self.cache:
            item = self.manifest[index]
            raw = load16(str(self.source / item['name']))
            if hashlib.sha256(raw.tobytes()).hexdigest() != item['pixel_sha256']:
                raise ValueError('source differs from calibration')
            self.cache[index] = raw.astype(np.float32) / 257
        return self.cache[index]


class NativeMasks:
    def __init__(self, directory):
        self.directory, self.cache = directory, {}

    def __getitem__(self, index):
        if index not in self.cache:
            with np.load(self.directory / f'source-{index:05d}/masks.npz', allow_pickle=False) as data:
                self.cache[index] = data['masks'].copy()
        return self.cache[index]


class ExactEraseRenderer(FullRenderer):
    def prepare(self, index):
        prepared = super().prepare(index)
        prepared['erase'] = prepared['alpha'] > 0
        return prepared


def main():
    cv2.setNumThreads(4)
    out = Path('work/video-review/battle-erase-footprint-control-v1')
    if out.exists():
        raise ValueError('fresh output required')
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
    baseline = FullRenderer(frames, masks, atlas, motion, cameras, matte_directory)
    candidate = ExactEraseRenderer(frames, masks, atlas, motion, cameras, matte_directory)
    paths = [camera_path, placement_path, atlas_path, Path(__file__),
             ROOT / 'probes/render_full_battle.py', ROOT / 'cadence/native_atlas.py',
             ROOT / 'cadence/foreground_color_control.py']
    paths += [directory / name for index in (0, 2) for directory, name in
              ((mask_directory, f'source-{index:05d}/masks.npz'),
               (matte_directory, f'source-{index:05d}.npz'))]
    hashes = {str(path.resolve()): sha(path) for path in paths}
    out.mkdir(parents=True)
    results = []
    rois = {'green_hand': (210, 590, 420, 260), 'left_head': (210, 400, 420, 240),
            'central': (800, 590, 300, 490), 'right_arm': (1280, 640, 500, 400)}
    for output in (0, 6):
        time = Fraction(output * 400, 1001)
        original = np.rint(frames[int(time)]).astype(np.uint8)
        old, old_ledger = baseline.render(time)
        new, new_ledger = candidate.render(time)
        old, new = np.rint(old).astype(np.uint8), np.rint(new).astype(np.uint8)
        cv2.imwrite(str(out / f'baseline-{output:05d}.png'), old)
        cv2.imwrite(str(out / f'no-dilate-{output:05d}.png'), new)
        regions = {}
        for name, (x, y, w, h) in rois.items():
            panel = []
            for title, pixels in [('Original reference', original), ('Existing extra erase', old), ('Exact alpha footprint', new)]:
                header = np.zeros((32, w, 3), np.uint8)
                cv2.putText(header, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1, cv2.LINE_AA)
                panel.append(np.vstack((header, pixels[y:y + h, x:x + w])))
            cv2.imwrite(str(out / f'{name}-{output:05d}.png'), np.hstack(panel))
            a, b, reference = old[y:y + h, x:x + w], new[y:y + h, x:x + w], original[y:y + h, x:x + w]
            regions[name] = dict(changed_pixels=int((a != b).any(axis=2).sum()))
            if output == 0:
                regions[name].update(old_source_mae=float(np.abs(a.astype(float) - reference).mean()),
                                     new_source_mae=float(np.abs(b.astype(float) - reference).mean()))
        results.append(dict(output=output, source_time=str(time), regions=regions,
                            same_layer_translations=old_ledger['layer_translations_xy'] == new_ledger['layer_translations_xy']))
    if any(sha(Path(path)) != value for path, value in hashes.items()):
        raise ValueError('an input or producer changed during the control')
    report = dict(status='complete', quality_accepted=False,
        change='only prepared erase changes from dilate(alpha>0,3x3) to alpha>0; same bilinear warp',
        source0_reference_comparison='valid source-0 endpoint RGB comparison; does not prove fractional target truth',
        input_and_producer_sha256=hashes, results=results)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['results'], indent=2), flush=True)


if __name__ == '__main__':
    main()
