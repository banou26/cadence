#!/usr/bin/env python3
"""Recompose the diagnosed held shoulder with source-only SAM mask proposals.

The prompts in the supplied SAM run are manual diagnostic input, not automatic
segmentation evidence. All proposals are evaluated, without truth-based ranking.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
from cadence.segmentation import segment_screen
from eval.real_layered import _image_strip, stable_regions, error_statistics
from tools.layered import load_frames, output16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sam-run', type=Path, default=Path('work/sam2/street92'))
    parser.add_argument('--out', type=Path, default=Path('work/sam2/street93-recompose'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    saved = np.load('work/real-layered/street-strict/analysis.npz')
    frames, _ = load_frames('work/shots/street-busy', 640)
    source = frames[::2]
    camera = CameraPath(saved['even_camera'])
    reference = saved['metric_reference_camera']
    masks, segmentation = segment_screen(source, camera)
    sam_report = json.loads((args.sam_run / 'report.json').read_text())
    predictions = np.load(args.sam_run / 'predictions.npz')['masks']
    regions = stable_regions(frames[93], frames[92], frames[94],
                              reference[93], reference[92], reference[94])
    blob = np.zeros(frames.shape[1:3], bool)
    component = cv2.imread('work/confirmed-diagnosis/street-busy-f00093/component.png', 0) > 0
    blob[176:256, 472:555] = component
    regions['previously_diagnosed_shoulder'] = blob
    report = dict(scope='manual prompted mask experiment, not automatic performance',
                  source_only_mask_frame=92, target_frame=93,
                  sam_report=sam_report, segmentation=segmentation, arms={},
                  code_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ('cadence/layers.py', 'cadence/segmentation.py',
                                            'probes/probe_sam_recompose.py')})
    rendered = {}
    for index in range(-1, len(predictions)):
        name = 'classical' if index < 0 else 'sam_%d' % index
        candidate = masks.copy()
        if index >= 0:
            mask = cv2.resize(predictions[index].astype(np.float32),
                               (frames.shape[2], frames.shape[1]), interpolation=cv2.INTER_AREA) > .5
            candidate[46] |= mask
        renderer = LayeredRenderer(source, camera, candidate)
        image, info = renderer.render(46.5, return_info=True)
        error = np.abs(image - frames[93]).mean(axis=2)
        report['arms'][name] = dict(regions={key: error_statistics(error, scope)
                                            for key, scope in regions.items()}, render_info=info)
        rendered[name] = image
        cv2.imwrite(str(args.out / (name + '.png')), output16(image))
        print(name, report['arms'][name]['regions']['previously_diagnosed_shoulder'], flush=True)
    crop = np.s_[160:280, 450:575]
    panels = [frames[93][crop], frames[92][crop]] + [value[crop] for value in rendered.values()]
    labels = ['Photographed truth', 'Held source'] + list(rendered)
    panels = [cv2.resize(panel, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for panel in panels]
    cv2.imwrite(str(args.out / 'shoulder-comparison.png'), _image_strip(panels, labels))
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
