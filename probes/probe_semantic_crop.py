#!/usr/bin/env python3
"""Compare automatic whole-image and object-crop SAM masks, without RGB synthesis.

The saved accepted object's bounds determine the crop and optional box prompt.
Reporting ROIs do not alter inference. Extra mask area is not ground truth.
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

from cadence.io import load16
from cadence.semantic import _load_predictor


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--saved', type=Path, default=Path('work/semantic/street-large-final/source-00000'))
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy/f00000.png'))
    parser.add_argument('--proposal', type=int, default=4)
    parser.add_argument('--detail', type=Path, default=Path('work/semantic-detail/source0'))
    parser.add_argument('--padding', type=int, default=48)
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/sam2.1_hiera_large.pt'))
    parser.add_argument('--repo', type=Path, default=Path('work/models/sam2'))
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    saved = json.loads((args.saved / 'report.json').read_text())
    if args.proposal not in saved['selected_proposals'] or args.padding < 0:
        raise ValueError('need a saved automatically selected proposal and nonnegative padding')
    proposal = saved['proposals'][args.proposal]
    if not proposal['accepted'] or not proposal['selected']:
        raise ValueError('proposal must be accepted and selected')
    image16 = load16(str(args.source))
    original = cv2.imread(str(args.saved / f'object-{args.proposal:03d}.png'), cv2.IMREAD_UNCHANGED) > 0
    if original.shape != image16.shape[:2] or not original.any():
        raise ValueError('saved object and source geometry disagree')
    h, w = original.shape
    yy, xx = np.nonzero(original)
    bbox = [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
    x0, y0 = max(0, bbox[0] - args.padding), max(0, bbox[1] - args.padding)
    x1, y1 = min(w, bbox[2] + args.padding), min(h, bbox[3] + args.padding)
    points = np.asarray(proposal['points_xy'], np.float32) - [x0, y0]
    labels = np.asarray(proposal['point_labels'], np.int32)
    box = np.asarray(bbox, np.float32) - [x0, y0, x0, y0]
    if not ((points[:, 0] >= 0) & (points[:, 0] < x1 - x0)
            & (points[:, 1] >= 0) & (points[:, 1] < y1 - y0)).all():
        raise ValueError('saved automatic prompt is outside the derived crop')
    bgr = np.clip(np.rint(image16.astype(np.float32) / 257), 0, 255).astype(np.uint8)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(source=str(args.source.resolve()), source_sha256=digest(args.source),
                  seed_report_sha256=digest(args.saved / 'report.json'), source_window=saved['source_window'],
                  seed_proposal=args.proposal, prompt_provenance='unchanged saved automatic motion point',
                  crop_provenance='accepted object bounds plus fixed padding, clipped to native frame',
                  full_object_bounds=bbox, crop_bounds=[x0, y0, x1, y1], padding=args.padding,
                  original_points=proposal['points_xy'], crop_points=points.tolist(), derived_box=box.tolist(),
                  checkpoint_sha256=digest(args.checkpoint), config=args.config,
                  scope='resolution diagnostic only; neither additional area nor motion agreement is mask ground truth',
                  model_input='uint16 /257 rounded to uint8 RGB crop only; source remains untouched', arms=[])
    import torch
    torch.set_num_threads(2)
    predictor, context = _load_predictor(args.checkpoint, args.config, args.repo)
    rois = dict(hair=[870, 610, 1030, 750], wand=[790, 860, 1240, 1080])
    masks, logits_all = {}, {}
    with context():
        start = time.perf_counter()
        predictor.set_image(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        report['encode_seconds'] = time.perf_counter() - start
        for name, extra in (('point_only', {}), ('point_and_derived_box', dict(box=box))):
            start = time.perf_counter()
            logits, qualities, _ = predictor.predict(point_coords=points, point_labels=labels,
                                                      normalize_coords=True, multimask_output=True,
                                                      return_logits=True, **extra)
            row = dict(name=name, decode_seconds=time.perf_counter() - start, proposals=[])
            for variant, (values, quality) in enumerate(zip(logits, qualities)):
                key = f'{name}_{variant}'
                full = np.zeros((h, w), bool)
                full[y0:y1, x0:x1] = values > 0
                masks[key], logits_all[key] = full, values.astype(np.float16)
                item = dict(variant=variant, predicted_quality=float(quality), pixels=int(full.sum()),
                            stability=float((values > 1).sum() / max((values > -1).sum(), 1)),
                            added_vs_object=int((full & ~original).sum()), removed_vs_object=int((original & ~full).sum()),
                            rois={})
                for roi_name, (rx0, ry0, rx1, ry1) in rois.items():
                    info = np.load(args.detail / roi_name / 'diagnostic.npz')
                    candidate = full[ry0:ry1, rx0:rx1]
                    baseline = info['selected']
                    added, removed = candidate & ~baseline, baseline & ~candidate
                    observed = info['native_score']
                    item['rois'][roi_name] = dict(
                        added_vs_selected_union=int(added.sum()), removed_vs_selected_union=int(removed.sum()),
                        added_strong_screen=int((added & (observed >= 1)).sum()),
                        added_strong_world=int((added & (observed <= -1)).sum()),
                        removed_strong_screen=int((removed & (observed >= 1)).sum()),
                        crop_coverage=float(max(0, min(rx1, x1) - max(rx0, x0))
                                            * max(0, min(ry1, y1) - max(ry0, y0)) / ((rx1-rx0)*(ry1-ry0))))
                row['proposals'].append(item)
            report['arms'].append(row)
    for roi_name, (rx0, ry0, rx1, ry1) in rois.items():
        source = bgr[ry0:ry1, rx0:rx1]
        baseline = np.load(args.detail / roi_name / 'diagnostic.npz')['selected']
        panels = []
        for name, full in [('full-frame selected', None), *masks.items()]:
            value = baseline if full is None else full[ry0:ry1, rx0:rx1]
            overlay = source.copy()
            contours, _ = cv2.findContours(value.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (20, 235, 235), 1)
            panel = np.full((source.shape[0] + 24, source.shape[1], 3), 20, np.uint8)
            panel[24:] = overlay
            cv2.putText(panel, name, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, .35, (235, 235, 235), 1, cv2.LINE_AA)
            panels.append(panel)
        sheet = np.concatenate(panels, axis=0)
        cv2.imwrite(str(args.out / f'{roi_name}-comparison.png'), sheet)
        if source.shape[1] < 200:
            cv2.imwrite(str(args.out / f'{roi_name}-comparison-3x.png'), cv2.resize(sheet, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    np.savez_compressed(args.out / 'masks.npz', original=original, **masks)
    np.savez_compressed(args.out / 'crop-logits.npz', **logits_all)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
