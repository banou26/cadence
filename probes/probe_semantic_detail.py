#!/usr/bin/env python3
"""Audit thin native geometry without changing automatic prompts or output masks.

ROIs affect reporting/crops only, never inference or model prompts. All prompts
and decisions come from a previously saved automatic semantic-probe report.
Alternative proposals and motion evidence are not labeled pixel ground truth.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.io import frame_names, load16
from cadence.layers import refine_alpha
from cadence.segmentation import _evidence
from cadence.semantic import _load_predictor


def _roi(value):
    name, raw = value.split(':', 1)
    bounds = tuple(int(part) for part in raw.split(','))
    if len(bounds) != 4 or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise argparse.ArgumentTypeError('ROI must be name:X0,Y0,X1,Y1')
    return name, bounds


def _percentiles(values):
    return np.percentile(values, [0, 10, 50, 90, 100]).tolist() if values.size else []


def _panel(image, title):
    panel = np.zeros((image.shape[0] + 26, image.shape[1], 3), np.uint8)
    panel[26:] = image
    cv2.putText(panel, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv2.LINE_AA)
    return panel


def _write(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError('cannot write ' + str(path))


def main():
    """Reproduce saved proposals and persist source/mask/evidence close-ups."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('--saved', type=Path, required=True)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--old-mask', type=Path, help='optional earlier NPZ masks for a direct user comparison')
    parser.add_argument('--roi', type=_roi, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    saved = json.loads((args.saved / 'report.json').read_text())
    names = frame_names(args.shot)
    indices = saved['source_window']
    index = indices.index(saved['source_index'])
    image16 = load16(str(args.shot / names[saved['source_index']]))
    frames = np.stack([load16(str(args.shot / names[i])).astype(np.float32) / 257 for i in indices])
    height, width = image16.shape[:2]
    for _, (x0, y0, x1, y1) in args.roi:
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            raise ValueError('reporting ROI is outside the native image')
    positions = np.asarray(json.loads(args.motion.read_text())['positions'])
    if positions.ndim == 3:
        positions = positions[0]
    matrices = np.repeat(np.eye(3)[None], len(indices), axis=0)
    matrices[:, :2, 2] = positions[indices]
    native_score, native_diagnostic, _ = _evidence(frames, matrices, index, 3)
    size = (saved['analysis_width'], saved['analysis_height'])
    small = np.stack([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames])
    scale = np.diag([size[0] / width, size[1] / height, 1])
    coarse_score, _, _ = _evidence(small, scale @ matrices @ np.linalg.inv(scale), index, 3)
    coarse_native = cv2.resize(coarse_score, (width, height), interpolation=cv2.INTER_NEAREST)
    selected = np.load(args.saved / 'masks.npz')['masks'][0]
    alpha3 = refine_alpha(frames[index], selected, radius=3)
    enclosed = binary_fill_holes(selected) & ~selected
    old_mask = np.load(args.old_mask)['masks'][0] if args.old_mask else None
    selected_logits = np.full((height, width), -100, np.float32)
    accepted_union = np.zeros((height, width), bool)
    selected_union = np.zeros((height, width), bool)
    proposal_rows = []
    predictor, context = _load_predictor(args.checkpoint, args.config, args.repo)
    bgr = np.rint(frames[index]).astype(np.uint8)
    args.out.mkdir(parents=True, exist_ok=True)
    crops = {name: {} for name, _ in args.roi}
    with context():
        predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        for prompt in sorted({row['prompt'] for row in saved['proposals']}):
            rows = [(i, row) for i, row in enumerate(saved['proposals']) if row['prompt'] == prompt]
            first = rows[0][1]
            logits, qualities, _ = predictor.predict(point_coords=np.asarray(first['points_xy'], np.float32),
                                                      point_labels=np.asarray(first['point_labels'], np.int32),
                                                      normalize_coords=True, multimask_output=True,
                                                      return_logits=True)
            for proposal_index, row in rows:
                value = logits[row['variant']]
                mask = value > 0
                if row['accepted']:
                    accepted_union |= mask
                if row['selected']:
                    selected_union |= mask
                    selected_logits = np.maximum(selected_logits, value)
                item = {key: row[key] for key in ('prompt', 'variant', 'accepted', 'selected', 'reason',
                                                 'predicted_quality', 'stability')}
                item['proposal_index'] = proposal_index
                item['rois'] = {}
                for name, (x0, y0, x1, y1) in args.roi:
                    crop = mask[y0:y1, x0:x1]
                    omitted = crop & ~selected[y0:y1, x0:x1]
                    item['rois'][name] = dict(proposal_pixels=int(crop.sum()),
                                              outside_selected=int(omitted.sum()),
                                              outside_selected_native_screen=int((omitted & (native_score[y0:y1, x0:x1] >= 1)).sum()),
                                              outside_selected_native_world=int((omitted & (native_score[y0:y1, x0:x1] <= -1)).sum()))
                    crops[name][f'proposal_{proposal_index:03d}_logits'] = value[y0:y1, x0:x1].copy()
                proposal_rows.append(item)
    mismatch = int((selected_union != selected).sum())
    if mismatch:
        raise RuntimeError(f'saved selected masks did not reproduce exactly: {mismatch} pixels differ')
    distance = distance_transform_edt(~selected)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 25, 60) > 0
    omitted_evidence = ~selected & (native_score >= 1) & (distance <= 12)
    report = dict(source_index=saved['source_index'], source_name=names[saved['source_index']],
                  source_window=indices, reproduced_selected_mask_xor=mismatch,
                  native_evidence=native_diagnostic, selected_proposals=saved['selected_proposals'],
                  scope='reporting ROIs only; alternative proposals and motion evidence are not ground truth',
                  proposals=proposal_rows, rois={})
    for name, (x0, y0, x1, y1) in args.roi:
        ys, xs = slice(y0, y1), slice(x0, x1)
        source = bgr[ys, xs]
        mask = selected[ys, xs]
        score = native_score[ys, xs]
        candidate = omitted_evidence[ys, xs]
        alternative = accepted_union[ys, xs] & ~mask
        detail = dict(bounds=[x0, y0, x1, y1], selected_pixels=int(mask.sum()),
                      native_screen_outside_selected=int(((score >= 1) & ~mask).sum()),
                      coarse_screen_outside_selected=int(((coarse_native[ys, xs] >= 1) & ~mask).sum()),
                      native_screen_within_12px=int(candidate.sum()),
                      native_screen_edges_within_12px=int((candidate & edges[ys, xs]).sum()),
                      accepted_alternative_pixels=int(alternative.sum()),
                      accepted_alternative_native_screen=int((alternative & (score >= 1)).sum()),
                      alpha3_on_native_screen_omissions=_percentiles(alpha3[ys, xs][candidate]),
                      alpha3_recovers_native_screen_over_half=int((candidate & (alpha3[ys, xs] > .5)).sum()),
                      alpha3_recovers_native_screen_over_95=int((candidate & (alpha3[ys, xs] > .95)).sum()),
                      enclosed_missing_pixels=int(enclosed[ys, xs].sum()),
                      alpha3_on_enclosed_missing=_percentiles(alpha3[ys, xs][enclosed[ys, xs]]),
                      alpha3_recovers_enclosed_over_95=int((enclosed[ys, xs] & (alpha3[ys, xs] > .95)).sum()),
                      selected_logits_on_native_screen_omissions=_percentiles(selected_logits[ys, xs][candidate]))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
        detail['omitted_evidence_components'] = []
        for component in sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:12]:
            x, y, w, h, area = stats[component].tolist()
            region = labels == component
            detail['omitted_evidence_components'].append(dict(bounds=[x + x0, y + y0, w, h], pixels=area,
                                                              recovered_by_accepted_alternative=int((region & alternative).sum()),
                                                              selected_logit_median=float(np.median(selected_logits[ys, xs][region]))))
        report['rois'][name] = detail
        target = args.out / name
        target.mkdir(exist_ok=True)
        _write(target / 'source16.png', image16[ys, xs])
        _write(target / 'mask.png', mask.astype(np.uint8) * 255)
        _write(target / 'accepted-alternative.png', alternative.astype(np.uint8) * 255)
        _write(target / 'native-screen-omitted.png', candidate.astype(np.uint8) * 255)
        _write(target / 'alpha3.png', np.rint(alpha3[ys, xs] * 65535).astype(np.uint16))
        outline = source.copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outline, contours, -1, (0, 230, 255), 1)
        motion = source.copy()
        motion[score >= 1] = (motion[score >= 1].astype(float) * .4 + np.array([50, 240, 50]) * .6).astype(np.uint8)
        motion[score <= -1] = (motion[score <= -1].astype(float) * .4 + np.array([240, 100, 50]) * .6).astype(np.uint8)
        alternate = source.copy()
        alternate[alternative] = (40, 40, 250)
        heat = np.uint8(np.clip((selected_logits[ys, xs] + 8) / 16, 0, 1) * 255)
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)
        comparison = np.vstack((np.hstack((_panel(source, 'Source'), _panel(outline, 'Selected contour'),
                                            _panel(cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR), 'Selected mask'))),
                                np.hstack((_panel(motion, 'Native motion: green=screen'), _panel(alternate, 'Accepted but discarded'),
                                            _panel(heat, 'Selected logits: -8 to +8')))))
        _write(target / 'comparison.png', comparison)
        if source.shape[1] <= 220:
            _write(target / 'comparison-2x.png', cv2.resize(comparison, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        if old_mask is not None:
            overlay_panels = [_panel(source, 'Source')]
            mask_panels = [_panel(source, 'Source')]
            for value, title in ((old_mask[ys, xs], 'Earlier tiny mask'), (mask, 'Large raw mask'),
                                 (alpha3[ys, xs], 'Large + radius3 matte')):
                marked = source.copy()
                outlines, _ = cv2.findContours((value > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(marked, outlines, -1, (0, 230, 255), 1)
                overlay_panels.append(_panel(marked, title))
                mask_panels.append(_panel(cv2.cvtColor(np.rint(value * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), title))
            direct = np.vstack((np.hstack(overlay_panels), np.hstack(mask_panels)))
            _write(target / 'source-tiny-large-alpha3.png', direct)
            if source.shape[1] <= 220:
                _write(target / 'source-tiny-large-alpha3-2x.png', cv2.resize(direct, None, fx=2, fy=2,
                                                                          interpolation=cv2.INTER_NEAREST))
        np.savez_compressed(target / 'diagnostic.npz', source=frames[index, ys, xs], selected=mask,
                            native_score=score, coarse_score=coarse_native[ys, xs],
                            selected_logits=selected_logits[ys, xs], accepted_alternative=alternative,
                            alpha3=alpha3[ys, xs], enclosed_missing=enclosed[ys, xs],
                            **crops[name])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(source_index=report['source_index'], rois=report['rois']), indent=2), flush=True)


if __name__ == '__main__':
    main()
