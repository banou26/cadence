#!/usr/bin/env python3
"""Trace rejected battle RGB back to supplied source transfer contributions.

This is a diagnostic of the existing result, not new motion or matte inference.
Unknown transfer values are retained exactly as the producer used them.
"""
import argparse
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
from probes.render_battle_layers import assign_coverage, foreground_drawing, grouped_masks, load_backgrounds, supplied_alpha


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def panel(items, roi):
    x, y, w, h = roi
    cells = []
    for name, pixels in items:
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
        cell = np.zeros((h + 24, w, 3), np.uint8)
        cell[24:] = np.rint(np.clip(pixels[y:y+h, x:x+w], 0, 255)).astype(np.uint8)
        cv2.putText(cell, name, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (230, 230, 230), 1)
        cells.append(cell)
    return np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:])])


def produce(candidate, out):
    if out.exists():
        raise ValueError('choose a new audit directory')
    report_path = candidate / 'report.json'
    original = json.loads(report_path.read_text())
    inputs = original['input_sha256']
    for name, expected in original['code_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('candidate producer differs from imported code: ' + name)
    for name, expected in inputs.items():
        if sha(name) != expected:
            raise ValueError('candidate input changed: ' + name)
    masks_path = next(Path(name) for name in inputs if name.endswith('/object-tracks.npz'))
    matte_path = next(Path(name) for name in inputs if name.endswith('/matte.npz'))
    placement = json.loads(Path(original['input_placement']).read_text())
    groups = placement['groups']
    names = [group['name'] for group in groups]
    order = [names.index(name) for name in original['frame_layer_names']]
    background = load_backgrounds(Path(original['background']))
    with np.load(masks_path) as data:
        masks, ids, indices = data['object_masks'], data['object_ids'], data['source_indices'].tolist()
    source = Path(original['source'])
    images, coverage, drawings, coarse = {}, {}, {}, {}
    def prepare(index):
        if index in images:
            return
        raw = load16(str(source / f'f{index:05d}.png'))
        if hashlib.sha256(raw.tobytes()).hexdigest() != original['source_manifest'][index]['pixel_sha256']:
            raise ValueError('source RGB changed')
        images[index] = raw.astype(np.float32) / 257
        coarse[index] = grouped_masks(masks[indices.index(index)], ids, groups)
        alpha, _ = supplied_alpha(matte_path, index, coarse[index].any(axis=0))
        coverage[index] = assign_coverage(coarse[index], alpha, order)

    out.mkdir(parents=True)
    cap = cv2.VideoCapture(str(candidate / 'candidate-rgb8.mp4'))
    frames = {}
    for frame in range(original['output_frames']):
        ok, pixels = cap.read()
        if not ok:
            raise ValueError('candidate decode failed')
        if frame in (3, 6, 12, 22):
            frames[frame] = pixels
    cap.release()
    rois = {'left_head': (180, 400, 300, 280), 'central_left': (740, 600, 320, 400),
            'right_rear': (1600, 560, 320, 450)}
    fixed_points = {'left_head': (280, 450), 'central_left': (855, 768), 'right_rear': (1611, 1003)}
    audit = dict(scope=__doc__, quality_accepted=False, source_report_sha256=sha(report_path),
                 source_video_sha256=sha(candidate / 'candidate-rgb8.mp4'), input_sha256=inputs,
                 audit_script_sha256=sha(__file__), frames=[])
    for output, pixels in frames.items():
        ledger = original['frame_ledger'][output]
        prepare(ledger['donor'])
        h, w = pixels.shape[:2]
        layers = []
        for draw_index, name, matrix in zip(ledger['drawing_indices'], original['frame_layer_names'], ledger['transforms']):
            slot = names.index(name)
            source_index = int(groups[slot]['exposure_times'][draw_index])
            prepare(source_index)
            key = source_index, slot
            if key not in drawings:
                drawings[key], _ = foreground_drawing(images[source_index], *background[source_index][:2],
                                                       coverage[source_index][slot], np.eye(3))
            drawing = drawings[key]
            opts = dict(M=np.asarray(matrix)[:2], dsize=(w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            p = cv2.warpAffine(drawing.offset, **opts, borderValue=0)
            q = cv2.warpAffine(drawing.attenuation, **opts, borderValue=(1, 1, 1))
            valid = cv2.warpAffine(drawing.known.astype(np.float32), **opts, borderValue=0) == 1
            warped_original = cv2.warpAffine(images[source_index], **opts, borderValue=0)
            bg_known = cv2.warpAffine(background[source_index][1].astype(np.float32), **opts, borderValue=0) == 1
            coarse_at_output = cv2.warpAffine(coarse[source_index][slot].astype(np.float32), **opts, borderValue=0)
            layers.append(dict(name=name, source=source_index, p=p, q=q, valid=valid, bg_known=bg_known,
                               warped_original=warped_original, coarse=coarse_at_output, matrix=matrix))
        total_p = np.zeros_like(pixels, np.float32)
        total_q = np.ones_like(pixels, np.float32)
        for layer in layers:
            total_p = layer['p'] + layer['q'] * total_p
            total_q *= layer['q']
        implied_canvas = np.divide(pixels - total_p, total_q, out=np.zeros_like(total_p), where=total_q > 1e-5)
        frame_report = dict(output=output, source_time=ledger['source_time'], regions=[])
        for region, roi in rois.items():
            focus = next(layer for layer in layers if layer['name'] == ('left_main' if region == 'left_head' else 'central' if region == 'central_left' else 'right'))
            alpha = 1 - focus['q'][..., 0]
            visible_q = np.ones_like(total_q)
            after = False
            for layer in layers:
                if after:
                    visible_q *= layer['q']
                if layer is focus:
                    after = True
            leaked = focus['p'] * visible_q
            x, y, rw, rh = roi
            eligible = np.zeros((h, w), bool)
            eligible[y:y+rh, x:x+rw] = True
            eligible &= (~focus['valid']) & (alpha > 0) & (alpha < 1) & (focus['coarse'] == 0)
            eligible &= (visible_q > .99).all(axis=2)
            scores = np.where(eligible, leaked.mean(axis=2), -1)
            px, py = fixed_points[region]
            traces = []
            if output == 6 or scores[py, px] >= 0:
                for layer in layers:
                    sx, sy, _ = np.linalg.inv(np.asarray(layer['matrix'])) @ [px, py, 1]
                    traces.append(dict(name=layer['name'], source=layer['source'], source_xy=[float(sx), float(sy)],
                                       offset_bgr=layer['p'][py, px].tolist(), attenuation_bgr=layer['q'][py, px].tolist(),
                                       known=bool(layer['valid'][py, px]), background_known=bool(layer['bg_known'][py, px]),
                                       coarse_coverage=float(layer['coarse'][py, px]),
                                       warped_source_bgr=layer['warped_original'][py, px].tolist()))
            frame_report['regions'].append(dict(region=region, roi_xywh=roi, candidate_count=int(eligible.sum()),
                sampled_xy=[int(px), int(py)], sampled_output_bgr=pixels[py, px].tolist(),
                implied_canvas_bgr=implied_canvas[py, px].tolist(), layer_trace=traces))
            cv2.imwrite(str(out / f'output-{output:03d}-{region}.png'), panel([
                ('Current source', images[ledger['donor']]), ('Actual candidate RGB', pixels), ('Layer source warped', focus['warped_original']),
                ('P contribution', focus['p']), ('Alpha', alpha*255), ('Known transfer', focus['valid']*255)], roi))
        audit['frames'].append(frame_report)
    for name, expected in original['code_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('candidate producer changed during audit: ' + name)
    audit['candidate_producer_sha256_verified'] = original['code_sha256']
    (out / 'report.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'frames': list(frames), 'out': str(out)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    produce(args.candidate, args.out)
