#!/usr/bin/env python3
"""Add automatic native SAM contours from uncovered repeated motion witnesses.

Prompts and crop bounds are derived from observed SCREEN detail not covered by
the preceding automatic masks. No inspection region or rendered RGB enters.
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
from cadence.layers import warp_image, warp_validity
from cadence.semantic import _load_predictor, _native_points, _positive_points
from tools.layered import load_frames, preview


def digest(path):
    """Return a file SHA-256 without copying a model into memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def repeated_witness_scores(frames, matrices, *, radius=3, width=640):
    """Return signed evidence requiring two observed matching neighboring images.

Every comparison samples the target's coordinate system. Both models must fit
absolutely and beat the other by a fixed margin; conflicting repeated evidence
is unresolved. These are heuristic proposal seeds, not ownership certificates.
"""
    smooth = [cv2.GaussianBlur(frame, (0, 0), 1) for frame in frames]
    size = (min(width, frames.shape[2]), round(frames.shape[1] * min(width, frames.shape[2]) / frames.shape[2]))
    scores, rows = [], []
    for target in range(len(frames)):
        screen_votes = np.zeros(frames.shape[1:3], np.uint8)
        world_votes = np.zeros_like(screen_votes)
        for neighbor in range(max(0, target - radius), min(len(frames), target + radius + 1)):
            if neighbor == target:
                continue
            transform = matrices[target] @ np.linalg.inv(matrices[neighbor])
            valid = warp_validity(np.ones(frames.shape[1:3], bool), transform)
            screen = np.abs(smooth[target] - smooth[neighbor]).mean(axis=2)
            world = np.abs(smooth[target] - warp_image(smooth[neighbor], transform)).mean(axis=2)
            screen_votes += (valid & (screen <= 2) & (world >= 4)
                             & (world >= screen + 3) & (world >= 3 * screen)).astype(np.uint8)
            world_votes += (valid & (world <= 2) & (screen >= 4)
                            & (screen >= world + 3) & (screen >= 3 * world)).astype(np.uint8)
        sc, wo = screen_votes >= 2, world_votes >= 2
        native = np.where(sc & ~wo, 3, np.where(wo & ~sc, -3, 0)).astype(np.float32)
        scores.append(cv2.resize(native, size, interpolation=cv2.INTER_AREA))
        rows.append(dict(source_index=target, strong_screen_pixels=int((sc & ~wo).sum()),
                         strong_world_pixels=int((wo & ~sc).sum()), conflicting_pixels=int((sc & wo).sum())))
    return np.stack(scores), rows


def run(args):
    """Save full-frame and component-derived crop proposals plus witnessed maps."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    manifest = []
    frames, _ = load_frames(args.source, limit=args.stop, manifest=manifest)
    with np.load(args.analysis) as data:
        matrices = data['camera'][:len(frames)].copy()
        if tuple(data['shape'][1:]) != frames.shape[1:3]:
            raise ValueError('camera and native source geometry differ')
    previous = json.loads(args.prior.read_text())
    if previous['source_manifest'] != manifest:
        raise ValueError('prior source manifest differs from observed inputs')
    covered = cv2.imread(str(args.prior.parent / f'mask-source-{args.seed_index:05d}.png'), 0)
    if covered is None or covered.shape != frames.shape[1:3]:
        raise ValueError('prior native seed mask missing')
    scores, witness_rows = repeated_witness_scores(frames, matrices)
    score = scores[args.seed_index]
    exclusion = cv2.resize((covered > 0).astype(np.uint8), score.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT) > 0
    exclusion = cv2.dilate(exclusion.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    prompt_score = score.copy()
    prompt_score[exclusion] = 0
    points = _positive_points(prompt_score, args.max_prompts)
    native_points = _native_points(points, score.shape, frames.shape[1:3])
    connected = cv2.dilate((prompt_score >= 1).astype(np.uint8), np.ones((13, 13), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(connected, 8)
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / 'witness-evidence.npz', scores=scores, source_indices=np.arange(len(frames)),
                        camera=matrices)
    source = preview(frames[args.seed_index])
    cv2.imwrite(str(args.out / 'source.png'), source)
    import torch
    torch.set_num_threads(args.threads)
    predictor, context = _load_predictor(args.checkpoint, args.config, args.repo)
    report = dict(status='running', source_index=args.seed_index, source_window=list(range(len(frames))),
                  source_manifest=manifest, source_sha256=digest(args.source / manifest[args.seed_index]['name']),
                  prior_report=str(args.prior.resolve()), prior_report_sha256=digest(args.prior),
                  checkpoint_sha256=digest(args.checkpoint), witness_evidence=witness_rows,
                  evidence_sha256=digest(args.out / 'witness-evidence.npz'),
                  prompt_policy='uncovered repeated SCREEN witness components; no inspection coordinates',
                  crop_policy='component bounds from13x13 analysis dilation plus96 native padding',
                  points_xy=native_points.tolist(), proposals=[], source_pixels_modified=False, generated_rgb=False,
                  code_sha256=digest(Path(__file__)))
    started = time.perf_counter()

    def save_predictions(logits, quality, origin, point, bounds=None):
        for variant, (values, confidence) in enumerate(zip(logits, quality)):
            mask = np.zeros(frames.shape[1:3], bool)
            if bounds is None:
                mask[:] = values > 0
            else:
                x0, y0, x1, y1 = bounds
                mask[y0:y1, x0:x1] = values > 0
            index = len(report['proposals'])
            cv2.imwrite(str(args.out / f'proposal-{index:03d}.png'), mask.astype(np.uint8) * 255)
            row = dict(origin=origin, points_xy=[point.tolist()], point_labels=[1], crop_bounds=bounds,
                       variant=variant, predicted_quality=float(confidence),
                       stability=float((values > 1).sum() / max((values > -1).sum(), 1)), selected=False)
            report['proposals'].append(row)

    with context():
        predictor.set_image(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
        for point in native_points:
            logits, quality, _ = predictor.predict(point_coords=point[None], point_labels=np.ones(1, np.int32),
                                                   multimask_output=True, return_logits=True)
            save_predictions(logits, quality, 'uncovered_native_point', point)
        crops = []
        height, width = frames.shape[1:3]
        for small_point, point in zip(points, native_points):
            label = labels[int(round(small_point[1])), int(round(small_point[0]))]
            if label == 0 or label in crops:
                continue
            crops.append(int(label))
            x, y, w, h = stats[label, :4]
            sx, sy = width / score.shape[1], height / score.shape[0]
            bounds = [max(0, int(x * sx) - 96), max(0, int(y * sy) - 96),
                      min(width, int((x + w) * sx) + 96), min(height, int((y + h) * sy) + 96)]
            x0, y0, x1, y1 = bounds
            predictor.set_image(cv2.cvtColor(source[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            logits, quality, _ = predictor.predict(point_coords=(point - [x0, y0])[None],
                point_labels=np.ones(1, np.int32), multimask_output=True, return_logits=True)
            save_predictions(logits, quality, 'uncovered_component_native_crop', point, bounds)
            print(json.dumps(dict(component=int(label), bounds=bounds, proposals=len(report['proposals']),
                                  seconds=time.perf_counter() - started)), flush=True)
            if len(crops) >= args.max_crops:
                break
    report.update(status='complete', total_seconds=time.perf_counter() - started)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status='complete', proposals=len(report['proposals']), prompts=len(points))), flush=True)


def main():
    """Parse a source-only proposal expansion experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--seed-index', type=int, default=1)
    parser.add_argument('--stop', type=int, default=12)
    parser.add_argument('--max-prompts', type=int, default=24)
    parser.add_argument('--max-crops', type=int, default=12)
    parser.add_argument('--repo', type=Path, default=Path('work/models/sam2'))
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/sam2.1_hiera_large.pt'))
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
