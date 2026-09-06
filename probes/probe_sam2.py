#!/usr/bin/env python3
"""Optional CPU-only SAM 2 image-mask probe, never an RGB renderer.

Example with a local official checkout and checkpoint:
    ./py probes/probe_sam2.py work/shots/street-busy --frame-index 92 \
        --repo work/models/sam2 --checkpoint work/models/sam2.1_hiera_tiny.pt \
        --positive 1530,630 --negative 1330,540 --negative 1790,370 \
        --out work/sam2/street92

Explicit points use native source-image XY pixels. Alternatively, --motion-seeds
accepts an NPZ with equally sized 2D boolean arrays `positive` and `negative`:
confirmed screen/world evidence, not a mask and its complement. Their pixel
centers are scaled to native dimensions before prompting. Every mask proposal
is saved; predicted quality is not proof of correct motion or drawing identity.

Official API checked against https://github.com/facebookresearch/sam2 on
2026-09-05. SAM 2.1 tiny uses configs/sam2.1/sam2.1_hiera_t.yaml and the checkpoint
https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt.
This script never installs packages or downloads model weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.io import frame_names, load16


def _point(value):
    try:
        point = tuple(float(part) for part in value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('point must be X,Y') from error
    if len(point) != 2 or not np.isfinite(point).all():
        raise argparse.ArgumentTypeError('point must contain two finite XY coordinates')
    return point


def sample_seed_mask(mask, image_shape, count, spacing):
    """Choose separated interior seed pixels and return native-image XY centers.

    Selection is deterministic and does not label unobserved pixels. Native
    spacing is respected even when seed and image aspect ratios differ.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.isin(mask, (0, 1)).all():
        raise ValueError('seed mask must be a nonempty 2D binary array')
    if count < 0 or spacing <= 0:
        raise ValueError('seed count must be nonnegative and spacing positive')
    height, width = image_shape[:2]
    sy, sx = height / mask.shape[0], width / mask.shape[1]
    distance = distance_transform_edt(np.pad(mask.astype(bool), 1), sampling=(sy, sx))[1:-1, 1:-1]
    yy, xx = np.indices(mask.shape)
    result = []
    for _ in range(count):
        y, x = np.unravel_index(np.argmax(distance), distance.shape)
        if distance[y, x] <= 0:
            break
        result.append(((x + .5) * sx - .5, (y + .5) * sy - .5))
        distance[((xx - x) * sx) ** 2 + ((yy - y) * sy) ** 2 < spacing ** 2] = 0
    return np.asarray(result, dtype=np.float32).reshape(-1, 2)


def collect_points(positive, negative, shape, seeds=None, count=8, spacing=48):
    """Combine native-coordinate prompts with optional independent motion seeds.

    Reject overlapping seed evidence and out-of-image coordinates. Neither the
    model nor this helper can infer hold space merely from semantic foreground.
    """
    groups = [list(positive), list(negative)]
    seed_shape = None
    if seeds is not None:
        with np.load(seeds, allow_pickle=False) as data:
            foreground, background = data['positive'], data['negative']
        if foreground.shape != background.shape:
            raise ValueError('positive and negative seed maps must have the same shape')
        if np.any(foreground.astype(bool) & background.astype(bool)):
            raise ValueError('positive and negative seed maps overlap')
        seed_shape = list(foreground.shape)
        for group, mask in zip(groups, (foreground, background)):
            group.extend(sample_seed_mask(mask, shape, count, spacing).tolist())
    coords = np.asarray(groups[0] + groups[1], dtype=np.float32).reshape(-1, 2)
    labels = np.array([1] * len(groups[0]) + [0] * len(groups[1]), dtype=np.int32)
    if not len(groups[0]):
        raise ValueError('at least one positive point or nonempty positive seed map is required')
    if (not np.isfinite(coords).all() or (coords < 0).any()
            or (coords[:, 0] >= shape[1]).any() or (coords[:, 1] >= shape[0]).any()):
        raise ValueError('points must lie inside the native source image')
    for point in coords[labels == 1]:
        if np.any(np.all(coords[labels == 0] == point, axis=1)):
            raise ValueError('a point cannot have both positive and negative labels')
    return coords, labels, seed_shape


def _write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError('cannot write ' + str(path))


def _annotate(image, coords, labels, mask=None):
    overlay = image.copy()
    if mask is not None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (40, 230, 230), 2)
    for point, label in zip(coords, labels):
        xy = tuple(np.rint(point).astype(int))
        cv2.circle(overlay, xy, 7, (0, 0, 0), 3)
        cv2.drawMarker(overlay, xy, (60, 230, 60) if label else (60, 60, 250),
                       cv2.MARKER_CROSS if label else cv2.MARKER_TILTED_CROSS, 11, 2)
    return overlay


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(args):
    """Run local float32 CPU inference and save original-size mask proposals.

    The sole quantization is a documented 16-bit to 8-bit model input conversion.
    Output PNG overlays are diagnostics, never source replacements. Prepare-only
    verifies frame selection and points without importing optional ML packages.
    """
    source = args.source.resolve()
    if source.is_dir():
        names = frame_names(source)
        if not 0 <= args.frame_index < len(names):
            raise ValueError('frame index is outside sorted source frame_names')
        source = source / names[args.frame_index]
    elif args.frame_index != 0:
        raise ValueError('--frame-index applies only to a source directory')
    image16 = load16(str(source))
    bgr = np.rint(image16.astype(np.float32) / 257).astype(np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    coords, labels, seed_shape = collect_points(args.positive, args.negative, rgb.shape,
                                               args.motion_seeds, args.seed_count, args.seed_spacing)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(status='prepared', source=str(source), source_shape=list(image16.shape),
                  source_dtype=str(image16.dtype), source_sha256=_sha256(source),
                  model_input='RGB uint8, rounded source_uint16 / 257; native geometry',
                  device='cpu', model_dtype='float32', autocast=False,
                  points_xy=coords.tolist(), point_labels=labels.tolist(), seed_shape=seed_shape,
                  config=args.config, multimask_output=not args.single_mask,
                  scope='mask proposals only; model scores are not calibrated motion confidence')
    report_path = args.out / 'report.json'
    _write_png(args.out / 'prompts.png', _annotate(bgr, coords, labels))
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    if args.prepare_only:
        return report
    if args.checkpoint is None or not args.checkpoint.is_file():
        raise ValueError('supply an existing local --checkpoint; this probe does not download weights')
    if args.repo is not None:
        repo = args.repo.resolve()
        if not (repo / 'sam2' / 'build_sam.py').is_file():
            raise ValueError('--repo must name the official checkout root containing sam2/build_sam.py')
        sys.path.insert(0, str(repo))
        report['repo'] = str(repo)
        revision = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                  capture_output=True, text=True, check=False)
        report['repo_revision'] = revision.stdout.strip() if revision.returncode == 0 else None
    try:
        import torch
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as error:
        raise RuntimeError('optional SAM 2 environment is unavailable: ' + str(error)) from error
    torch.set_num_threads(args.threads)
    report.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=_sha256(args.checkpoint),
                  torch_version=torch.__version__, sam2_module=str(sam2.__file__),
                  cpu_threads=torch.get_num_threads())
    started = time.perf_counter()
    model = build_sam2(args.config, str(args.checkpoint.resolve()), device='cpu', mode='eval')
    model = model.float().eval()
    predictor = SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
    loaded = time.perf_counter()
    # Native XY coordinates are normalized exactly once by the official predictor.
    with torch.inference_mode():
        predictor.set_image(rgb)
        encoded = time.perf_counter()
        logits, scores, low_res = predictor.predict(point_coords=coords, point_labels=labels,
                                                    multimask_output=not args.single_mask,
                                                    normalize_coords=True, return_logits=True)
    predicted = time.perf_counter()
    if logits.ndim != 3 or logits.shape[1:] != rgb.shape[:2]:
        raise RuntimeError('SAM 2 returned unexpected mask dimensions: ' + str(logits.shape))
    if not all(np.isfinite(value).all() for value in (logits, scores, low_res)):
        raise RuntimeError('SAM 2 returned non-finite predictions')
    masks = logits > predictor.mask_threshold
    np.savez_compressed(args.out / 'predictions.npz', masks=masks, logits=logits,
                        quality_scores=scores, low_res_logits=low_res, points_xy=coords,
                        point_labels=labels, source_shape=np.array(rgb.shape))
    proposals = []
    points = np.floor(coords + .5).astype(int)
    points[:, 0] = np.clip(points[:, 0], 0, rgb.shape[1] - 1)
    points[:, 1] = np.clip(points[:, 1], 0, rgb.shape[0] - 1)
    for index, (mask, score) in enumerate(zip(masks, scores)):
        name = f'mask-{index:02d}'
        _write_png(args.out / (name + '.png'), mask.astype(np.uint8) * 255)
        _write_png(args.out / (name + '-overlay.png'), _annotate(bgr, coords, labels, mask))
        at_points = mask[points[:, 1], points[:, 0]]
        proposals.append(dict(index=index, predicted_quality=float(score), pixels=int(mask.sum()),
                              positive_points_included=int(at_points[labels == 1].sum()),
                              negative_points_included=int(at_points[labels == 0].sum())))
    report.update(status='complete', proposals=proposals,
                  best_quality_index=int(np.argmax(scores)),
                  timings_seconds=dict(model_load=loaded - started, image_encode=encoded - loaded,
                                       mask_decode=predicted - encoded))
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    """Parse the standalone mask-probe CLI; never alter production configuration."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='16-bit source PNG or shot directory')
    parser.add_argument('--frame-index', type=int, default=0, help='zero-based sorted frame_names index')
    parser.add_argument('--repo', type=Path, help='local official SAM 2 checkout root')
    parser.add_argument('--checkpoint', type=Path, help='existing local official checkpoint')
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_t.yaml')
    parser.add_argument('--positive', type=_point, action='append', default=[], metavar='X,Y')
    parser.add_argument('--negative', type=_point, action='append', default=[], metavar='X,Y')
    parser.add_argument('--motion-seeds', type=Path, help='NPZ with binary positive and negative evidence maps')
    parser.add_argument('--seed-count', type=int, default=8, help='maximum points per motion-evidence polarity')
    parser.add_argument('--seed-spacing', type=float, default=48, help='minimum native-pixel automatic seed spacing')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--single-mask', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or args.seed_count < 0 or args.seed_spacing <= 0:
        parser.error('threads and seed-spacing must be positive; seed-count must be nonnegative')
    result = run(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
