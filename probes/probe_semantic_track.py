#!/usr/bin/env python3
"""Optional mask-only SAM 2 video tracking from one explicitly provenanced seed.

Only selected observed source PNGs enter the JPEG model-input cache. A stride of
two excludes odd source frames from both tracking and seed-context validation.
The tracker supplies object masks, never RGB or a screen/world motion decision.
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import estimate_camera
from cadence.io import frame_names, load16
from cadence.segmentation import _evidence
from cadence.semantic import classify_proposal


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def select_sources(count, start, stop, stride, seed_index, seed_context):
    """Select observed indices and reject seed context that uses withheld frames."""
    if stride < 1 or start < 0 or stop > count or stop <= start:
        raise ValueError('invalid source window or stride')
    observed = set(range(0, count, stride))
    if any(index not in observed for index in seed_context):
        raise ValueError('seed inference used a frame excluded by the observed-source stride')
    selected = [index for index in range(start, stop) if index in observed]
    if seed_index not in selected:
        raise ValueError('seed frame must be in the selected observed-source window')
    return selected


def validate_seed_provenance(report, provenance, proposal_index):
    """Validate selection claims without promoting a rejected diagnostic seed.

    Automatic and rejected-automatic modes both require a real proposal row.
    The latter requires rejection and preserves that decision in the output;
    it never pretends the seed passed contour or motion selection.
    """
    if provenance == 'manual_prompt_diagnostic':
        return None
    if provenance not in ('automatic_motion_selected', 'rejected_automatic_proposal_diagnostic'):
        raise ValueError('unknown seed provenance')
    proposals = report.get('proposals', [])
    if (not isinstance(proposal_index, int) or isinstance(proposal_index, bool)
            or not 0 <= proposal_index < len(proposals)
            or not isinstance(proposals[proposal_index], dict)):
        raise ValueError('seed proposal index must identify a real proposal in its report')
    decision = proposals[proposal_index]
    selected = proposal_index in report.get('selected_proposals', [])
    if provenance == 'automatic_motion_selected':
        if not selected or decision.get('selected') is not True:
            raise ValueError('proposal is not automatically selected in the seed report')
    elif selected or decision.get('selected') is not False:
        raise ValueError('rejected diagnostic provenance requires an unselected proposal')
    return decision


def run(args):
    names = frame_names(args.source)
    seed_report = json.loads(args.seed_report.read_text())
    context = seed_report.get('source_window', [args.seed_index])
    indices = select_sources(len(names), args.start, args.stop or len(names), args.stride,
                             args.seed_index, context)
    if seed_report.get('source_index', args.seed_index) != args.seed_index:
        raise ValueError('seed report identifies a different source frame')
    seed_decision = validate_seed_provenance(seed_report, args.seed_provenance, args.proposal_index)
    if (seed_report.get('source_sha256') is not None
            and seed_report['source_sha256'] != digest(args.source / names[args.seed_index])):
        raise ValueError('seed report source pixels differ from the selected observed source')
    seed = cv2.imread(str(args.seed_mask), cv2.IMREAD_UNCHANGED)
    if seed is None or seed.ndim != 2 or not np.isin(seed, (0, 1, 255)).all():
        raise ValueError('seed mask must be a binary grayscale PNG')
    seed = seed > 0
    if not seed.any():
        raise ValueError('seed mask is empty')
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / 'model-jpeg-inputs'
    cache.mkdir(exist_ok=True)
    if any(cache.iterdir()):
        raise ValueError('model input cache is not empty; use a new output directory')
    sources, analysis, manifest = [], [], []
    for slot, index in enumerate(indices):
        path = args.source / names[index]
        image16 = load16(str(path))
        if image16.shape[:2] != seed.shape:
            raise ValueError('native source geometry and seed mask differ')
        bgr = np.clip(np.rint(image16.astype(np.float32) / 257), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        jpg = cache / f'{slot:05d}.jpg'
        Image.fromarray(rgb).save(jpg, quality=100, subsampling=0)
        sources.append(bgr)
        width = min(640, bgr.shape[1])
        height = round(bgr.shape[0] * width / bgr.shape[1])
        analysis.append(cv2.resize(bgr.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA))
        manifest.append(dict(slot=slot, source_index=index, source_name=names[index],
                             source_sha256=digest(path), model_jpeg_sha256=digest(jpg)))
    analysis = np.stack(analysis)
    camera = estimate_camera(analysis, model='translation')
    scores = [_evidence(analysis, camera.matrices, i, 3)[0] for i in range(len(indices))]
    report = dict(status='prepared', source=str(args.source.resolve()), source_indices=indices,
                  seed_source_index=args.seed_index, seed_mask=str(args.seed_mask.resolve()),
                  seed_mask_sha256=digest(args.seed_mask), seed_report=str(args.seed_report.resolve()),
                  seed_report_sha256=digest(args.seed_report), seed_inference_context=context,
                  seed_provenance=args.seed_provenance, proposal_index=args.proposal_index,
                  seed_proposal_decision=seed_decision,
                  automatic_selection_passed=args.seed_provenance == 'automatic_motion_selected',
                  object_choice={
                      'automatic_motion_selected': 'explicit choice among accepted object proposals',
                      'manual_prompt_diagnostic': 'manual-prompt diagnostic seed',
                      'rejected_automatic_proposal_diagnostic':
                          'explicit unvalidated choice of an automatically generated rejected proposal',
                  }[args.seed_provenance],
                  model_input='native source uint16 rounded /257 to RGB uint8; JPEG quality100 4:4:4 cache only',
                  source_pixels_modified=False, generated_rgb=False,
                  scope='semantic object tracking only; per-frame motion classification is separate and heuristic',
                  config=args.config, checkpoint=str(args.checkpoint.resolve()),
                  checkpoint_sha256=digest(args.checkpoint), native_shape=list(seed.shape),
                  cpu_threads=args.threads, manifest=manifest,
                  diagnostic_camera=camera.to_dict())
    report_path = args.out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    if args.prepare_only:
        return report
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    torch.set_num_threads(args.threads)
    revision = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    started = time.perf_counter()
    predictor = build_sam2_video_predictor(args.config, str(args.checkpoint.resolve()),
                                          device='cpu', mode='eval', apply_postprocessing=False)
    predictor = predictor.float().eval()
    loaded = time.perf_counter()
    masks, logits, rows = {}, {}, {}
    seed_slot = indices.index(args.seed_index)
    with torch.inference_mode():
        state = predictor.init_state(str(cache), offload_video_to_cpu=True, offload_state_to_cpu=True)
        initialized = time.perf_counter()
        predictor.add_new_mask(state, frame_idx=seed_slot, obj_id=1, mask=seed)
        seeded = time.perf_counter()
        directions = [('backward', True, seed_slot), ('forward', False, len(indices) - seed_slot - 1)]
        for direction, reverse, maximum in directions:
            for slot, object_ids, output in predictor.propagate_in_video(
                    state, start_frame_idx=seed_slot, max_frame_num_to_track=maximum, reverse=reverse):
                if object_ids != [1] or output.shape[:2] != (1, 1):
                    raise RuntimeError('unexpected object tracking output shape')
                values = output[0, 0].detach().cpu().numpy()
                if values.shape != seed.shape or not np.isfinite(values).all():
                    raise RuntimeError('invalid native mask logits')
                mask = values > 0
                masks[slot], logits[slot] = mask, values.astype(np.float16)
                small = cv2.resize(mask.astype(np.float32), scores[slot].shape[::-1], interpolation=cv2.INTER_AREA)
                motion = classify_proposal(small, scores[slot])
                yy, xx = np.nonzero(mask)
                row = dict(slot=slot, source_index=indices[slot], direction='seed' if slot == seed_slot else direction,
                           pixels=int(mask.sum()), bounds=[int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
                           if len(xx) else None, motion_evidence=motion,
                           seed_iou=float((mask & seed).sum() / max((mask | seed).sum(), 1)) if slot == seed_slot else None,
                           elapsed_seconds=time.perf_counter() - seeded)
                rows[slot] = row
                cv2.imwrite(str(args.out / f'mask-source-{indices[slot]:05d}.png'), mask.astype(np.uint8) * 255)
                print(json.dumps({k: row[k] for k in ('source_index', 'direction', 'pixels', 'elapsed_seconds')}), flush=True)
    tracked = time.perf_counter()
    if len(masks) != len(indices):
        raise RuntimeError('propagation did not cover every selected source')
    ordered_masks = np.stack([masks[i] for i in range(len(indices))])
    for i in range(1, len(indices)):
        a, b = ordered_masks[i - 1], ordered_masks[i]
        rows[i]['previous_screen_coordinate_iou'] = float((a & b).sum() / max((a | b).sum(), 1))
    np.savez_compressed(args.out / 'tracking.npz', masks=ordered_masks,
                        logits=np.stack([logits[i] for i in range(len(indices))]),
                        source_indices=np.asarray(indices), supplied_seed=seed,
                        analysis_camera=camera.matrices)
    from tools.layered import encoder
    preview_width = min(640, seed.shape[1])
    preview_height = round(seed.shape[0] * preview_width / seed.shape[1])
    process = encoder(args.out / 'tracking-comparison.mp4', (2 * preview_width, preview_height + 28), 24 / args.stride)
    thumbnails = []
    try:
        for i, source in enumerate(sources):
            image = cv2.resize(source, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
            overlay = image.copy()
            mask = cv2.resize(ordered_masks[i].astype(np.uint8), (preview_width, preview_height), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (40, 230, 230), 2)
            canvas = np.full((preview_height + 28, 2 * preview_width, 3), 24, np.uint8)
            canvas[28:, :preview_width], canvas[28:, preview_width:] = image, overlay
            cv2.putText(canvas, f'observed source {indices[i]}', (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(canvas, rows[i]['motion_evidence']['reason'], (preview_width + 8, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (235, 235, 235), 1, cv2.LINE_AA)
            process.stdin.write(canvas.tobytes())
            if i in set(np.linspace(0, len(indices) - 1, min(8, len(indices)), dtype=int)):
                thumbnails.append(canvas)
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError('tracking comparison video encoding failed')
    cv2.imwrite(str(args.out / 'tracking-contact-sheet.jpg'), np.concatenate(thumbnails, axis=0))
    report.update(status='complete', torch_version=torch.__version__, repo_revision=revision,
                  postprocessing=False, device='cpu', model_dtype='float32', autocast=False,
                  frames=[rows[i] for i in range(len(indices))],
                  timings_seconds=dict(model_load=loaded - started, video_init=initialized - loaded,
                                       seed_encode=seeded - initialized, propagation=tracked - seeded))
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--start', type=int, default=80)
    parser.add_argument('--stop', type=int, default=100)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--seed-index', type=int, required=True)
    parser.add_argument('--seed-mask', type=Path, required=True)
    parser.add_argument('--seed-report', type=Path, required=True)
    parser.add_argument('--seed-provenance', choices=('automatic_motion_selected', 'manual_prompt_diagnostic',
                        'rejected_automatic_proposal_diagnostic'), required=True)
    parser.add_argument('--proposal-index', type=int)
    parser.add_argument('--repo', type=Path, default=Path('work/models/sam2'))
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/sam2.1_hiera_tiny.pt'))
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_t.yaml')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    result = run(args)
    print(json.dumps({k: result[k] for k in ('status', 'source_indices', 'seed_source_index', 'seed_provenance')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
