#!/usr/bin/env python3
"""Track all automatically motion-selected source contours in one SAM 2 state."""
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
from cadence.segmentation import _evidence
from cadence.shot_masks import audit_shot_tracks, select_shot_proposals
from tools.layered import load_frames, preview


def digest(path):
    """Return a streamed SHA-256 for a source or model artifact."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_proposals(directories, source, manifest, seed_index, observed_count):
    """Read source-only automatic proposal caches and validate their provenance."""
    proposals, provenance = [], []
    for directory in directories:
        report_path = directory / 'report.json'
        report = json.loads(report_path.read_text())
        if report.get('source_index') != seed_index:
            raise ValueError('all caches must refer to the selected seed source')
        window = report.get('source_window', [])
        if not window or any(not 0 <= index < observed_count for index in window):
            raise ValueError('proposal context must be within the observed source window')
        path = source / manifest[seed_index]['name']
        source_hash = report.get('source_sha256')
        if source_hash is not None:
            if source_hash != digest(path):
                raise ValueError('proposal source hash differs from current source')
            source_check = 'native source file SHA-256'
        else:
            saved_source = cv2.imread(str(directory / 'source.png'), cv2.IMREAD_UNCHANGED)
            current_source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if saved_source is None or not np.array_equal(saved_source, preview(current_source.astype(np.float32) / 257)):
                raise ValueError('legacy proposal source pixels differ from current model input')
            source_check = 'legacy cache exact RGB8 model-input match; native source hash absent'
        family = 'raw' if (directory / 'raw-000.png').exists() else 'proposal'
        for index, metadata in enumerate(report['proposals']):
            path = directory / f'{family}-{index:03d}.png'
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f'missing proposal: {path}')
            mask = image[..., 1] > 0 if family == 'raw' else image > 0
            if mask.ndim == 3:
                if not np.array_equal(mask[..., 0], mask[..., 1]):
                    raise ValueError('cropped proposal channels must agree')
                mask = mask[..., 0]
            proposals.append((mask, dict(cache=str(directory.resolve()), cache_index=index,
                                         original_selection=metadata, mask_sha256=digest(path))))
        provenance.append(dict(path=str(report_path.resolve()), sha256=digest(report_path),
                               source_window=window, source_check=source_check,
                               checkpoint_sha256=report.get('checkpoint_sha256'),
                               legacy_missing_model_hash='checkpoint_sha256' not in report))
    return proposals, provenance


def run(args):
    """Produce native candidate masks, unresolved maps and complete provenance."""
    code_names = ('cadence/shot_masks.py', 'cadence/object_motion.py', 'cadence/semantic.py',
                  'probes/probe_shot_masks.py')
    start_hashes = {name:digest(ROOT / name) for name in code_names}
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    manifest = []
    frames, _ = load_frames(args.source, limit=args.stop, manifest=manifest)
    indices = np.arange(len(frames))
    with np.load(args.analysis) as data:
        matrices = data['camera'][:len(frames)].copy()
        if tuple(data['shape'][1:]) != frames.shape[1:3]:
            raise ValueError('native camera cache geometry differs from source')
    baseline_report = json.loads((args.analysis.parent / 'report.json').read_text())
    if baseline_report.get('source_manifest', [])[:len(frames)] != manifest:
        raise ValueError('camera cache source manifest differs from observed sources')
    size = (min(640, frames.shape[2]), round(frames.shape[1] * min(640, frames.shape[2]) / frames.shape[2]))
    scale = np.diag([size[0] / frames.shape[2], size[1] / frames.shape[1], 1])
    small = np.stack([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames])
    evidence_provenance = None
    if args.evidence is not None:
        evidence_report = json.loads((args.evidence.parent / 'report.json').read_text())
        if (evidence_report.get('source_manifest') != manifest
                or evidence_report.get('evidence_sha256') != digest(args.evidence)):
            raise ValueError('witness evidence provenance differs from observed source or artifact')
        with np.load(args.evidence) as data:
            if (not np.array_equal(data['camera'], matrices)
                    or not np.array_equal(data['source_indices'], indices)
                    or data['scores'].shape != (len(frames), size[1], size[0])):
                raise ValueError('witness evidence source, camera or geometry differs')
            scores = data['scores'].copy()
        if not np.isfinite(scores).all():
            raise ValueError('witness evidence must be finite')
        evidence_provenance = dict(path=str(args.evidence.resolve()), sha256=digest(args.evidence),
                                   report_sha256=digest(args.evidence.parent / 'report.json'))
    else:
        scores = [_evidence(small, scale @ matrices @ np.linalg.inv(scale), i, 3)[0]
                  for i in indices]
    proposals, provenance = load_proposals(args.proposals, args.source, manifest,
                                           args.seed_index, len(frames))
    selected, decisions = select_shot_proposals(frames, matrices, args.seed_index,
                                                proposals, scores[args.seed_index])
    args.out.mkdir(parents=True)
    report = dict(status='selected', source=str(args.source.resolve()), source_indices=indices.tolist(),
                  source_manifest=manifest, seed_source_index=args.seed_index,
                  proposal_provenance=provenance, selected_proposals=selected,
                  proposals=decisions, operation='replace-screen',
                  scope='whole-shot automatic contour candidate; unresolved motion remains explicit',
                  selection='observed pair SCREEN fit and signed motion support; no SAM stability veto',
                  classical_fallback=False, source_pixels_modified=False, generated_rgb=False,
                  checkpoint_sha256=digest(args.checkpoint), checkpoint=str(args.checkpoint.resolve()),
                  config=args.config, cpu_threads=args.threads, analysis_sha256=digest(args.analysis))
    report.update(code_sha256=start_hashes, code_sha256_capture='start_of_run',
                  witness_evidence_provenance=evidence_provenance)
    report_path = args.out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(selected=selected, total_proposals=len(proposals))), flush=True)
    if not selected:
        raise RuntimeError('no source-only proposal passed observed pair selection')
    cache = args.out / 'model-jpeg-inputs'
    cache.mkdir()
    for index, frame in enumerate(frames):
        path = cache / f'{index:05d}.jpg'
        Image.fromarray(cv2.cvtColor(preview(frame), cv2.COLOR_BGR2RGB)).save(path, quality=100, subsampling=0)
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    torch.set_num_threads(args.threads)
    predictor = build_sam2_video_predictor(args.config, str(args.checkpoint.resolve()),
                                         device='cpu', mode='eval', apply_postprocessing=False).float().eval()
    tracks = np.zeros((len(selected), len(frames), *frames.shape[1:3]), bool)
    visited = np.zeros(len(frames), bool)
    started = time.perf_counter()
    with torch.inference_mode():
        state = predictor.init_state(str(cache), offload_video_to_cpu=True, offload_state_to_cpu=True)
        for object_index, proposal_index in enumerate(selected):
            predictor.add_new_mask(state, frame_idx=args.seed_index, obj_id=object_index + 1,
                                   mask=proposals[proposal_index][0])
        for reverse, maximum in ((True, args.seed_index), (False, len(frames) - args.seed_index - 1)):
            for slot, object_ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=args.seed_index, max_frame_num_to_track=maximum, reverse=reverse):
                if object_ids != list(range(1, len(selected) + 1)):
                    raise RuntimeError('tracker object IDs changed unexpectedly')
                masks = logits[:, 0].detach().cpu().numpy() > 0
                if masks.shape != tracks[:, slot].shape:
                    raise RuntimeError('tracker native mask geometry differs')
                tracks[:, slot] = masks
                visited[slot] = True
                union = masks.any(axis=0)
                cv2.imwrite(str(args.out / f'mask-source-{slot:05d}.png'), union.astype(np.uint8) * 255)
                image = preview(frames[slot]).copy()
                contours, _ = cv2.findContours(union.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, (20, 235, 235), 1)
                cv2.imwrite(str(args.out / f'overlay-source-{slot:05d}.png'), image)
                print(json.dumps(dict(source_index=slot, objects=len(selected), pixels=int(union.sum()),
                                      elapsed_seconds=time.perf_counter() - started)), flush=True)
    if not visited.all():
        raise RuntimeError('tracking did not cover every observed source')
    candidate, supported, unknown, audit = audit_shot_tracks(frames, matrices, tracks, scores)
    np.savez_compressed(args.out / 'masks.npz', masks=candidate, source_indices=indices,
                        supported_masks=supported, unknown=unknown, camera=matrices)
    np.savez_compressed(args.out / 'object-tracks.npz', object_masks=np.moveaxis(tracks, 0, 1),
                        source_indices=indices, object_ids=np.arange(1, len(selected) + 1),
                        camera=matrices, proposal_indices=np.array(selected))
    end_hashes = {name:digest(ROOT / name) for name in code_names}
    report.update(status='complete_candidate_requires_review', audit=audit,
                  tracking_seconds=time.perf_counter() - started,
                  code_sha256_end=end_hashes, code_files_changed_during_run=start_hashes != end_hashes,
                  artifact_sha256={name:digest(args.out / name) for name in ('masks.npz', 'object-tracks.npz')},
                  repo_revision=subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                                               check=True, capture_output=True, text=True).stdout.strip())
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=report['status'], uncovered=audit['uncovered_strong_screen_pixels'])), flush=True)


def main():
    """Parse the bounded native experiment configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, help='provenance-checked repeated witness evidence archive')
    parser.add_argument('--proposals', type=Path, nargs='+', required=True)
    parser.add_argument('--seed-index', type=int, default=1)
    parser.add_argument('--stop', type=int, default=12)
    parser.add_argument('--repo', type=Path, default=Path('work/models/sam2'))
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/sam2.1_hiera_large.pt'))
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.stop < 2 or not 0 <= args.seed_index < args.stop or args.threads < 1:
        parser.error('invalid observed source count, seed index or thread count')
    run(args)


if __name__ == '__main__':
    main()
