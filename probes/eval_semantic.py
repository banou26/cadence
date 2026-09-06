#!/usr/bin/env python3
"""Evaluate source-only SAM contours against the same classical renderer.

Real odd frames are withheld from camera, classical masks, SAM, and rendering.
Their local source-agreement scopes are diagnostics, not verified layer identity
or an artifact verdict. Synthetic scopes use independently known layer truth.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import estimate_camera
from cadence.layers import LayeredRenderer
from cadence.segmentation import segment_screen
from cadence.semantic import infer_screen_masks
from eval.bench_layered import camera_scores, mask_scores
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs, render_baseline, save_contact_sheet
from eval.real_layered import (_camera_only, _crop_bounds, _image_strip, _reference_camera,
                               connected_error_blobs, error_statistics, stable_regions)
from tools.layered import encoder, load_frames


def file_hash(path):
    """Hash a file without loading a model checkpoint into memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def provenance(args):
    """Capture model and imported code provenance before any arm executes."""
    files = ('cadence/camera.py', 'cadence/segmentation.py', 'cadence/layers.py',
             'cadence/matting.py', 'cadence/semantic.py', 'eval/layered_fixture.py',
             'eval/real_layered.py', 'eval/bench_layered.py', 'probes/eval_semantic.py')
    return dict(code_sha256={name: file_hash(ROOT / name) for name in files if (ROOT / name).is_file()},
                model=dict(checkpoint=str(args.checkpoint), sha256=file_hash(args.checkpoint),
                           config=args.config, config_sha256=file_hash(args.repo / 'sam2' / args.config),
                           repo=str(args.repo), max_prompts=args.max_prompts,
                           analysis_width=640, fallback='none', cpu_threads=args.threads),
                renderer_options=dict(classical=dict(donor_policy='mask-only', matte_radius=3),
                                      sam_large=dict(donor_policy=args.donor_policy, matte_radius=3)))


def source_models(source, args, out):
    """Build both arms from only the explicitly supplied source array.

    This boundary accepts neither hidden frames nor oracle masks/camera. Both
    arms use identical automatically estimated camera geometry and matte radius.
    Semantic inference has no motion-mask fallback. Optional evidence-based donor
    eligibility applies only to SAM; the classical control retains mask-only
    donors. This policy uses the same source-only callback and threshold as CLI.
    """
    started = time.perf_counter()
    source_digest = hashlib.sha256(source.tobytes()).hexdigest()
    camera = estimate_camera(source)
    print('Source-only camera complete %.1fs' % (time.perf_counter() - started), flush=True)
    classical, classical_rows = segment_screen(source, camera, max_width=source.shape[2])
    print('Classical source masks complete %.1fs' % (time.perf_counter() - started), flush=True)
    def progress(step, total):
        print('SAM source %d/%d (%.1fs)' % (step, total, time.perf_counter() - started), flush=True)
    donor_policy = getattr(args, 'donor_policy', 'mask-only')
    if donor_policy not in ('mask-only', 'evidence'):
        raise ValueError('donor policy must be mask-only or evidence')
    donor_world = np.zeros(source.shape[:3], bool) if donor_policy == 'evidence' else None
    evidence_seen = np.zeros(len(source), bool)
    def record_evidence(index, score):
        if donor_world is not None:
            donor_world[index] = cv2.resize((score <= -1).astype(np.uint8), source.shape[1:3][::-1],
                                            interpolation=cv2.INTER_NEAREST) > 0
            evidence_seen[index] = True
    semantic, semantic_rows = infer_screen_masks(
        source, camera, args.checkpoint, args.config, repo=args.repo,
        max_prompts=args.max_prompts, max_width=640, fallback='none', progress=progress,
        evidence_callback=record_evidence if donor_world is not None else None)
    if donor_world is not None and not evidence_seen.all():
        raise RuntimeError('semantic inference omitted source donor evidence')
    if hashlib.sha256(source.tobytes()).hexdigest() != source_digest:
        raise RuntimeError('a source-only model stage mutated its supplied source images')
    masks = dict(classical=classical, sam_large=semantic)
    rows = dict(classical=classical_rows, sam_large=semantic_rows)
    analysis = dict(camera=camera.matrices, classical_masks=np.packbits(classical, axis=-1),
                    sam_masks=np.packbits(semantic, axis=-1), mask_shape=classical.shape)
    if donor_world is not None:
        analysis['sam_donor_world'] = np.packbits(donor_world, axis=-1)
    np.savez_compressed(Path(out) / 'source-analysis.npz', **analysis)
    input_checks = dict(source_shape=list(source.shape), source_sha256=source_digest,
                        camera_input_sha256=source_digest, classical_input_sha256=source_digest,
                        semantic_input_sha256=source_digest, source_unchanged_after_models=True,
                        sam_donor_policy=donor_policy,
                        donor_evidence_frames=int(evidence_seen.sum()),
                        donor_eligible_fraction=float(donor_world.mean()) if donor_world is not None else None)
    (Path(out) / 'segmentation.json').write_text(json.dumps(dict(input_checks=input_checks, arms=rows),
                                                          indent=2, allow_nan=False) + '\n')
    renderers = {name: LayeredRenderer(source, camera, support,
                                      donor_world_masks=donor_world if name == 'sam_large' else None)
                 for name, support in masks.items()}
    return camera, masks, renderers, rows


def source_identity(renderers, source):
    """Check every known timestamp independently for exact source reconstruction."""
    result = {}
    for name, renderer in renderers.items():
        maximum, identical = 0.0, True
        for index, expected in enumerate(source):
            actual = renderer.render(float(index))
            maximum = max(maximum, float(np.abs(actual - expected).max()))
            identical &= np.array_equal(actual, expected)
        result[name] = dict(timestamps_checked=len(source), max_error=maximum, bit_identical=bool(identical))
    return result


def score_row(index, truth, variants, regions):
    """Apply existing strict metrics without any output-dependent exclusions."""
    row = dict(index=int(index), arms={})
    for name, prediction in variants.items():
        error = np.abs(prediction - truth).mean(axis=2)
        row['arms'][name] = {scope: error_statistics(error, mask) for scope, mask in regions.items()}
        row.setdefault('blobs', {})[name] = {
            scope: connected_error_blobs(error, mask) for scope, mask in regions.items()
            if scope in ('source_confirmed', 'stable_world', 'stable_screen', 'boundary', 'foreground')}
    if 'classical' in variants and 'sam_large' in variants:
        before = np.abs(variants['classical'] - truth).mean(axis=2)
        after = np.abs(variants['sam_large'] - truth).mean(axis=2)
        row['tail_changes_vs_classical'] = {}
        for scope, mask in regions.items():
            row['tail_changes_vs_classical'][scope] = {
                'over_%d' % threshold: dict(
                    new_pixels=int((mask & (after > threshold) & (before <= threshold)).sum()),
                    removed_pixels=int((mask & (before > threshold) & (after <= threshold)).sum()))
                for threshold in (3, 10, 25)}
    return row


def tail_changes(rows):
    """Pool newly introduced and removed tail pixels within unchanged scopes."""
    result = {}
    for scope in rows[0]['tail_changes_vs_classical']:
        result[scope] = {}
        for threshold in (3, 10, 25):
            key = 'over_%d' % threshold
            result[scope][key] = {kind: sum(row['tail_changes_vs_classical'][scope][key][kind] for row in rows)
                                  for kind in ('new_pixels', 'removed_pixels')}
    return result


def fixture_rows(fixture, variants):
    """Score all fractional frames with visible, known synthetic layer scopes.

    Unlike the existing independent MAE summaries, strict tails also retain the
    outer four image pixels. World interiors explicitly exclude screen occlusion.
    """
    rows = []
    for index, timestamp in enumerate(fixture.output_times):
        if abs(timestamp - round(timestamp)) < 1e-8:
            continue
        truth = fixture.render(timestamp)
        regions = dict(raw_full_frame=np.ones((fixture.height, fixture.width), bool),
                       background=truth.background_mask, foreground=truth.foreground_mask,
                       boundary=truth.boundary_mask, pose_change=truth.pose_change_mask,
                       world_foreground=(truth.world_alpha > .999) & (truth.screen_alpha < .001),
                       screen_foreground=truth.screen_alpha > .999)
        rows.append(score_row(index, truth.image.astype(np.float32) / 257,
                              {name: frames[index] for name, frames in variants.items()}, regions))
    return rows


def aggregate(rows):
    """Pool all pixels and retain strict worst-frame tails for each fixed scope."""
    result = {}
    for name in rows[0]['arms']:
        result[name] = {}
        for scope in rows[0]['arms'][name]:
            values = [dict(index=row['index'], **row['arms'][name][scope]) for row in rows]
            count = sum(row['pixels'] for row in values)
            stats = dict(pixels=count, mae=sum(row['error_sum'] for row in values) / count if count else None,
                         maximum_pixel_mae=max((row['maximum_pixel_mae'] or 0) for row in values) if count else None)
            for threshold in (3, 10, 25):
                over = sum(row['over_%d_pixels' % threshold] for row in values)
                stats['over_%d_pixels' % threshold] = over
                stats['over_%d_fraction' % threshold] = over / count if count else None
            stats['worst_frames'] = sorted(values, key=lambda row:
                (row['over_10_pixels'], row['over_3_pixels'], row['maximum_pixel_mae'] or 0), reverse=True)[:5]
            result[name][scope] = stats
    return result


def save_report(out, report):
    """Persist an auditable JSON report and print the main comparisons."""
    (Path(out) / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for name, scopes in report['strict_arms'].items():
        keys = [key for key in ('raw_full_frame', 'boundary', 'stable_world_only', 'stable_screen_only')
                if key in scopes and scopes[key]['mae'] is not None]
        print('%s: %s' % (name, '; '.join('%s MAE %.4f >10 %.4f%%' %
              (key, scopes[key]['mae'], 100 * scopes[key]['over_10_fraction']) for key in keys)), flush=True)


def run_fixture(args, initial_provenance):
    """Run classical, SAM, and ordinary baselines on independent known truth."""
    for seed in args.seeds:
        started = time.perf_counter()
        out = args.out / ('fixture-seed%d' % seed)
        out.mkdir(parents=True, exist_ok=True)
        fixture = LayeredFixture(FixtureConfig(nframes=args.nframes, seed=seed, noise_sigma=0))
        source = fixture.source_frames.astype(np.float32) / 257
        camera, masks, renderers, segmentation = source_models(source, args, out)
        identity = source_identity(renderers, source)
        variants = {mode: render_baseline(fixture, mode=mode).astype(np.float32) / 257
                    for mode in ('hold', 'crossfade', 'flow')}
        for name, renderer in renderers.items():
            variants[name] = np.stack([renderer.render(float(t)) for t in fixture.output_times])
        rows = fixture_rows(fixture, variants)
        expected = np.stack([fixture.render(t).screen_alpha > .5 for t in fixture.source_times])
        report = dict(**initial_provenance, protocol='analytic synthetic fractional-time truth; source-only automatic arms',
                      config=asdict(fixture.config), rows=rows, strict_arms=aggregate(rows),
                      strict_tail_changes_vs_classical=tail_changes(rows),
                      source_reconstruction=identity, camera=camera_scores(fixture, camera),
                      mask_scores={name: mask_scores(mask, expected) for name, mask in masks.items()},
                      source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                      independent_scores={name: evaluate_outputs(fixture, frames) for name, frames in variants.items()},
                      layer_diagnostics={name: renderer.diagnostics for name, renderer in renderers.items()},
                      seconds=time.perf_counter() - started)
        np.savez_compressed(out / 'outputs.npz', output_times=fixture.output_times, **variants)
        save_contact_sheet(out / 'comparison.jpg', fixture, dict(truth=fixture.ground_truth(), **variants))
        save_report(out, report)


def run_real(args, initial_provenance):
    """Reconstruct omitted real odd images from even source images only."""
    started = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    frames, scale = load_frames(args.shot, args.width, args.limit)
    if len(frames) < 3:
        raise ValueError('at least three photographed frames are required')
    source = frames[::2].copy()
    kept = np.arange(0, len(frames), 2)
    held = np.arange(1, kept[-1], 2)
    camera, masks, renderers, segmentation = source_models(source, args, out)
    identity = source_identity(renderers, source)
    reference, reference_info = _reference_camera(frames, scale, args.reference_motion, None)
    report = dict(**initial_provenance, protocol='real photographed odd instants; even-only automatic arms',
                  shot=str(args.shot), size=list(frames.shape[1:3][::-1]),
                  kept_source_indices=kept.tolist(), held_out_source_indices=held.tolist(),
                  unscored_trailing_source_indices=list(range(int(kept[-1]) + 1, len(frames))),
                  source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                  source_reconstruction=identity, reference_camera=reference_info,
                  algorithm_camera=camera.to_dict(), rows=[],
                  limitations=[
                      'Omitted redraw timing cannot be inferred exactly from even inputs.',
                      'Source-agreement scopes do not prove layer identity or occlusion timing.',
                      'Legitimate held drawings can disagree inside these scopes after a withheld redraw.',
                      'No masks or predictions select validity; raw errors and unresolved pixels remain reported.',
                      'This is 12-to-24 fps reconstruction, not real 60 fps ground truth.',
                      'Encoded comparison video is lossy; native 16-bit PNG outputs preserve inspection values.'])
    for name in ('truth', 'classical', 'sam_large'):
        (out / name).mkdir(exist_ok=True)
    h, w = frames.shape[1:3]
    comparison = encoder(out / 'comparison.mp4', (min(w, 640) * 3,
                         int(round(h * min(w, 640) / w)) // 2 * 2 + 32), '12000/1001')
    worst = []
    try:
        for index in held:
            timestamp = index / 2
            variants = dict(source_hold=source[index // 2], camera_only=_camera_only(source[index // 2], camera, timestamp))
            variants.update({name: renderer.render(timestamp) for name, renderer in renderers.items()})
            truth = frames[index]
            regions = stable_regions(truth, frames[index - 1], frames[index + 1], reference.matrices[index],
                                     reference.matrices[index - 1], reference.matrices[index + 1])
            report['rows'].append(score_row(index, truth, variants, regions))
            for name, frame in dict(truth=truth, classical=variants['classical'], sam_large=variants['sam_large']).items():
                pixels = np.clip(np.rint(frame * 257), 0, 65535).astype(np.uint16)
                cv2.imwrite(str(out / name / ('%05d.png' % index)), pixels)
            comparison.stdin.write(_image_strip([truth, variants['classical'], variants['sam_large']],
                                    ['Withheld truth', 'Classical even-only', 'SAM large even-only']).tobytes())
            error = np.abs(variants['sam_large'] - truth).mean(axis=2)
            baseline = np.abs(variants['classical'] - truth).mean(axis=2)
            difference = error - baseline
            worst.append((float(np.maximum(difference, 0).sum()), int(index)))
            for renderer in renderers.values():
                renderer.release_before(index // 2)
            if index % 10 == 1 or index == held[-1]:
                print('Held-out f%d classical %.4f / SAM %.4f (%.1fs)' %
                      (index, baseline.mean(), error.mean(), time.perf_counter() - started), flush=True)
    finally:
        comparison.stdin.close()
        code = comparison.wait()
    if code:
        raise RuntimeError('comparison video encoding failed')
    report['strict_arms'] = aggregate(report['rows'])
    report['layer_diagnostics'] = {name: renderer.diagnostics for name, renderer in renderers.items()}
    report['strict_tail_changes_vs_classical'] = tail_changes(report['rows'])
    report['seconds'] = time.perf_counter() - started
    report['worst_regression_frames'] = [index for _, index in sorted(worst, reverse=True)[:6]]
    for index in report['worst_regression_frames']:
        truth = frames[index]
        classical = cv2.imread(str(out / 'classical' / ('%05d.png' % index)), cv2.IMREAD_UNCHANGED).astype(np.float32) / 257
        semantic = cv2.imread(str(out / 'sam_large' / ('%05d.png' % index)), cv2.IMREAD_UNCHANGED).astype(np.float32) / 257
        regression = np.maximum(np.abs(semantic - truth).mean(axis=2) - np.abs(classical - truth).mean(axis=2), 0)
        x, y, cw, ch = _crop_bounds(regression, np.ones(regression.shape, bool))
        heat = np.repeat((regression * 5)[:, :, None], 3, axis=2)
        crop = _image_strip([frame[y:y + ch, x:x + cw] for frame in (truth, classical, semantic, heat)],
                            ['Truth f%d' % index, 'Classical', 'SAM large', 'Extra error x5'])
        cv2.imwrite(str(out / ('regression-crop-%05d.png' % index)), crop)
    blob_rows = sorted(report['rows'], key=lambda row:
                       row['blobs']['sam_large']['source_confirmed']['over_10']['largest_blob_pixels'], reverse=True)[:6]
    for row in blob_rows:
        blob = row['blobs']['sam_large']['source_confirmed']['over_10']
        if not blob['largest_blob_pixels']:
            continue
        index = row['index']
        x, y, cw, ch = blob['largest_blob_bounds']
        x0, y0, x1, y1 = max(x - 16, 0), max(y - 16, 0), min(x + cw + 16, w), min(y + ch + 16, h)
        truth = frames[index]
        classical = cv2.imread(str(out / 'classical' / ('%05d.png' % index)), cv2.IMREAD_UNCHANGED).astype(np.float32) / 257
        semantic = cv2.imread(str(out / 'sam_large' / ('%05d.png' % index)), cv2.IMREAD_UNCHANGED).astype(np.float32) / 257
        regions = stable_regions(truth, frames[index - 1], frames[index + 1], reference.matrices[index],
                                 reference.matrices[index - 1], reference.matrices[index + 1])
        error = np.abs(semantic - truth).mean(axis=2) * regions['source_confirmed']
        heat = np.repeat((error * 5)[:, :, None], 3, axis=2)
        crop = _image_strip([frame[y0:y1, x0:x1] for frame in (truth, classical, semantic, heat)],
                            ['Truth f%d' % index, 'Classical', 'SAM large', 'Local agreement error'])
        cv2.imwrite(str(out / ('agreement-blob-%05d.png' % index)), crop)
    np.savez_compressed(out / 'metric-reference.npz', camera=reference.matrices)
    save_report(out, report)


def main():
    """Run a reproducible native semantic evaluation without changing defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fixture', 'real'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=Path('work/models/sam2.1_hiera_large.pt'))
    parser.add_argument('--config', default='configs/sam2.1/sam2.1_hiera_l.yaml')
    parser.add_argument('--repo', type=Path, default=Path('work/models/sam2'))
    parser.add_argument('--max-prompts', type=int, default=24)
    parser.add_argument('--donor-policy', choices=('mask-only', 'evidence'), default='mask-only',
                        help='SAM donor eligibility; mask-only preserves the original experiment')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17, 73])
    parser.add_argument('--nframes', type=int, default=18)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--reference-motion', type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.width < 32 or args.limit < 0 or args.max_prompts < 1:
        parser.error('invalid CPU, width, limit, or prompt configuration')
    cv2.setNumThreads(args.threads)
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    initial_provenance = provenance(args)
    if args.mode == 'fixture':
        run_fixture(args, initial_provenance)
    else:
        run_real(args, initial_provenance)


if __name__ == '__main__':
    main()
