#!/usr/bin/env python3
"""Review observed-only border continuation without changing the native control."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.exposure_border import ObservedBorderExtension
from cadence.io import load16
from probes.render_exposure_control import exposure_schedule, relative_transform, render_exposure, start_encoder, verify_video
from tools.layered import finish_encoders
from tools.playback import decode_benchmark


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def comparison(first, second, index, stats):
    width = min(960, first.shape[1])
    height = round(first.shape[0] * width / first.shape[1])
    height += height % 2
    canvas = np.zeros((height + 64, width * 2, 3), np.uint8)
    for column, (image, title) in enumerate(((first, 'Original camera-only control'),
                                            (second, 'Observed border continuation | conditional'))):
        canvas[64:, column * width:(column + 1) * width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, title, (column * width + 10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (240, 240, 240), 1, cv2.LINE_AA)
    text = 'Output %d | observed fill %d | unresolved %d | retained pixels unchanged' % (
        index, stats['filled_pixels'], stats['unresolved_pixels'])
    cv2.putText(canvas, text, (10, 51), cv2.FONT_HERSHEY_SIMPLEX, .49, (215, 215, 215), 1, cv2.LINE_AA)
    return canvas


def run(args):
    if args.out.exists():
        raise ValueError('choose a new output directory')
    cv2.setNumThreads(4)
    baseline_bytes = (args.baseline / 'report.json').read_bytes()
    baseline = json.loads(baseline_bytes)
    if baseline['status'] != 'complete':
        raise ValueError('baseline native control must be complete')
    for name, expected in baseline['code_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('current native control producer differs from baseline: ' + name)
    producers = dict(baseline['code_sha256'])
    for name in ('cadence/exposure_border.py', 'probes/render_exposure_border.py', 'eval/test_exposure_border.py'):
        producers[name] = digest(ROOT / name)
    camera = CameraPath.from_matrices(baseline['camera']['matrices'])
    frames = []
    for index, item in enumerate(baseline['source_manifest']):
        frame = load16(str(Path(baseline['source']) / item['name']))
        if (hashlib.sha256(frame.tobytes()).hexdigest() != item['pixel_sha256']
                or list(frame.shape) != item['shape'] or str(frame.dtype) != item['dtype']):
            raise ValueError('native decoded source differs from baseline: ' + item['name'])
        frames.append(frame)
        if index % 20 == 0:
            print(json.dumps(dict(stage='loaded', source=index)), flush=True)
    helper = ObservedBorderExtension(frames, camera, radius=args.radius, min_donors=args.min_donors)
    source_fps, fps = Fraction(baseline['source_fps']), Fraction(baseline['output_fps'])
    schedule = exposure_schedule(len(frames), source_fps, fps)
    if len(schedule) != baseline['output_frames']:
        raise ValueError('output timing differs from baseline')
    args.out.mkdir(parents=True)
    (args.out / 'producer').mkdir()
    for name in producers:
        target = args.out / 'producer' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    (args.out / 'baseline-report.json').write_bytes(baseline_bytes)
    (args.out / 'maps').mkdir()
    report = dict(status='running', scope='conditional observed temporal continuation at missing border only',
                  artifact_free_target_met=False, baseline=str(args.baseline.resolve()),
                  baseline_report_sha256=hashlib.sha256(baseline_bytes).hexdigest(),
                  source_fps=str(source_fps), output_fps=str(fps), output_frames=len(schedule),
                  source_manifest=baseline['source_manifest'], camera=baseline['camera'],
                  cropped=False, edge_replicated=False, inpainted=False, temporal_rgb_blended=False,
                  retained_pixels_changed=0, unobserved_drawing_identity_proven=False,
                  parameters=dict(radius=args.radius, min_donors=args.min_donors, donor_spacing=2,
                                  color_tolerance=4.5, detail_tolerance=12, anchor_width=8),
                  code_sha256=producers, frame_ledger=[], exports={})
    path = args.out / 'report.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    processes, commands = [], {}
    base_hash, candidate_hash = hashlib.sha256(), hashlib.sha256()
    h, w = frames[0].shape[:2]
    preview_width = min(960, w)
    preview_height = round(h * preview_width / w)
    preview_height += preview_height % 2
    started = time.monotonic()
    try:
        candidate, commands['candidate-rgb8.mp4'] = start_encoder(args.out / 'candidate-rgb8.mp4', (w, h), fps, rgb=True)
        processes.append(candidate)
        panel, commands['comparison.mp4'] = start_encoder(args.out / 'comparison.mp4',
                                                         (preview_width * 2, preview_height + 64), fps, rgb=False)
        processes.append(panel)
        for index, timestamp in enumerate(schedule):
            donor, transform = relative_transform(camera, timestamp)
            base, valid = render_exposure(frames[donor], transform)
            result = helper.render(timestamp, base, valid)
            if not np.array_equal(result.image[valid], base[valid]) or (result.filled & valid).any():
                raise ValueError('border extension altered existing source pixels')
            if not np.array_equal(result.image[~valid & ~result.filled], base[~valid & ~result.filled]):
                raise ValueError('unsupported output pixels were modified')
            base_hash.update(base.tobytes())
            payload = result.image.tobytes()
            candidate_hash.update(payload)
            candidate.stdin.write(payload)
            panel.stdin.write(comparison(base, result.image, index, result.diagnostics).tobytes())
            maps = args.out / 'maps' / f'frame-{index:05d}.npz'
            np.savez_compressed(maps, donors=result.donors, filled=np.packbits(result.filled, axis=-1),
                                originally_valid=np.packbits(valid, axis=-1), shape=np.array(valid.shape))
            row = dict(output=index, source_time=str(timestamp), **result.diagnostics, maps_sha256=digest(maps))
            report['frame_ledger'].append(row)
            if index in (1, 2, 25, 75, 150, 225, 270):
                cv2.imwrite(str(args.out / f'candidate-{index:05d}.png'), result.image)
                cv2.imwrite(str(args.out / f'border-{index:05d}.png'),
                            np.hstack([base[:, -160:], result.image[:, -160:]]))
            if index % 10 == 0:
                print(json.dumps(dict(output=index, filled=row['filled_pixels'], unresolved=row['unresolved_pixels'],
                                      seconds=time.monotonic() - started)), flush=True)
                path.write_text(json.dumps(report, indent=2) + '\n')
    finally:
        finish_encoders(processes)
    if base_hash.hexdigest() != baseline['exports']['candidate-rgb8.mp4']['decoded_pixel_sha256']:
        raise ValueError('regenerated original control differs from its recorded playback pixels')
    report['exports']['candidate-rgb8.mp4'] = verify_video(args.out / 'candidate-rgb8.mp4', fps, len(schedule), candidate_hash.hexdigest())
    report['exports']['comparison.mp4'] = verify_video(args.out / 'comparison.mp4', fps, len(schedule))
    report['decode_benchmark'] = decode_benchmark(args.out / 'candidate-rgb8.mp4', frames=len(schedule))
    report['encoder_commands'] = commands
    report['regenerated_baseline_pixel_sha256'] = base_hash.hexdigest()
    report['original_control_pixel_exact'] = True
    report['total_missing_pixels'] = sum(row['originally_missing_pixels'] for row in report['frame_ledger'])
    report['total_filled_pixels'] = sum(row['filled_pixels'] for row in report['frame_ledger'])
    report['total_unresolved_pixels'] = sum(row['unresolved_pixels'] for row in report['frame_ledger'])
    report['limitations'] = [
        'Repeated observations support a conditional static continuation, not proven source-time artwork outside the original view.',
        'A pose changed before its first observable exposure may agree across later frames; unseen pre-entry drawing identity is unidentifiable.',
        'Future donors are explicitly listed. Detected temporal redraws and current-edge contradictions veto fill; this is not a semantic character detector.',
        'Rejected or unobserved pixels remain black. No fixed crop, zoom, reflection, inpainting, or RGB blending is applied.',
        'Independent cel placement remains the original camera-only control, with its previously reported limitations.']
    if any(digest(ROOT / name) != expected for name, expected in producers.items()):
        raise ValueError('producer changed during border export')
    if (args.baseline / 'report.json').read_bytes() != baseline_bytes:
        raise ValueError('baseline report changed during border export')
    report['artifact_sha256'] = {str(item.relative_to(args.out)): digest(item) for item in args.out.rglob('*')
                                 if item.is_file() and item != path}
    report['status'] = 'complete'
    report['seconds'] = time.monotonic() - started
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if isinstance(value, (int, bool, str, float))}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('work/video-review/exposure-control-v1/market-pan'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--radius', type=int, default=6)
    parser.add_argument('--min-donors', type=int, default=3)
    run(parser.parse_args())
