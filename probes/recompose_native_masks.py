#!/usr/bin/env python3
"""Replay a labeled mask experiment against a native classical export.

The NPZ supplies boolean screen masks and source_indices. Unioning a candidate
means explicitly assuming screen hold; it does not measure that motion. Keep
that assumption in the supplied provenance report. Source RGB is never replaced.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
from tools.layered import load_frames, output16, preview
from tools.playback import check_timestamps, quantize8


def apply_masks(base, masks, indices, operation):
    """Return a changed copy for nonempty unique source indices and native masks."""
    base, masks, indices = np.asarray(base), np.asarray(masks), np.asarray(indices)
    if (base.dtype != bool or masks.dtype != bool or base.ndim != 3
            or indices.ndim != 1 or indices.dtype.kind not in 'iu'
            or not len(indices) or min(base.shape) < 1
            or masks.shape != (len(indices), *base.shape[1:])
            or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0) or np.any(indices >= len(base))):
        raise ValueError('boolean candidate masks must match unique valid source indices and native geometry')
    if operation not in ('union-screen', 'replace-screen'):
        raise ValueError('unsupported mask operation')
    result = base.copy()
    result[indices] = result[indices] | masks if operation == 'union-screen' else masks
    return result


def validate_candidate_manifest(candidate, source, indices):
    """Check a declared full or partial source manifest against original pixels.

    Context frames may appear in addition to mask frames. Every declared frame
    must match, and every supplied mask frame must have a manifest entry. Entries
    use the same name/shape/dtype/pixel_sha256 contract as load_frames.
    """
    expected = {row['name']: row for row in source}
    if (not isinstance(candidate, list)
            or any(not isinstance(row, dict) or row.get('name') not in expected
                   or row != expected[row['name']] for row in candidate)):
        raise ValueError('candidate source pixels differ from original source manifest')
    names = [row['name'] for row in candidate]
    required = {source[int(index)]['name'] for index in indices}
    if len(set(names)) != len(names) or not required.issubset(names):
        raise ValueError('candidate source manifest must cover every supplied mask frame once')


def candidate_context(length, start, stop, indices, *, complete=False):
    """Validate a contiguous donor interval and optionally require masks for all of it.

    A partial mask experiment must not silently reuse old masks on undeclared
    temporal donors. This check concerns coverage, not mask correctness.
    """
    stop = length if stop is None else stop
    if not 0 <= start < stop <= length:
        raise ValueError('invalid candidate context interval')
    if complete and not set(range(start, stop)).issubset(set(map(int, indices))):
        raise ValueError('candidate masks must cover every candidate context frame')
    return slice(start, stop)


def sample_kind(requested_time, time):
    """Distinguish real interpolation from source anchors and clamped endpoint holds."""
    if requested_time > time + 1e-8:
        return 'clamped-endpoint'
    return 'source-anchor' if abs(time - round(time)) < 1e-8 else 'interpolated'


def validate_artifact(provenance, path):
    """Verify a producer-declared artifact hash, returning False for legacy reports."""
    declared = provenance.get('artifact_sha256')
    if declared is None:
        return False
    expected = declared.get(path.name) if isinstance(declared, dict) else None
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if expected != actual:
        raise ValueError('candidate artifact differs from its provenance report')
    return True


def run(args):
    """Render and verify one explicit mask intervention on unchanged native RGB."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('use a new or empty experiment output directory')
    provenance = json.loads(args.provenance.read_text())
    artifact_verified = validate_artifact(provenance, args.masks)
    if args.require_complete_masks and not artifact_verified:
        raise ValueError('complete mask experiments require a producer-declared artifact hash')
    original = json.loads((args.baseline / 'report.json').read_text())
    manifest = []
    frames, _ = load_frames(args.source, manifest=manifest)
    baseline_manifest = original.get('source_manifest')
    if baseline_manifest is not None and manifest != baseline_manifest:
        raise ValueError('source pixels differ from baseline manifest')
    with np.load(args.baseline / 'analysis.npz') as data:
        matrices = data['camera'].copy()
        base = np.unpackbits(data['screen'], axis=-1)[..., :frames.shape[2]].astype(bool)
    with np.load(args.masks) as data:
        indices, masks = data['source_indices'], data['masks']
        corrected = apply_masks(base, masks, indices, args.operation)
        if 'camera' in data and not np.array_equal(data['camera'], matrices[indices]):
            raise ValueError('candidate camera differs from the native baseline')
    if base.shape != frames.shape[:3] or len(matrices) != len(frames):
        raise ValueError('baseline geometry does not match native sources')
    candidate_manifest = provenance.get('source_manifest')
    if candidate_manifest is not None:
        validate_candidate_manifest(candidate_manifest, manifest, indices)
    elif args.require_complete_masks:
        raise ValueError('complete mask experiments require a source manifest')
    stop = args.stop or int(indices.max()) + 1
    if not 0 <= args.start < stop <= len(frames):
        raise ValueError('invalid preview source range')
    context = candidate_context(len(frames), args.candidate_context_start,
                                args.candidate_context_stop, indices,
                                complete=args.require_complete_masks)
    if context.start > args.start or context.stop < stop:
        raise ValueError('candidate context must include the entire preview interval')
    source_rate = Fraction(original['input_fps'])
    output_rate = Fraction(original['output_fps'])
    camera = CameraPath(matrices)
    renderers = dict(classical=LayeredRenderer(frames, camera, base),
                     candidate=LayeredRenderer(frames[context], CameraPath(matrices[context]),
                                               corrected[context]))
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', scope='mask-only experiment, not an artifact-free result',
                  operation=args.operation, candidate_provenance=provenance,
                  candidate_npz_sha256=hashlib.sha256(args.masks.read_bytes()).hexdigest(),
                  source_manifest=manifest, source_indices=indices.tolist(),
                  baseline_source_manifest_verified=baseline_manifest is not None,
                  candidate_source_manifest_verified=candidate_manifest is not None,
                  candidate_artifact_hash_verified=artifact_verified,
                  source_range=[args.start, stop], source_rate=str(source_rate), output_rate=str(output_rate),
                  candidate_context=[context.start, context.stop],
                  complete_candidate_mask_coverage=args.require_complete_masks,
                  classical_context=[0, len(frames)],
                  changed_mask_pixels=[int((a != b).sum()) for a, b in zip(base, corrected)],
                  code_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ('cadence/layers.py', 'probes/recompose_native_masks.py')},
                  precision='native RGB16 PNGs; RGB8 video bit-exact after round(uint16/257)',
                  frame_reports=[])
    report_path = args.out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    width, height = frames.shape[2], frames.shape[1]
    video = args.out / 'candidate-rgb8.mp4'
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{width}x{height}', '-r', str(output_rate), '-i', '-', '-an',
               '-c:v', 'libx264rgb', '-qp', '0', '-preset', 'ultrafast', '-tune', 'fastdecode',
               '-threads', '4', '-color_range', 'pc', '-movflags', '+faststart',
               '-video_track_timescale', str(output_rate.numerator), str(video)]
    report['encoder_command'] = command
    digest = hashlib.sha256()
    process = None
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        count = math.ceil(Fraction(stop - args.start) * output_rate / source_rate)
        last_source = -1
        for number in range(count):
            requested_time = float(Fraction(args.start) + number * source_rate / output_rate)
            time = min(requested_time, stop - 1)
            source = math.floor(time)
            image, info = renderers['candidate'].render(time - context.start, return_info=True)
            info['frame'] += context.start
            raw = output16(image)
            rgb8 = quantize8(raw)
            digest.update(rgb8.tobytes())
            process.stdin.write(rgb8.tobytes())
            report['frame_reports'].append(dict(output_index=number, time=time,
                requested_time=requested_time, sample_kind=sample_kind(requested_time, time), **info))
            if args.save_all or source != last_source or number in (1, 2, count - 1):
                before = renderers['classical'].render(time)
                cv2.imwrite(str(args.out / f'candidate-{number:05d}.png'), raw)
                cv2.imwrite(str(args.out / f'classical-{number:05d}.png'), output16(before))
                cv2.imwrite(str(args.out / f'source-{number:05d}.png'), output16(frames[source]))
                if args.crop:
                    x0, y0, x1, y1 = args.crop
                    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
                        raise ValueError('crop is outside native geometry')
                    loc = np.s_[y0:y1, x0:x1]
                    strip = np.hstack([preview(frames[source][loc]), preview(before[loc]), preview(image[loc])])
                    cv2.imwrite(str(args.out / f'source-classical-candidate-{number:05d}.png'), strip)
                print(json.dumps(dict(output_index=number, time=time, render=info)), flush=True)
            last_source = source
            renderers['classical'].release_before(max(0, source - 1))
            renderers['candidate'].release_before(max(0, source - context.start - 1))
        process.stdin.close()
        code = process.wait()
        process = None
        if code:
            raise RuntimeError(f'preview encoding failed: {code}')
        decoded, timestamps = hashlib.sha256(), []
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'AUTO'
            for frame in container.decode(stream):
                decoded.update(frame.to_ndarray(format='bgr24').tobytes())
                timestamps.append(frame.pts * frame.time_base)
            report['video_timestamps'] = check_timestamps(timestamps, output_rate, stream.time_base)
        if decoded.hexdigest() != digest.hexdigest() or len(timestamps) != count:
            raise RuntimeError('preview pixels or frame count differ after decoding')
        report.update(status='complete', video_quantized_pixel_sha256=digest.hexdigest(),
                      decoded_video_bit_exact=True)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        if process is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
            process.wait()
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('masks', type=Path)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--operation', choices=('union-screen', 'replace-screen'), required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int)
    parser.add_argument('--candidate-context-start', type=int, default=0)
    parser.add_argument('--candidate-context-stop', type=int,
                        help='exclusive donor/source limit for the candidate renderer only')
    parser.add_argument('--require-complete-masks', action='store_true',
                        help='require candidate masks for every frame in its donor context')
    parser.add_argument('--save-all', action='store_true', help='save native PNGs at every output time')
    parser.add_argument('--crop', type=int, nargs=4, help='diagnostic crop x0 y0 x1 y1, never used for inference')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
