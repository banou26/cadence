#!/usr/bin/env python3
"""Measure source-reset reversals in actual exported pixels, not label maps.

The caller's ROI is an evaluation window, never a rendering annotation. This
checks one observed held-art interval, not a complete object's hidden trajectory
or correctness across redraws. A missing/ambiguous match is not a successful test.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import frame_names, load16
from probes.probe_rigid_cel import match, patch, structure


def measure_patch(reference, target, roi, search=(48, 24)):
    """Return one fixed-reference translation witness with explicit fit failures."""
    x, y, width, height = roi
    if (reference.shape != target.shape or reference.ndim != 3 or reference.shape[2] != 3
            or min(x, y) < 0 or min(width, height) < 8
            or x + width > reference.shape[1] or y + height > reference.shape[0]
            or min(search) < 1):
        raise ValueError('matching native images and an interior evaluation window required')
    texture = float(np.std(patch(structure(reference), (x, y), (width, height))))
    if texture < .5:
        return dict(status='unobserved', reason='insufficient_template_structure', texture=texture)
    target_position, evidence = match(reference, target, np.array([x, y], float),
                                      np.array([width, height]), np.array(search))
    displacement = target_position - [x, y]
    boundary_peak = bool(np.any(np.abs(displacement) >= np.asarray(search) - 1))
    # Integer-grid NCC drops on half-pixel motion even for identical art. Test
    # the proposed subpixel rasterization against target pixels without an
    # additional inverse resampling of the already-resampled target.
    matrix = np.column_stack((np.eye(2), displacement)).astype(np.float32)
    predicted = cv2.warpAffine(reference, matrix, reference.shape[1::-1], flags=cv2.INTER_LINEAR)
    ox, oy = np.rint(target_position).astype(int)
    a = structure(predicted)[oy:oy + height, ox:ox + width].ravel().astype(np.float64)
    b = structure(target)[oy:oy + height, ox:ox + width].ravel().astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    aligned_correlation = float(a @ b / denominator) if denominator > 1e-8 else 0.
    reliable = (aligned_correlation >= .98 and evidence['peak_margin'] >= .01
                and not boundary_peak)
    return dict(status='measured' if reliable else 'unobserved',
                reason='matched_structure' if reliable else 'weak_ambiguous_or_boundary_match',
                displacement_xy=displacement.tolist(), texture=texture,
                aligned_correlation=aligned_correlation, **evidence)


def summarize_trace(source_witnesses, video_witnesses, *, threshold=1., hold_tolerance=.5):
    """Flag opposite directed steps only on observed, spatially held source art.

    No-reversal is not motion correctness: screen freezing also has no reversal.
    Separate background and cross-redraw placement checks remain necessary.
    """
    if threshold <= 0 or hold_tolerance < 0:
        raise ValueError('positive reversal threshold and nonnegative hold tolerance required')
    result = dict(status='unobserved', quality_accepted=False,
                  scope='sampled held-art reset check; not a placement or reconstruction oracle')
    if len(source_witnesses) < 2 or len(video_witnesses) < 3:
        return dict(result, reason='insufficient_observations')
    if any(row.get('status') != 'measured' for row in source_witnesses + video_witnesses):
        return dict(result, reason='unreliable_correspondence')
    observed = np.asarray([row['displacement_xy'] for row in source_witnesses])
    rendered = np.asarray([row['displacement_xy'] for row in video_witnesses])
    source_span = np.ptp(observed, axis=0)
    if np.linalg.norm(source_span) > hold_tolerance:
        return dict(result, reason='source_art_not_spatially_held', source_span_xy=source_span.tolist())
    steps = np.diff(rendered, axis=0)
    directed = [(steps[:, axis] > threshold).any() and (steps[:, axis] < -threshold).any()
                for axis in (0, 1)]
    reversals = []
    for axis in (0, 1):
        active = np.flatnonzero(np.abs(steps[:, axis]) > threshold)
        for a, b in zip(active[:-1], active[1:]):
            if steps[a, axis] * steps[b, axis] < 0:
                reversals.append(dict(axis='xy'[axis], step=int(b),
                                      displacement=float(steps[b, axis])))
    result.update(status='held_art_reversal' if any(directed) else 'no_sampled_reversal',
                  source_span_xy=source_span.tolist(), rendered_span_xy=np.ptp(rendered, axis=0).tolist(),
                  steps_xy=steps.tolist(), reversals=reversals,
                  largest_step_pixels=float(np.max(np.linalg.norm(steps, axis=1))),
                  threshold_pixels=threshold)
    return result


def audit(source, run, video, roi, first_output, last_output, out):
    if out.exists():
        raise ValueError('use a new output report')
    report_path = run / 'report.json'
    producer = json.loads(report_path.read_text())
    if producer.get('status') != 'complete':
        raise ValueError('source video run must be complete')
    ledger = producer['frame_ledger']
    if not 0 <= first_output < last_output < len(ledger):
        raise ValueError('evaluation range outside video')
    rate = Fraction(producer['output_fps'])
    indices = sorted({row['donor'] for row in ledger[first_output:last_output + 1]})
    names, sources = frame_names(source), []
    for index in indices:
        raw = load16(str(source / names[index]))
        item = producer['source_manifest'][index]
        if (names[index] != item['name'] or list(raw.shape) != item['shape']
                or hashlib.sha256(raw.tobytes()).hexdigest() != item['pixel_sha256']):
            raise ValueError('source pixels differ from rendered run')
        sources.append(raw.astype(np.float32) / 257)
    source_witnesses = [dict(source=index, **measure_patch(sources[0], image, roi))
                        for index, image in zip(indices, sources)]
    video_witnesses = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.pts * frame.time_base != index / rate:
                raise ValueError('unexpected output timestamp')
            if first_output <= index <= last_output:
                image = frame.to_ndarray(format='bgr24').astype(np.float32)
                video_witnesses.append(dict(output=index, donor=ledger[index]['donor'],
                    time_seconds=float(index / rate), **measure_patch(sources[0], image, roi)))
            if index == last_output:
                break
    if len(video_witnesses) != last_output - first_output + 1:
        raise ValueError('video truncated before evaluation interval')
    measurement = summarize_trace(source_witnesses, video_witnesses)
    measurement['donor_change_reversals'] = [row for row in measurement.get('reversals', [])
        if video_witnesses[row['step']]['donor'] != video_witnesses[row['step'] + 1]['donor']]
    result = dict(source=str(source.resolve()), run=str(run.resolve()), video=str(video.resolve()),
                  evaluation_roi_xywh=list(roi), roi_used_for_rendering=False,
                  source_witnesses=source_witnesses, video_witnesses=video_witnesses,
                  measurement=measurement,
                  producer_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                  code_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ['probes/audit_video_motion.py', 'probes/probe_rigid_cel.py']})
    with video.open('rb') as stream:
        result['video_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, expected in result['code_sha256'].items():
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError('producer changed during audit')
        target = out.parent / (out.stem + '-producer') / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('--roi', type=int, nargs=4, required=True)
    parser.add_argument('--first-output', type=int, required=True)
    parser.add_argument('--last-output', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    result = audit(args.source, args.run, args.video, args.roi,
                   args.first_output, args.last_output, args.out)
    print(json.dumps(result['measurement'], indent=2))


if __name__ == '__main__':
    main()
