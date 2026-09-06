#!/usr/bin/env python3
"""Verify recovered original-video context and audit the preceding held pair.

This does not modify or extend the source shot. The extra pair is explicitly a
single observation, not the two-neighbor consensus used by the main shot audit.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import estimate_camera
from cadence.io import frame_paths, load16
from cadence.object_motion import measure_object_pair
from probes.audit_shot_regions import REGIONS, observed_witnesses


def verify_overlap(context, source, offset):
    """Require the entire overlapping context suffix to match source RGB16 exactly."""
    if not isinstance(offset, int) or not 1 <= offset < len(context):
        raise ValueError('context must include at least one preceding and one overlapping frame')
    if len(context) - offset > len(source):
        raise ValueError('source does not cover the context overlap')
    for index, frame in enumerate(context[offset:]):
        if not np.array_equal(frame, source[index]):
            raise ValueError(f'context differs from original source pixels at source {index}')
    return len(context) - offset


def run(args):
    """Verify source overlap, original PTS and preceding RGB; save independent witnesses."""
    cv2.setNumThreads(2)
    context_paths, source_paths = frame_paths(args.context), frame_paths(args.source)
    context = [load16(path) for path in context_paths]
    source = [load16(path) for path in source_paths[:len(context) - args.offset]]
    overlap = verify_overlap(context, source, args.offset)
    metadata_command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-read_intervals',
        f'{args.seek}%{args.seek + len(context) / 20 + 1}', '-show_entries',
        'stream=time_base,avg_frame_rate:frame=pts,key_frame', '-of', 'json', str(args.video)]
    metadata = json.loads(subprocess.run(metadata_command, check=True, capture_output=True, text=True).stdout)
    time_base = Fraction(metadata['streams'][0]['time_base'])
    rate = Fraction(metadata['streams'][0]['avg_frame_rate'])
    stamps = [row for row in metadata['frames'] if float(row['pts'] * time_base) >= args.seek][:len(context)]
    if len(stamps) != len(context):
        raise ValueError('original episode timestamps do not cover the extracted context')
    previous_stamp = stamps[args.offset - 1]['pts']
    previous_time = Fraction(previous_stamp) * time_base
    # Verify the extra frame itself against a fresh original-video decode, not
    # merely neighboring PNG hashes or a plausible timestamp sequence.
    pixel_command = ['ffmpeg', '-v', 'error', '-ss', f'{float(previous_time):.6f}',
        '-i', str(args.video), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'bgr48le', '-']
    decoded = subprocess.run(pixel_command, check=True, capture_output=True).stdout
    previous = np.frombuffer(decoded, '<u2').reshape(context[args.offset - 1].shape)
    if not np.array_equal(previous, context[args.offset - 1]):
        raise ValueError('preceding context frame differs from fresh original-episode decode')
    with np.load(args.analysis) as data:
        camera = data['camera'].copy()
    frames = np.stack(context[args.offset - 1:args.offset + 4]).astype(np.float32) / 257
    measured = estimate_camera(frames)
    pair = measured.diagnostics[0]
    if not pair.hypotheses:
        raise ValueError('preceding pair has no measured camera hypotheses')
    height, width = frames.shape[1:3]
    probes = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]])
    following = camera[1] @ np.linalg.inv(camera[0])
    distances = [float(np.linalg.norm(probes @ (hypothesis.matrix - following)[:2].T, axis=1).mean())
                 for hypothesis in pair.hypotheses]
    selected = int(np.argmin(distances))
    previous_to_source = pair.hypotheses[selected].matrix
    pair_camera = np.stack([np.linalg.inv(previous_to_source), np.eye(3)])
    screen, world, evidence = observed_witnesses(frames[:2], pair_camera, 1, required_pairs=1)
    controls = {}
    for name, (x, y, w, h) in REGIONS.items():
        mask = np.zeros((height, width), bool)
        mask[y:y+h, x:x+w] = True
        controls[name] = measure_object_pair(frames[0], frames[1], mask, mask,
                                              previous_to_source, max_width=width)
    args.out.mkdir(parents=True, exist_ok=True)
    witness_path = args.out / 'previous-pair-witnesses.npz'
    np.savez_compressed(witness_path, source_indices=np.array([0]), screen=screen[None],
                        world=world[None], camera=camera[:1])
    overlay = np.clip(np.rint(frames[1]), 0, 255).astype(np.uint8)
    overlay[screen] = np.rint(.4 * overlay[screen] + .6 * np.array([70, 235, 60])).astype(np.uint8)
    overlay[world] = np.rint(.4 * overlay[world] + .6 * np.array([235, 125, 30])).astype(np.uint8)
    cv2.imwrite(str(args.out / 'source0-previous-pair-witnesses.png'), overlay)
    report = dict(status='verified_observed_pair_not_ground_truth', video=str(args.video.resolve()),
        video_size=args.video.stat().st_size, metadata_command=metadata_command, pixel_command=pixel_command,
        extraction_seek=args.seek, context=str(args.context.resolve()),
        context_overlap_offset=args.offset, byte_exact_overlapping_frames=overlap,
        preceding_original_decode_byte_exact=True, timestamp_time_base=str(time_base), rate=str(rate),
        frames=[dict(name=Path(path).name, pts=stamp['pts'], key_frame=stamp['key_frame'],
            source_index=index-args.offset, episode_frame=round(Fraction(stamp['pts']) * time_base * rate),
            pixel_sha256=hashlib.sha256(frame.tobytes()).hexdigest())
            for index, (path, frame, stamp) in enumerate(zip(context_paths, context, stamps))],
        source_manifest=[dict(name=Path(source_paths[0]).name, shape=list(source[0].shape),
            dtype=str(source[0].dtype), pixel_sha256=hashlib.sha256(source[0].tobytes()).hexdigest())],
        measured_camera_pair=pair.to_dict(), selected_measured_hypothesis=selected,
        selected_previous_to_source=previous_to_source.tolist(), continuation_distances=distances,
        selection_policy='Closest measured hypothesis to following cached camera step on four image corners.',
        evidence=evidence, region_controls=controls, observation_count=1,
        limitation='Only one preceding same-shot frame; no full matte or opacity ground truth.',
        artifact_sha256={witness_path.name: hashlib.sha256(witness_path.read_bytes()).hexdigest()},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(overlap=overlap, original_previous_rgb_exact=True,
                         previous_pts=previous_stamp, source0_pts=stamps[args.offset]['pts'],
                         screen_pixels=int(screen.sum()), world_pixels=int(world.sum()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('context', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--seek', type=float, required=True)
    parser.add_argument('--offset', type=int, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
