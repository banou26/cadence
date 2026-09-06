#!/usr/bin/env python3
"""Export an experimental, measured light correction over a native mask baseline.

The sparse plate contains observed RGB only. Per-component adjacent-frame fits
select additive or SCREEN-blended light; unidentifiable regions keep the baseline.
Passing these conditional fits is not a certificate of an unchanged drawing or an
artifact-free result. This probe does not change the production renderer.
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
from cadence.io import load16
from cadence.layers import LayeredRenderer, warp_image, warp_validity
from probes.probe_additive_plate import effect_candidates, validate_bindings
from probes.recompose_native_masks import sample_kind, validate_artifact
from tools.layered import load_frames, output16
from tools.playback import check_timestamps, quantize8


def validate_timeline(report, count):
    """Require every baseline sample to agree with its exact rational time grid."""
    source_rate, output_rate = Fraction(report['source_rate']), Fraction(report['output_rate'])
    if (source_rate <= 0 or output_rate <= 0 or count < 2
            or report.get('source_range') != [0, count]
            or report.get('candidate_context') != [0, count]):
        raise ValueError('baseline rates, source range, or donor context differ')
    rows = report.get('frame_reports', [])
    expected = math.ceil(count * output_rate / source_rate)
    if len(rows) != expected:
        raise ValueError('baseline frame count differs from its time grid')
    for number, row in enumerate(rows):
        requested = float(number * source_rate / output_rate)
        time = min(requested, count - 1)
        if (row.get('output_index') != number or row.get('frame') != math.floor(time)
                or row.get('sample_kind') != sample_kind(requested, time)
                or abs(row.get('time', -1) - time) > 1e-12
                or abs(row.get('requested_time', -1) - requested) > 1e-12):
            raise ValueError('baseline sample identity differs from its time grid')
    return source_rate, output_rate, rows


def composite_observed(source, background, target, current_valid, target_valid,
                       baseline16, models, *, source_anchor=False):
    """Correct only measured, fully observed pixels, retaining other RGB16 bytes.

Models are 0=abstain, 1=additive, 2=SCREEN. Source anchors bypass all correction.
Backgrounds are independently warped from the same reference plate, never from
one another. The caller is responsible for the model's observational support.
"""
    source, background, target = map(np.asarray, (source, background, target))
    if (source.shape != background.shape or source.shape != target.shape
            or source.ndim != 3 or source.shape[-1] != 3
            or baseline16.shape != source.shape or baseline16.dtype != np.uint16
            or current_valid.shape != source.shape[:2] or current_valid.dtype != bool
            or target_valid.shape != current_valid.shape or target_valid.dtype != bool
            or models.shape != current_valid.shape or models.dtype != np.uint8
            or not np.isin(models, [0, 1, 2]).all()
            or not all(np.isfinite(f).all() for f in (source, background, target))):
        raise ValueError('native RGB, boolean validity, and supported model codes are required')
    active = current_valid & target_valid & (models > 0)
    if source_anchor:
        return output16(source), np.zeros_like(active), 0
    q = np.ones_like(source)
    screen = models == 2
    q[screen] = np.clip((255 - source[screen]) / np.maximum(255 - background[screen], 1), 0, 1)
    corrected = source + q * (target - background)
    clipped = int((active & ((corrected < 0) | (corrected > 255)).any(axis=2)).sum())
    result = baseline16.copy()
    result[active] = output16(corrected[active])
    return result, active, clipped


def verify_native_frame(path, expected):
    """Reject substituted PNGs, including changes hidden by RGB8 video rounding."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or not np.array_equal(raw, expected):
        raise ValueError(f'baseline RGB16 differs from exact source-time replay: {path.name}')
    return raw


def load_previous(path, source_manifest, reference_camera):
    """Load a hash-bound, original-decode-verified preceding observation if supplied."""
    if path is None:
        return None
    report = json.loads(path.read_text())
    records = [row for row in report.get('frames', []) if row.get('source_index') == -1]
    if (not report.get('preceding_original_decode_byte_exact') or len(records) != 1
            or report.get('source_manifest') != source_manifest[:1]):
        raise ValueError('preceding observation is not verified against this source shot')
    frame_path = Path(report['context']) / records[0]['name']
    raw = load16(str(frame_path))
    if (list(raw.shape) != source_manifest[0]['shape'] or str(raw.dtype) != source_manifest[0]['dtype']
            or hashlib.sha256(raw.tobytes()).hexdigest() != records[0]['pixel_sha256']):
        raise ValueError('preceding observation pixels differ from its verified decode')
    motion = np.asarray(report['selected_previous_to_source'], dtype=np.float64)
    if motion.shape != (3, 3) or not np.isfinite(motion).all() or abs(np.linalg.det(motion)) < 1e-9:
        raise ValueError('invalid preceding measured camera transform')
    return raw.astype(np.float32) / 257, np.linalg.inv(motion) @ reference_camera


def run(args):
    """Replay the baseline, select measured component models, and verify video RGB/PTS."""
    from probes.probe_additive_plate import component_light_support, combine_component_evidence
    from probes.light_motion_evidence import world_component_evidence, apply_world_veto

    cv2.setNumThreads(4)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('use a new or empty output directory')
    manifest = []
    frames, _ = load_frames(args.shot, manifest=manifest)
    baseline_report = json.loads((args.baseline / 'report.json').read_text())
    plate_report = json.loads(args.plate.with_name('report.json').read_text())
    opaque_report = json.loads(args.opaque.with_name('report.json').read_text())
    if not validate_artifact(opaque_report, args.opaque):
        raise ValueError('opaque masks need a producer artifact hash')
    with np.load(args.opaque) as data:
        opaque, indices, opaque_camera = data['masks'], data['source_indices'], data['camera']
    count = len(indices)
    if not np.array_equal(indices, np.arange(count)):
        raise ValueError('mask context must be a complete consecutive source prefix')
    source_rate, output_rate, rows = validate_timeline(baseline_report, count)
    if (plate_report.get('source_manifest') != manifest
            or baseline_report.get('source_manifest') != manifest
            or opaque_report.get('source_manifest') != manifest[:count]):
        raise ValueError('all donor and mask source pixels must match their producer manifests')
    with np.load(args.plate) as data:
        plate, known, matrices = data['background'], data['known'], data['camera']
    analysis_hash = hashlib.sha256(args.analysis.read_bytes()).hexdigest()
    with np.load(args.analysis) as data:
        if not np.array_equal(matrices, data['camera']):
            raise ValueError('plate camera differs from the native analysis')
        classical = np.unpackbits(data['screen'][:count], axis=-1)[..., :frames.shape[2]].astype(bool)
    if (plate.shape != frames.shape[1:] or known.shape != frames.shape[1:3] or known.dtype != bool
            or opaque.shape != frames[:count].shape[:3] or opaque.dtype != bool
            or not np.array_equal(opaque_camera, matrices[:count])
            or len(matrices) != len(frames)
            or hashlib.sha256(matrices.tobytes()).hexdigest() != plate_report.get('camera_matrices_sha256')):
        raise ValueError('plate, source, opaque, or camera geometry/identity differs')
    bindings = validate_bindings(plate_report, hashlib.sha256(args.plate.read_bytes()).hexdigest(),
        manifest[:count], baseline_report, analysis_hash=analysis_hash,
        opaque_hash=hashlib.sha256(args.opaque.read_bytes()).hexdigest(), time=rows[2]['time'])
    previous = load_previous(args.previous_report, manifest, matrices[0])
    frames = frames[:count]
    camera = CameraPath.from_matrices(matrices)
    inverse_reference = np.linalg.inv(matrices[0])
    backgrounds, validity = [], []
    for index in range(count):
        transform = matrices[index] @ inverse_reference
        backgrounds.append(plate if index == 0 else warp_image(plate, transform))
        validity.append(known if index == 0 else warp_validity(known, transform))
    if previous is not None:
        previous_image, previous_matrix = previous
        transform = previous_matrix @ inverse_reference
        previous_background = warp_image(plate, transform)
        previous_validity = warp_validity(known, transform)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', scope='experimental conditional light models, not artifact-free',
        operation='observed-component-light', source_manifest=manifest,
        source_range=[0, count], candidate_context=[0, count], source_rate=str(source_rate),
        output_rate=str(output_rate), source_indices=indices.tolist(),
        plate_sha256=hashlib.sha256(args.plate.read_bytes()).hexdigest(), bindings=bindings,
        baseline_report_sha256=hashlib.sha256((args.baseline / 'report.json').read_bytes()).hexdigest(),
        preceding_report_sha256=(hashlib.sha256(args.previous_report.read_bytes()).hexdigest()
                                 if args.previous_report else None),
        inference_uses_manual_regions=False, source_models=[], frame_reports=[],
        model_selection='An adjacent pair must pass, no informative pair may strongly favor hold, and light must beat any reliable WORLD alternative on common observed pixels.',
        limitations=['A fitted pair does not prove a general light model or correct opacity.',
                     'Rejected or unsupported pixels retain baseline defects.',
                     'The observed plate is camera-aligned, not ground-truth clean background.',
                     'No temporal model is transferred across a redraw.'],
        precision='native RGB16 PNGs; RGB8 video bit-exact after round(uint16/257)')
    code_paths = ['probes/render_observed_light.py', 'probes/probe_additive_plate.py',
                  'probes/light_motion_evidence.py', 'cadence/layers.py', 'cadence/camera.py',
                  'tools/layered.py', 'tools/playback.py']
    report['code_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code_paths}
    models = []
    for index in range(count):
        proposed, _ = effect_candidates(frames[index], backgrounds[index], validity[index], opaque[index])
        observations = [(neighbor, frames[neighbor], backgrounds[neighbor], validity[neighbor])
                        for neighbor in (index - 1, index + 1) if 0 <= neighbor < count]
        if index == 0 and previous is not None:
            observations.insert(0, (-1, previous_image, previous_background, previous_validity))
        evidence, world_evidence = [], []
        for neighbor, neighbor_image, neighbor_background, neighbor_validity in observations:
            image_pair = np.stack([frames[index], neighbor_image])
            background_pair = np.stack([backgrounds[index], neighbor_background])
            validity_pair = np.stack([validity[index], neighbor_validity])
            _, _, details = component_light_support(image_pair, background_pair, validity_pair, proposed)
            evidence.append(dict(source_pair=[index, neighbor], components=details))
            camera_pair = np.stack([matrices[index], previous_matrix if neighbor == -1 else matrices[neighbor]])
            world_evidence.append(dict(source_pair=[index, neighbor], components=world_component_evidence(
                image_pair, camera_pair, proposed, backgrounds_pair=background_pair, validity_pair=validity_pair)))
        chosen, decisions = combine_component_evidence(proposed, evidence)
        chosen, world_decisions = apply_world_veto(proposed, chosen, evidence, world_evidence)
        models.append(chosen)
        row = dict(source_index=index, proposed_pixels=int(proposed.sum()),
                   accepted_pixels=int((chosen > 0).sum()), additive_pixels=int((chosen == 1).sum()),
                   screen_blend_pixels=int((chosen == 2).sum()), adjacent_evidence=evidence,
                   component_decisions=decisions, world_evidence=world_evidence, world_decisions=world_decisions)
        report['source_models'].append(row)
        cv2.imwrite(str(args.out / f'models-{index:05d}.png'), chosen * 100)
        print(json.dumps({k: v for k, v in row.items()
                          if k not in ('adjacent_evidence', 'component_decisions',
                                       'world_evidence', 'world_decisions')}), flush=True)
    renderer = LayeredRenderer(frames, CameraPath.from_matrices(matrices[:count]), classical | opaque)
    video = args.out / 'candidate-rgb8.mp4'
    height, width = known.shape
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{width}x{height}', '-r', str(output_rate), '-i', '-', '-an', '-c:v', 'libx264rgb',
        '-qp', '0', '-preset', 'ultrafast', '-tune', 'fastdecode', '-threads', '4', '-color_range',
        'pc', '-movflags', '+faststart', '-video_track_timescale', str(output_rate.numerator), str(video)]
    process = None
    digest = hashlib.sha256()
    artifact_hashes = {}
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        for row in rows:
            number, index, time = row['output_index'], row['frame'], row['time']
            baseline16 = verify_native_frame(args.baseline / f'candidate-{number:05d}.png',
                                             output16(renderer.render(time)))
            transform = camera.at(time) @ inverse_reference
            target = warp_image(plate, transform)
            target_valid = warp_validity(known, transform)
            raw, active, clipped = composite_observed(frames[index], backgrounds[index], target,
                validity[index], target_valid, baseline16, models[index],
                source_anchor=row['sample_kind'] != 'interpolated')
            changed = (raw != baseline16).any(axis=2)
            if (changed & ~active).any():
                raise RuntimeError('light correction changed pixels outside measured support')
            frame_path = args.out / f'candidate-{number:05d}.png'
            if not cv2.imwrite(str(frame_path), raw):
                raise OSError(f'failed to save {frame_path}')
            artifact_hashes[frame_path.name] = hashlib.sha256(frame_path.read_bytes()).hexdigest()
            rgb8 = quantize8(raw)
            digest.update(rgb8.tobytes())
            process.stdin.write(rgb8.tobytes())
            frame_report = dict(output_index=number, frame=index, time=time,
                requested_time=row['requested_time'], sample_kind=row['sample_kind'],
                eligible_pixels=int(active.sum()), changed_pixels=int(changed.sum()),
                clipped_pixels=clipped, baseline_rgb16_replay_exact=True)
            report['frame_reports'].append(frame_report)
            print(json.dumps(frame_report), flush=True)
            renderer.release_before(max(0, index - 1))
        process.stdin.close()
        code = process.wait()
        process = None
        if code:
            raise RuntimeError(f'video encoder exited {code}')
        decoded, timestamps = hashlib.sha256(), []
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'AUTO'
            for frame in container.decode(stream):
                decoded.update(frame.to_ndarray(format='bgr24').tobytes())
                timestamps.append(frame.pts * frame.time_base)
            report['video_timestamps'] = check_timestamps(timestamps, output_rate, stream.time_base)
        if decoded.digest() != digest.digest() or len(timestamps) != len(rows):
            raise RuntimeError('decoded RGB8 video differs from native rounded output or frame count')
        if report['code_sha256'] != {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                    for name in code_paths}:
            raise RuntimeError('experiment code changed during the run')
        artifact_hashes[video.name] = hashlib.sha256(video.read_bytes()).hexdigest()
        report.update(status='complete', artifact_sha256=artifact_hashes,
            decoded_video_bit_exact=True, video_quantized_pixel_sha256=digest.hexdigest())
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
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--opaque', type=Path, required=True)
    parser.add_argument('--plate', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--previous-report', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
