#!/usr/bin/env python3
"""Export a deliberately incomplete, camera-only native video control.

Each output uses one complete observed drawing and one global similarity. This
avoids segmentation slits but does NOT recover independently moving cels. Missing
source footprints stay black, including the original frame boundary. No crop,
inpainting, future exposure, temporal RGB blend, or evidence-label mask is used.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath, estimate_camera
from cadence.io import frame_names, load16
from tools.layered import finish_encoders, load_frames
from tools.playback import check_timestamps, decode_benchmark, quantize8


def exposure_schedule(count, source_fps, output_fps):
    """Cover all source exposures, then hold the last measured camera position."""
    source_fps, output_fps = Fraction(source_fps), Fraction(output_fps)
    if not isinstance(count, int) or count < 1 or min(source_fps, output_fps) <= 0:
        raise ValueError('positive frame count and rates required')
    duration_frames = count * output_fps / source_fps
    total = -(-duration_frames.numerator // duration_frames.denominator)
    return [min(index * source_fps / output_fps, Fraction(count - 1))
            for index in range(total)]


def relative_transform(camera, time):
    """Map the current source exposure to continuous camera coordinates."""
    time = Fraction(time)
    if not 0 <= time <= len(camera) - 1:
        raise ValueError('time outside camera path')
    donor = time.numerator // time.denominator
    if time.denominator == 1:
        return donor, np.eye(3)
    return donor, camera.at(float(time)) @ np.linalg.inv(camera.matrices[donor])


def render_exposure(image, matrix):
    """One raw-source warp; RGB8 is explicitly only playback precision."""
    image, matrix = np.asarray(image), np.asarray(matrix, np.float64)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('expected uint16 BGR source')
    CameraPath.from_matrices(matrix[None])
    if np.array_equal(matrix, np.eye(3)):
        return quantize8(image), np.ones(image.shape[:2], bool)
    size = image.shape[1::-1]
    coverage = cv2.warpAffine(np.ones(image.shape[:2], np.float32), matrix[:2], size,
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    full = coverage == 1
    warped = cv2.warpAffine(image.astype(np.float32) / 257, matrix[:2], size,
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Partial footprints are unknown, not a dark mixture with invented outside RGB.
    warped[~full] = 0
    return np.clip(np.rint(warped), 0, 255).astype(np.uint8), full


def start_encoder(path, size, fps, *, rgb):
    codec = (['-c:v', 'libx264rgb', '-qp', '0', '-preset', 'ultrafast',
              '-tune', 'fastdecode', '-color_range', 'pc'] if rgb else
             ['-c:v', 'libx264', '-crf', '16', '-preset', 'fast',
              '-pix_fmt', 'yuv420p'])
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo',
               '-pix_fmt', 'bgr24', '-s', '%dx%d' % size, '-r', str(fps),
               '-i', '-', '-an', *codec, '-threads', '4',
               '-movflags', '+faststart', '-video_track_timescale',
               str(fps.numerator), str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE), command


def comparison(source, candidate, label, index, donor):
    """The same full field of view on both sides, with labels outside the image."""
    width = min(source.shape[1], 960)
    height = round(source.shape[0] * width / source.shape[1])
    height += height % 2
    tiles = [cv2.resize(item, (width, height), interpolation=cv2.INTER_AREA)
             for item in (source, candidate)]
    header = np.zeros((64, width * 2, 3), np.uint8)
    texts = ['Source exposures | ' + label,
             'Camera-only control | independent cel motion NOT recovered']
    for column, value in enumerate(texts):
        scale = min(.55, (width - 20) / max(1, cv2.getTextSize(
            value, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
        cv2.putText(header, value, (column * width + 10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(header, 'Output %d | source %d | black border = unavailable source pixels'
                % (index, donor), (10, 51), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (210, 210, 210), 1, cv2.LINE_AA)
    return np.vstack([header, np.hstack(tiles)])


def verify_video(path, fps, expected_frames, expected_digest=None):
    digest, times = hashlib.sha256(), []
    previous, repeats = None, []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError('missing presentation timestamp')
            times.append(frame.pts * frame.time_base)
            pixels = frame.to_ndarray(format='bgr24')
            digest.update(pixels.tobytes())
            if previous is not None and np.array_equal(pixels, previous):
                repeats.append(index)
            previous = pixels
        timing = check_timestamps(times, fps, Fraction(0))
        metadata = dict(size=[stream.width, stream.height], rate=str(stream.average_rate),
                        format=stream.codec_context.format.name)
    if len(times) != expected_frames:
        raise ValueError('decoded frame count differs')
    if expected_digest is not None and digest.hexdigest() != expected_digest:
        raise ValueError('RGB playback pixels differ from render')
    with path.open('rb') as stream:
        file_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(**metadata, timestamps=timing, decoded_pixel_sha256=digest.hexdigest(),
                rgb_bit_exact=(True if expected_digest else None),
                repeated_frame_indices=repeats, file_sha256=file_digest,
                bytes=path.stat().st_size)


def produce(shot, out, source_fps, fps, model):
    out.mkdir(parents=True, exist_ok=False)
    producers = ['probes/render_exposure_control.py', 'cadence/camera.py',
                 'cadence/io.py', 'tools/layered.py', 'tools/playback.py']
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in producers}
    producer = out / 'producer'
    producer.mkdir()
    for name in producers:
        target = producer / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', scope='camera-only control, NOT recovered cels',
                  artifact_free_target_met=False, source=str(shot.resolve()),
                  source_fps=str(source_fps), output_fps=str(fps),
                  source_fps_provenance='explicit CLI rate; PNGs contain no presentation timestamps',
                  independent_character_motion_recovered=False, masks_used=False,
                  original_rgb_denoised=False, temporal_rgb_blending=False,
                  missing_border='black, no crop or fill',
                  precision='raw RGB16 warped once, rounded to RGB8; not lossless RGB16',
                  code_sha256=hashes)
    report_path = out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    try:
        manifest = []
        frames, _ = load_frames(shot, manifest=manifest)
        print('%s: loaded %d native frames' % (shot.name, len(frames)), flush=True)
        cv2.setRNGSeed(73)
        camera = estimate_camera(frames, model=model, progress=lambda done, total:
            print('%s: camera %d/%d' % (shot.name, done, total), flush=True)
            if done % 10 == 0 or done == total else None)
        report.update(source_manifest=manifest, camera=camera.to_dict(), camera_model=model)
        times = exposure_schedule(len(frames), source_fps, fps)
        height, width = frames.shape[1:3]
        del frames
        names = frame_names(shot)
        commands, processes, expected = {}, [], {}
        paths = {'source-rgb8.mp4': (width, height),
                 'candidate-rgb8.mp4': (width, height),
                 'comparison.mp4': (min(width, 960) * 2,
                                   round(height * min(width, 960) / width) +
                                   round(height * min(width, 960) / width) % 2 + 64)}
        ledgers, source_digest, candidate_digest = [], hashlib.sha256(), hashlib.sha256()
        try:
            for name, size in paths.items():
                process, commands[name] = start_encoder(out / name, size, fps,
                                                       rgb=name != 'comparison.mp4')
                processes.append(process)
            previous_donor, image = None, None
            for index, time in enumerate(times):
                donor, matrix = relative_transform(camera, time)
                if donor != previous_donor:
                    image = load16(str(shot / names[donor]))
                    if hashlib.sha256(image.tobytes()).hexdigest() != manifest[donor]['pixel_sha256']:
                        raise ValueError('source changed after camera estimation')
                    source = quantize8(image)
                    previous_donor = donor
                candidate, valid = render_exposure(image, matrix)
                panel = comparison(source, candidate, shot.name, index, donor)
                for process, pixels in zip(processes, (source, candidate, panel)):
                    process.stdin.write(pixels.tobytes())
                source_digest.update(source.tobytes())
                candidate_digest.update(candidate.tobytes())
                ledgers.append(dict(output=index, source_time=str(time), donor=donor,
                                    transform=matrix.tolist(), unavailable_pixels=int((~valid).sum())))
                if index in (1, 7, 19, len(times) // 2):
                    if not cv2.imwrite(str(out / ('review-%05d.png' % index)), panel):
                        raise IOError('review image write failed')
                if index % 60 == 0:
                    print('%s: rendered %d/%d' % (shot.name, index, len(times)), flush=True)
        finally:
            finish_encoders(processes)
        expected.update({'source-rgb8.mp4': source_digest.hexdigest(),
                         'candidate-rgb8.mp4': candidate_digest.hexdigest()})
        report.update(output_frames=len(times), frame_ledger=ledgers,
                      encoder_commands=commands, exports={})
        for name in paths:
            report['exports'][name] = verify_video(out / name, fps, len(times), expected.get(name))
            print('%s: fully decoded and verified %s' % (shot.name, name), flush=True)
        report['decode_benchmark'] = decode_benchmark(out / 'candidate-rgb8.mp4', 0, len(times))
        for name, digest in hashes.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError('producer changed during run: ' + name)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--source-fps', type=Fraction, default=Fraction(24000, 1001))
    parser.add_argument('--fps', type=Fraction, default=Fraction(60))
    parser.add_argument('--model', choices=['translation', 'similarity'], default='similarity')
    args = parser.parse_args()
    if min(args.source_fps, args.fps) <= 0:
        parser.error('rates must be positive')
    cv2.setNumThreads(4)
    produce(args.shot, args.out, args.source_fps, args.fps, args.model)


if __name__ == '__main__':
    main()
