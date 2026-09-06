#!/usr/bin/env python3
"""Make an RGB8-lossless playback copy of a 16-bit native FFV1 archive.

The archive is preserved. Quantization to eight bits is explicit and measured;
H.264 RGB encoding is then verified bit-exact against those quantized pixels.
This tool changes packaging and precision only, never interpolation or timing.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import time

import av
import numpy as np


def quantize8(image):
    if image.dtype != np.uint16:
        raise ValueError('quantization requires uint16 input')
    return ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)


def check_timestamps(timestamps, rate, tolerance):
    if not timestamps:
        raise ValueError('video contained no timestamped frames')
    first = timestamps[0]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError('video timestamps are not strictly increasing')
    error = max(abs(value - first - i / rate) for i, value in enumerate(timestamps))
    if error > tolerance:
        raise ValueError('video timestamps do not describe the declared constant frame rate')
    delta = [float(b - a) for a, b in zip(timestamps, timestamps[1:])]
    return dict(frames=len(timestamps), start_seconds=float(first),
                last_seconds=float(timestamps[-1]), maximum_grid_error_seconds=float(error),
                minimum_delta_seconds=min(delta) if delta else None,
                maximum_delta_seconds=max(delta) if delta else None)


def decode_benchmark(path, threads=0, frames=60):
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-nostats', '-threads', str(threads),
               '-i', str(path), '-map', '0:v:0', '-an', '-frames:v', str(frames),
               '-progress', 'pipe:1', '-f', 'null', '-']
    start = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    seconds = time.perf_counter() - start
    values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    count = int(values['frame'])
    return dict(command=command, decoder_threads=threads, frames=count, wall_seconds=seconds,
                frames_per_second=count / seconds, playback_multiple_at_60fps=count / seconds / 60)


def convert(archive, output, *, threads=4, preset='ultrafast', benchmark_frames=0):
    archive, output = Path(archive).resolve(), Path(output).resolve()
    report_path = output.with_suffix('.json')
    if archive == output or output.exists() or report_path.exists():
        raise ValueError('playback output and report must be new files, separate from the archive')
    if threads < 1 or benchmark_frames < 0:
        raise ValueError('threads must be positive and benchmark frame count nonnegative')
    output.parent.mkdir(parents=True, exist_ok=True)
    render_report_path = archive.parent / 'report.json'
    render_report = json.loads(render_report_path.read_text()) if render_report_path.exists() else None
    expected_digest = (render_report or {}).get('exports', {}).get('lossless_pixel_sha256')
    source_digest, quantized_digest = hashlib.sha256(), hashlib.sha256()
    report = dict(status='running', archive=str(archive), output=str(output), archive_modified=False,
                  precision='RGB8 quantized from RGB16; H.264 encoding lossless only relative to RGB8',
                  quantization='round(uint16 / 257), implemented as (value + 128) // 257',
                  scope='playback/export conversion only; no new interpolation or mask inference',
                  encoder_threads=threads, preset=preset, tune='fastdecode',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  pyav_version=av.__version__, libav_versions=av.library_versions)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    process = None
    start = time.perf_counter()
    try:
        with av.open(str(archive)) as container:
            stream = container.streams.video[0]
            rate = Fraction(stream.average_rate)
            if rate <= 0 or stream.codec_context.name != 'ffv1' or stream.codec_context.format.name != 'gbrp16le':
                raise ValueError('expected positive-rate gbrp16le FFV1 archive')
            stream.codec_context.thread_count = threads
            stream.thread_type = 'AUTO'
            width, height = stream.width, stream.height
            report['archive_metadata'] = dict(codec=stream.codec_context.name,
                pixel_format=stream.codec_context.format.name, width=width, height=height,
                rate=str(rate), time_base=str(stream.time_base), bytes=archive.stat().st_size,
                duration_seconds=float(container.duration / av.time_base) if container.duration else None)
            command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                       '-s', f'{width}x{height}', '-r', str(rate), '-i', '-', '-an',
                       '-c:v', 'libx264rgb', '-qp', '0', '-preset', preset, '-tune', 'fastdecode',
                       '-threads', str(threads),
                       '-color_range', 'pc', '-movflags', '+faststart',
                       '-video_track_timescale', str(rate.numerator), str(output)]
            report['encoder_command'] = command
            process = subprocess.Popen(command, stdin=subprocess.PIPE)
            timestamps, repeated16, repeated8 = [], [], []
            previous16 = previous8 = None
            quantization_max, quantization_sum, samples = 0, 0, 0
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is None:
                    raise ValueError('archive frame has no presentation timestamp')
                timestamps.append(frame.pts * frame.time_base)
                raw = frame.to_ndarray(format='bgr48le')
                if raw.shape != (height, width, 3):
                    raise ValueError('archive frame geometry changed')
                raw = np.ascontiguousarray(raw, dtype='<u2')
                quantized = quantize8(raw)
                source_digest.update(raw.tobytes())
                quantized_digest.update(quantized.tobytes())
                if previous16 is not None and np.array_equal(previous16, raw):
                    repeated16.append(index)
                if previous8 is not None and np.array_equal(previous8, quantized):
                    repeated8.append(index)
                previous16, previous8 = raw, quantized
                difference = np.abs(raw.astype(np.int32) - quantized.astype(np.int32) * 257)
                quantization_max = max(quantization_max, int(difference.max()))
                quantization_sum += int(difference.sum(dtype=np.int64))
                samples += difference.size
                process.stdin.write(quantized.tobytes())
                if index % 60 == 0:
                    print(f'Playback input {index}, {time.perf_counter() - start:.1f}s', flush=True)
            report['archive_timestamps'] = check_timestamps(timestamps, rate, stream.time_base)
            process.stdin.close()
            code = process.wait()
            if code:
                raise RuntimeError(f'playback encoder failed with status {code}')
            process = None
        report['conversion_seconds'] = time.perf_counter() - start
        if expected_digest is not None and source_digest.hexdigest() != expected_digest:
            raise RuntimeError('archive pixels differ from the renderer export digest')
        report['archive_pixels_sha256'] = source_digest.hexdigest()
        report['archive_matches_renderer_digest'] = source_digest.hexdigest() == expected_digest if expected_digest else None
        report['quantized_pixels_sha256'] = quantized_digest.hexdigest()
        report['quantization_error'] = dict(maximum_16bit_lsb=quantization_max,
                                            mean_absolute_16bit_lsb=quantization_sum / samples,
                                            maximum_8bit_levels=quantization_max / 257,
                                            mean_absolute_8bit_levels=quantization_sum / samples / 257)
        report['repeated_archive_frame_indices'] = repeated16
        report['repeated_quantized_frame_indices'] = repeated8
        restored_digest, restored_times = hashlib.sha256(), []
        with av.open(str(output)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = threads
            stream.thread_type = 'AUTO'
            for frame in container.decode(stream):
                restored_digest.update(frame.to_ndarray(format='bgr24').tobytes())
                restored_times.append(frame.pts * frame.time_base)
            report['output_metadata'] = dict(codec=stream.codec_context.name,
                profile=stream.codec_context.profile, pixel_format=stream.codec_context.format.name,
                width=stream.width, height=stream.height, rate=str(stream.average_rate),
                time_base=str(stream.time_base), bytes=output.stat().st_size,
                duration_seconds=float(container.duration / av.time_base) if container.duration else None)
            report['output_timestamps'] = check_timestamps(restored_times, rate, stream.time_base)
        report['quantized_pixels_bit_exact'] = restored_digest.hexdigest() == quantized_digest.hexdigest()
        report['frame_count_preserved'] = len(restored_times) == len(timestamps)
        if not report['quantized_pixels_bit_exact'] or not report['frame_count_preserved']:
            raise RuntimeError('playback copy failed decoded pixel or frame-count verification')
        if benchmark_frames:
            report['decode_benchmarks'] = dict(archive=[], playback=[])
            for key, path in (('archive', archive), ('playback', output)):
                for count in (1, 0):
                    report['decode_benchmarks'][key].append(decode_benchmark(path, count, benchmark_frames))
        report['status'] = 'complete'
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
        report_path.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='existing RGB16 FFV1 archive; never modified')
    parser.add_argument('output', type=Path, help='new RGB8 MP4; not a 16-bit lossless copy')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--preset', default='ultrafast')
    parser.add_argument('--benchmark-frames', type=int, default=0)
    args = parser.parse_args()
    print('Playback copy: RGB16 is rounded to RGB8, then encoded losslessly. '
          'The original 16-bit archive is preserved.', flush=True)
    report = convert(args.archive, args.output, threads=args.threads, preset=args.preset,
                     benchmark_frames=args.benchmark_frames)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
