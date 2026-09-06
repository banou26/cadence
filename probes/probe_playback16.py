#!/usr/bin/env python3
"""Measure exact RGB16 playback packaging without changing rendered pixels."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.playback import check_timestamps, decode_benchmark


def pixel_report(path, limit=0, threads=4):
    digest = hashlib.sha256()
    timestamps = []
    started = time.perf_counter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        declared_rate = stream.average_rate or stream.base_rate
        if declared_rate is None or declared_rate <= 0:
            raise ValueError('video has no positive declared frame rate')
        rate = Fraction(declared_rate)
        stream.codec_context.thread_count = threads
        stream.thread_type = 'AUTO'
        metadata = dict(codec=stream.codec_context.name, pixel_format=stream.codec_context.format.name,
                        width=stream.width, height=stream.height, rate=str(rate),
                        time_base=str(stream.time_base), bytes=path.stat().st_size)
        if metadata['pixel_format'] not in ('bgr48le', 'rgb48le', 'gbrp16le'):
            raise ValueError('decoded video is not full RGB16: ' + str(metadata))
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError('frame has no timestamp')
            timestamps.append(frame.pts * frame.time_base)
            pixels = frame.to_ndarray(format='bgr48le')
            if pixels.dtype != np.uint16 or pixels.shape != (stream.height, stream.width, 3):
                raise ValueError('decoded geometry or precision changed')
            digest.update(np.ascontiguousarray(pixels, dtype='<u2').tobytes())
            if limit and index + 1 >= limit:
                break
        timing = check_timestamps(timestamps, rate, stream.time_base)
    return dict(metadata=metadata, pixels_bgr48le_sha256=digest.hexdigest(), frames=len(timestamps),
                timestamps=timing, verification_seconds=time.perf_counter() - started)


def mpv_benchmark(path, frames):
    command = ['mpv', '--no-config', '--vo=null', '--ao=null', '--audio=no',
               '--untimed', '--terminal=no', str(path)]
    started = time.perf_counter()
    subprocess.run(command, check=True, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    return dict(command=command, wall_seconds=elapsed, frames=frames,
                frames_per_second=frames / elapsed,
                scope='headless decoder throughput; not display or GPU presentation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=60, help='zero means the complete archive')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--variants', default='raw,ffv1-16,ffv1-32')
    args = parser.parse_args()
    variants = args.variants.split(',')
    if args.frames < 0 or args.threads < 1 or any(v not in ('raw', 'ffv1-16', 'ffv1-32') for v in variants):
        raise ValueError('invalid probe configuration')
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('probe output directory must be new or empty')
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.archive.resolve()
    report_path = args.out / 'report.json'
    report = dict(status='running', archive=str(archive), archive_modified=False,
                  precision='exact RGB16, no quantization or chroma subsampling',
                  scope='packaging only; no inference, RGB generation, or interpolation change',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  decoder_threads_for_verification=args.threads,
                  benchmark_note='wall-clock measurements on the currently loaded system',
                  variants=[])

    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n')

    save()
    try:
        reference = pixel_report(archive, args.frames, args.threads)
        report['reference'] = reference
        original_report = archive.parent / 'report.json'
        expected = None
        if original_report.exists():
            expected = json.loads(original_report.read_text()).get('exports', {}).get('lossless_pixel_sha256')
        report['matches_full_renderer_digest'] = (
            reference['pixels_bgr48le_sha256'] == expected if expected and not args.frames else None)
        if report['matches_full_renderer_digest'] is False:
            raise ValueError('archive pixel digest differs from the renderer manifest')
        print('Verified reference: ' + json.dumps(reference), flush=True)
        save()
        for variant in variants:
            extension = '.nut' if variant == 'raw' else '.mkv'
            output = args.out / ('playback-rgb16-' + variant + extension)
            command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-threads', str(args.threads),
                       '-i', str(archive), '-map', '0:v:0', '-an',
                       '-map_metadata', '-1', '-map_metadata:s:v:0', '-1']
            if args.frames:
                command += ['-frames:v', str(args.frames)]
            command += ['-r', reference['metadata']['rate'], '-fps_mode', 'cfr']
            if variant == 'raw':
                command += ['-c:v', 'rawvideo', '-pix_fmt', 'bgr48le', '-threads', str(args.threads),
                            '-f', 'nut']
            else:
                command += ['-c:v', 'ffv1', '-pix_fmt', 'gbrp16le', '-level', '3', '-coder', '1',
                            '-context', '0', '-g', '1', '-slices', variant.split('-')[1],
                            '-threads', str(args.threads)]
            command += [str(output)]
            row = dict(name=variant, output=str(output.resolve()), encoder_command=command, status='running')
            report['variants'].append(row)
            save()
            start = time.perf_counter()
            encoded = subprocess.run(command, capture_output=True, text=True)
            row['encode_seconds'] = time.perf_counter() - start
            if encoded.returncode:
                row.update(status='failed', error=encoded.stderr)
                save()
                print(json.dumps(row), flush=True)
                continue
            restored = pixel_report(output, threads=args.threads)
            row.update(restored)
            row['pixels_and_frame_count_exact'] = (
                restored['pixels_bgr48le_sha256'] == reference['pixels_bgr48le_sha256']
                and restored['frames'] == reference['frames'])
            if not row['pixels_and_frame_count_exact']:
                raise ValueError(variant + ' changed pixel values or frame count')
            row['ffmpeg_decode'] = decode_benchmark(output, 0, restored['frames'])
            row['mpv_decode'] = mpv_benchmark(output, restored['frames'])
            row['status'] = 'complete'
            save()
            print(json.dumps(row), flush=True)
        report['status'] = 'complete' if all(v['status'] == 'complete' for v in report['variants']) else 'partial'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
