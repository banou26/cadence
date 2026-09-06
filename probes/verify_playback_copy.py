#!/usr/bin/env python3
"""Verify a re-encoded playback candidate against a proven RGB8 pixel digest."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.playback import check_timestamps, decode_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mpv', action='store_true')
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if reference['status'] != 'complete' or not reference['quantized_pixels_bit_exact']:
        raise ValueError('reference was not successfully verified')
    digest, timestamps = hashlib.sha256(), []
    with av.open(str(args.video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        stream.thread_type = 'AUTO'
        rate = Fraction(stream.average_rate)
        for frame in container.decode(stream):
            digest.update(frame.to_ndarray(format='bgr24').tobytes())
            timestamps.append(frame.pts * frame.time_base)
        metadata = dict(codec=stream.codec_context.name, profile=stream.codec_context.profile,
                        pixel_format=stream.codec_context.format.name, rate=str(rate),
                        width=stream.width, height=stream.height, time_base=str(stream.time_base),
                        bytes=args.video.stat().st_size)
        timing = check_timestamps(timestamps, rate, stream.time_base)
    if (digest.hexdigest() != reference['quantized_pixels_sha256']
            or len(timestamps) != reference['archive_timestamps']['frames']):
        raise RuntimeError('candidate changed quantized source pixels or frame count')
    result = dict(status='complete', video=str(args.video.resolve()), reference=str(args.reference.resolve()),
                  precision=reference['precision'], quantization_error=reference['quantization_error'],
                  archive_pixels_sha256=reference['archive_pixels_sha256'],
                  quantized_pixels_sha256=digest.hexdigest(), quantized_pixels_bit_exact=True,
                  metadata=metadata, timestamps=timing,
                  decode_benchmarks=[decode_benchmark(args.video, threads, len(timestamps)) for threads in (1, 0)])
    if args.mpv:
        command = ['mpv', '--no-config', '--vo=null', '--ao=null', '--audio=no', '--untimed',
                   '--terminal=no', str(args.video.resolve())]
        start = time.perf_counter()
        subprocess.run(command, check=True, capture_output=True, text=True)
        seconds = time.perf_counter() - start
        result['headless_mpv'] = dict(command=command, seconds=seconds,
                                     frames_per_second=len(timestamps) / seconds,
                                     scope='video decode/player pipeline with null video output, not display presentation')
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
