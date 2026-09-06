#!/usr/bin/env python3
"""Decode a native export and retain lossless fractional-frame inspection samples."""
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
from cadence.io import frame_names, load16, save16


def verify_export(directory, sample_indices=(0, 1, 2, 61, 121, 181, 241)):
    directory = Path(directory)
    status_file = directory / 'run-status.json'
    if status_file.exists() and json.loads(status_file.read_text()).get('status') != 'complete':
        raise ValueError('this run is incomplete or failed')
    report = json.loads((directory / 'report.json').read_text())
    if not report.get('exports', {}).get('lossless'):
        raise ValueError('this run did not declare a lossless export')
    if report.get('status', 'complete') != 'complete':
        raise ValueError('this export did not complete')
    shot = Path(report['input'])
    if not shot.is_absolute():
        shot = ROOT / shot
    manifest = report.get('source_manifest')
    names = [row['name'] for row in manifest] if manifest else frame_names(shot)
    def source_frame(index):
        source = load16(str(shot / names[index]))
        if manifest:
            row = manifest[index]
            if (list(source.shape) != row['shape'] or str(source.dtype) != row['dtype']
                    or hashlib.sha256(source.tobytes()).hexdigest() != row['pixel_sha256']):
                raise ValueError('source pixels changed since export: %s' % names[index])
        return source
    if manifest:
        if len(manifest) != report['input_frames']:
            raise ValueError('source manifest count differs from declared inputs')
        for index in range(len(manifest)):
            source_frame(index)
    def source_for_output(index):
        source = source_frame(index)
        if source.shape[:2] != tuple(reversed(report['size'])):
            levels = cv2.resize(source.astype(np.float32) / 257, tuple(report['size']),
                                interpolation=cv2.INTER_AREA)
            source = np.clip(np.rint(levels * 257), 0, 65535).astype(np.uint16)
        return source
    expected = report['output_frames']
    source_count = report.get('input_frames', len(names))
    source_step = Fraction(report['input_fps']) / Fraction(report['output_fps'])
    samples = set(i for i in sample_indices if 0 <= i < expected)
    samples.add(expected - 1)
    out = directory / 'inspection'
    out.mkdir(exist_ok=True)
    count = changed = 0
    previous = None
    first_error = None
    rows = []
    anchors = []
    digest = hashlib.sha256()
    with av.open(str(directory / 'lossless.mkv')) as container:
        stream = container.streams.video[0]
        metadata = dict(codec=stream.codec_context.name,
                        pixel_format=stream.codec_context.format.name,
                        width=stream.width, height=stream.height,
                        average_rate=str(stream.average_rate))
        for k, frame in enumerate(container.decode(stream)):
            rgb = frame.to_ndarray(format='bgr48le')
            digest.update(np.ascontiguousarray(rgb, dtype='<u2').tobytes())
            if previous is not None:
                changed += int(not np.array_equal(rgb, previous))
            previous = rgb
            exact_time = k * source_step
            if exact_time.denominator == 1 or exact_time >= source_count - 1:
                index = min(int(exact_time), source_count - 1)
                source = source_for_output(index)
                error = None
                if source.shape == rgb.shape:
                    error = int(np.abs(rgb.astype(np.int32) - source.astype(np.int32)).max())
                anchors.append(dict(output_frame=k, source_frame=index, maximum_lsb=error))
                if k == 0:
                    first_error = error
            if k in samples:
                timestamp = float(exact_time)
                index = min(int(exact_time), source_count - 1)
                source = source_for_output(index)
                save16(str(out / ('output-%05d.png' % k)), rgb)
                save16(str(out / ('source-for-%05d.png' % k)), source)
                rows.append(dict(output_frame=k, source_frame=index, source_time=timestamp,
                                 standard_deviation=float(rgb.std() / 257)))
            count += 1
    checks = dict(frame_count=count == expected,
                  dimensions=[metadata['width'], metadata['height']] == report['size'],
                  rate=Fraction(metadata['average_rate']) == Fraction(report['output_fps']),
                  rgb16=metadata['pixel_format'] == 'gbrp16le',
                  first_source_exact=first_error == 0,
                  aligned_sources_exact=bool(anchors) and all(row['maximum_lsb'] == 0 for row in anchors))
    rendered_digest = report['exports'].get('lossless_pixel_sha256')
    unverified = []
    if manifest:
        checks['source_manifest_exact'] = True
    else:
        unverified.append('legacy export has no source manifest; sample sources are current files')
    if rendered_digest is not None:
        checks['rendered_pixels_exact'] = digest.hexdigest() == rendered_digest
    else:
        unverified.append('legacy export has no renderer pixel digest for fractional-frame codec verification')
    result = dict(metadata=metadata, expected_frames=expected, decoded_frames=count,
                  changed_adjacent_pairs=changed, first_source_max_lsb=first_error,
                  checks=checks, samples=rows, source_anchors=anchors,
                  decoded_pixel_sha256=digest.hexdigest(), unverified=unverified,
                  nonblank_samples=all(row['standard_deviation'] > 0 for row in rows),
                  scope='Export integrity only; these checks do not certify interpolation quality.')
    (out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    if not all(checks.values()):
        raise RuntimeError('export integrity check failed: %s' % checks)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--samples', default='0,1,2,61,121,181,241')
    args = parser.parse_args()
    result = verify_export(args.directory, tuple(int(i) for i in args.samples.split(',')))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
