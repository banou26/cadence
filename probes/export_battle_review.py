#!/usr/bin/env python3
"""Package a full-shot comparison without hiding the limited placement interval."""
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
from cadence.io import load16
from probes.render_exposure_control import exposure_schedule, start_encoder, verify_video
from tools.layered import finish_encoders
from tools.playback import quantize8


PREVIOUS = 'Previous camera-only result | placement correction unavailable'
CURRENT = 'Current placement prototype | unfinished contours and background'
HEADER_HEIGHT = 64


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exact_replacements(previous, current):
    """Require matching timestamps, never round the new interval onto an old grid."""
    positions = {}
    for index, frame in enumerate(previous):
        if frame['output'] != index:
            raise ValueError('previous output indices are not sequential')
        positions.setdefault(Fraction(frame['source_time']), []).append(index)
    replacements, seen = {}, set()
    for index, frame in enumerate(current):
        if frame['output'] != index:
            raise ValueError('current output indices are not sequential')
        time = Fraction(frame['source_time'])
        if time in seen:
            raise ValueError('duplicate current source timestamp')
        seen.add(time)
        matches = positions.get(time, [])
        if len(matches) != 1:
            raise ValueError('current source timestamp has no unique exact full-shot match')
        if frame['donor'] != previous[matches[0]]['donor']:
            raise ValueError('matched frames disagree on source exposure')
        replacements[matches[0]] = index
    if not replacements:
        raise ValueError('current interval is empty')
    if list(replacements) != sorted(replacements):
        raise ValueError('current source timestamps are not increasing')
    return replacements


def header(width, lines):
    pixels = np.zeros((HEADER_HEIGHT, width, 3), np.uint8)
    for row, text in enumerate(lines):
        measured = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]
        scale = min(.62, (width - 24) / max(measured, 1))
        cv2.putText(pixels, text, (12, 24 + row * 26), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (238, 238, 238), 1, cv2.LINE_AA)
    return pixels


def panels(original, result, *, current, index, fps, source_time, current_label=CURRENT):
    """Keep full native rasters intact; put all labels above, not over, imagery."""
    if original.dtype != np.uint8 or result.dtype != np.uint8 or original.shape != result.shape:
        raise ValueError('matching RGB8 image arrays required')
    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('three-channel image arrays required')
    height, width = original.shape[:2]
    mode = current_label if current else PREVIOUS
    timing = 'Time %.3f s | output %d | source time %s' % (float(Fraction(index, 1) / fps), index, source_time)
    left = header(width, ['Original | source drawings held at their original timing', timing])
    right = header(width, [mode, 'Full shot review | mixed prototype, not a completed correction'])
    native = np.vstack((np.hstack((left, right)), np.hstack((original, result))))
    candidate = np.vstack((header(width, [mode, timing]), result))
    portable_width = min(width, 960)
    portable_height = round(height * portable_width / width)
    portable_height += portable_height % 2
    small = [cv2.resize(image, (portable_width, portable_height), interpolation=cv2.INTER_AREA)
             for image in (original, result)]
    portable = np.vstack((np.hstack((header(portable_width, ['Original | original drawing timing', timing]),
                                    header(portable_width, [mode, 'Full shot review | mixed prototype']))),
                           np.hstack(small)))
    return native, portable, candidate


def load_inputs(previous_dir, current_dir):
    directories = {'previous': previous_dir, 'current': current_dir}
    reports, hashes = {}, {}
    for name, directory in directories.items():
        path = directory / 'report.json'
        hashes[str(path.resolve())] = file_hash(path)
        reports[name] = json.loads(path.read_text())
        if reports[name].get('status') != 'complete':
            raise ValueError('input producer report is not complete: ' + name)
    previous, current = reports['previous'], reports['current']
    for key in ('source_manifest', 'source_fps', 'output_fps'):
        if previous[key] != current[key]:
            raise ValueError('input reports disagree on ' + key)
    if Path(previous['source']).resolve() != Path(current['source']).resolve():
        raise ValueError('input reports disagree on source directory')
    source_fps, fps = Fraction(previous['source_fps']), Fraction(previous['output_fps'])
    if min(source_fps, fps) <= 0:
        raise ValueError('positive input frame rates required')
    manifest = previous['source_manifest']
    if not manifest or len({item['name'] for item in manifest}) != len(manifest):
        raise ValueError('nonempty unique source manifest required')
    shape = tuple(manifest[0]['shape'])
    if len(shape) != 3 or shape[-1] != 3 or min(shape) <= 0:
        raise ValueError('invalid source image shape')
    if any(tuple(item['shape']) != shape or item['dtype'] != 'uint16' for item in manifest):
        raise ValueError('source manifest geometry or precision differs')
    schedule = exposure_schedule(len(manifest), source_fps, fps)
    if [Fraction(row['source_time']) for row in previous['frame_ledger']] != schedule:
        raise ValueError('previous full-shot ledger is not on the declared source clock')
    if any(row['donor'] != int(time) for row, time in zip(previous['frame_ledger'], schedule)):
        raise ValueError('previous source exposures disagree with their timestamps')
    replacements = exact_replacements(previous['frame_ledger'], current['frame_ledger'])
    paths = {'source': previous_dir / 'source-rgb8.mp4',
             'previous': previous_dir / 'candidate-rgb8.mp4',
             'current': current_dir / 'candidate-rgb8.mp4'}
    metadata = {}
    for name, path in paths.items():
        report = current if name == 'current' else previous
        expected = report['exports'][path.name]
        count = len(report['frame_ledger'])
        if report['output_frames'] != count or expected['timestamps']['frames'] != count:
            raise ValueError('input frame counts disagree')
        if Fraction(expected['rate']) != fps or expected['size'] != list(shape[1::-1]):
            raise ValueError('input video rate or geometry differs')
        if expected.get('rgb_bit_exact') is not True:
            raise ValueError('input must be a verified bit-exact RGB8 export')
        hashes[str(path.resolve())] = file_hash(path)
        if hashes[str(path.resolve())] != expected['file_sha256']:
            raise ValueError('input video file hash differs from completed report')
        metadata[name] = expected
    return reports, hashes, paths, metadata, replacements


def decoded_frames(path, fps, expected):
    digest, count = hashlib.sha256(), 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        if Fraction(stream.average_rate) != fps:
            raise ValueError('decoded input frame rate differs')
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.pts * frame.time_base != Fraction(index, 1) / fps:
                raise ValueError('input video timestamp is not on the exact output clock')
            pixels = frame.to_ndarray(format='bgr24')
            if list(pixels.shape[1::-1]) != expected['size']:
                raise ValueError('decoded input dimensions differ')
            digest.update(pixels.tobytes())
            count += 1
            yield pixels
    if count != expected['timestamps']['frames'] or digest.hexdigest() != expected['decoded_pixel_sha256']:
        raise ValueError('decoded input count or pixels differ from completed report')


def produce(previous_dir, current_dir, out):
    reports, hashes, paths, metadata, replacements = load_inputs(previous_dir, current_dir)
    previous, current = reports['previous'], reports['current']
    fps = Fraction(previous['output_fps'])
    current_label = ('Color-unmix control | missing motion and contours unresolved'
                     if current.get('inferred_colors') else CURRENT)
    manifest = previous['source_manifest']
    height, width = manifest[0]['shape'][:2]
    count = previous['output_frames']
    out.mkdir(parents=True, exist_ok=False)
    producer_paths = ['probes/export_battle_review.py', 'probes/render_exposure_control.py',
                      'cadence/io.py', 'tools/playback.py', 'tools/layered.py']
    for name in producer_paths:
        path = ROOT / name
        hashes[str(path)] = file_hash(path)
        snapshot = out / 'producer' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    report = dict(status='running', quality_accepted=False, artifact_free_target_met=False,
        scope='Full-shot review: current placement interval with explicitly labeled previous camera-only remainder',
        source=str(Path(previous['source']).resolve()), source_fps=previous['source_fps'], output_fps=str(fps),
        source_manifest=manifest, input_sha256=hashes, output_frames=count,
        duration_seconds=float(Fraction(count, 1) / fps), repeats_added=False,
        loops_added=False, source_exposures_preserved=True, temporal_blending=False,
        native_comparison_resized=False, native_preview_encoding='H.264 YUV420 CRF16, not lossless',
        corrected_interval_quality='Unfinished contours and background; no full-shot correction claimed',
        current_interval_label=current_label,
        mode_counts={'current_placement_prototype': len(replacements),
                     'previous_camera_only': count - len(replacements)},
        current_output_indices=list(replacements), current_local_indices=list(replacements.values()),
        frame_ledger=[], encoder_commands={}, exports={})
    portable_width = min(width, 960)
    portable_height = round(height * portable_width / width)
    portable_height += portable_height % 2
    sizes = {'comparison-native.mp4': (width * 2, height + HEADER_HEIGHT),
             'comparison.mp4': (portable_width * 2, portable_height + HEADER_HEIGHT),
             'candidate-preview.mp4': (width, height + HEADER_HEIGHT)}
    processes, decoders = [], {}
    try:
        for name, size in sizes.items():
            process, command = start_encoder(out / name, size, fps, rgb=False)
            processes.append(process)
            report['encoder_commands'][name] = command
        decoders = {name: decoded_frames(path, fps, metadata[name]) for name, path in paths.items()}
        old_donor, live_source = None, None
        for index, ledger in enumerate(previous['frame_ledger']):
            original = next(decoders['source'])
            result = next(decoders['previous'])
            replaced = index in replacements
            if replaced:
                result = next(decoders['current'])
            donor = ledger['donor']
            if donor != old_donor:
                item = manifest[donor]
                raw = load16(str(Path(previous['source']) / item['name']))
                if tuple(raw.shape) != tuple(item['shape']) or hashlib.sha256(raw.tobytes()).hexdigest() != item['pixel_sha256']:
                    raise ValueError('native source differs from input source manifest')
                live_source, old_donor = quantize8(raw), donor
            if not np.array_equal(original, live_source):
                raise ValueError('source playback frame does not match original exposure')
            images = panels(original, result, current=replaced, index=index, fps=fps,
                            source_time=ledger['source_time'], current_label=current_label)
            for process, pixels in zip(processes, images):
                process.stdin.write(pixels.tobytes())
            report['frame_ledger'].append(dict(output=index, source_time=ledger['source_time'], donor=donor,
                mode='current_placement_prototype' if replaced else 'previous_camera_only',
                current_local_output=replacements.get(index)))
            if index in (0, min(replacements), max(replacements), count // 2, count - 1):
                if not cv2.imwrite(str(out / ('review-%05d.png' % index)), images[1]):
                    raise IOError('review image write failed')
            if index % 30 == 0:
                print('packaged %d/%d' % (index + 1, count), flush=True)
        for name, decoder in decoders.items():
            if next(decoder, None) is not None:
                raise ValueError('unconsumed input frames: ' + name)
        finish_encoders(processes)
        processes.clear()
        for name in sizes:
            report['exports'][name] = verify_video(out / name, fps, count)
            print('decoded and verified ' + name, flush=True)
        report['mode_segments'] = []
        for row in report['frame_ledger']:
            if not report['mode_segments'] or report['mode_segments'][-1]['mode'] != row['mode']:
                report['mode_segments'].append(dict(mode=row['mode'], first_output=row['output'],
                                                   last_output=row['output']))
            else:
                report['mode_segments'][-1]['last_output'] = row['output']
        for path, expected in hashes.items():
            if file_hash(path) != expected:
                raise ValueError('input or producer changed during export: ' + path)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        for decoder in decoders.values():
            decoder.close()
        if processes:
            finish_encoders(processes)
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy'))
    parser.add_argument('--current', type=Path, default=Path('work/video-review/battle-placement-atlas-global-v1'))
    parser.add_argument('--out', type=Path, default=Path('work/video-review/battle-full-review-v1'))
    args = parser.parse_args()
    cv2.setNumThreads(4)
    produce(args.previous, args.current, args.out)


if __name__ == '__main__':
    main()
