#!/usr/bin/env python3
"""Export a fixed observed viewport, not a reconstructed full-frame border.

The rectangle depends exclusively on camera sampling coverage over the complete
clip. It is constant in time; RGB is neither consulted for the trim nor resized
in the native output. This explicitly sacrifices field of view, never invents it.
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
from cadence.camera import CameraPath
from probes.render_exposure_control import start_encoder, verify_video
from tools.layered import finish_encoders


def common_coverage(shape, matrices):
    height, width = shape
    if min(shape) < 2:
        raise ValueError('nonempty image geometry required')
    matrices = np.asarray(matrices, np.float64)
    CameraPath.from_matrices(matrices)
    ones = np.ones(shape, np.float32)
    common = np.ones(shape, bool)
    for matrix in matrices:
        common &= cv2.warpAffine(ones, matrix[:2], (width, height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) == 1
    return common


def largest_valid_rectangle(valid):
    """Largest all-valid, even-sized rectangle; deterministic top/left tie break."""
    valid = np.asarray(valid)
    if valid.ndim != 2 or valid.dtype != bool or min(valid.shape) < 2:
        raise ValueError('boolean image coverage required')
    heights = np.zeros(valid.shape[1], np.int32)
    best, area = None, 0
    for y, row in enumerate(valid):
        heights = (heights + 1) * row
        stack = []
        for x in range(len(heights) + 1):
            level = int(heights[x]) if x < len(heights) else 0
            left = x
            while stack and stack[-1][1] > level:
                start, height = stack.pop()
                width = x - start
                even_height, even_width = height - height % 2, width - width % 2
                score = even_width * even_height
                rectangle = (start, y - height + 1, even_width, even_height)
                if score > area or (score == area and score and
                                    (rectangle[1], rectangle[0]) < (best[1], best[0])):
                    best, area = rectangle, score
                left = start
            if not stack or stack[-1][1] < level:
                stack.append((left, level))
    if best is None:
        raise ValueError('no common even-sized observed viewport')
    return best


def trim(image, rectangle):
    x, y, width, height = rectangle
    if min(x, y) < 0 or min(width, height) < 1 or x + width > image.shape[1] or y + height > image.shape[0]:
        raise ValueError('viewport outside image')
    return np.ascontiguousarray(image[y:y + height, x:x + width])


def panel(source, candidate, margins):
    width, height = 960, round(source.shape[0] * 960 / source.shape[1])
    height += height % 2
    tiles = [cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA) for image in (source, candidate)]
    header = np.zeros((64, width * 2, 3), np.uint8)
    for x, label in [(10, 'Source | same fixed trim'), (width + 10, '60 fps camera control | same fixed trim')]:
        cv2.putText(header, label, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
    label = 'Removed L/T/R/B: %s px | fixed viewport, no generated edge pixels' % '/'.join(map(str, margins))
    cv2.putText(header, label, (10, 51), cv2.FONT_HERSHEY_SIMPLEX, .48, (225, 225, 225), 1, cv2.LINE_AA)
    return np.vstack([header, np.hstack(tiles)])


def export(run, out):
    if out.exists():
        raise ValueError('use a new output directory')
    original = json.loads((run / 'report.json').read_text())
    if (original.get('status') != 'complete' or original.get('masks_used') is not False
            or original.get('scope') != 'camera-only control, NOT recovered cels'):
        raise ValueError('expected verified whole-exposure camera control')
    height, width = original['source_manifest'][0]['shape'][:2]
    coverage = common_coverage((height, width), [row['transform'] for row in original['frame_ledger']])
    rectangle = largest_valid_rectangle(coverage)
    x, y, w, h = rectangle
    if not coverage[y:y + h, x:x + w].all():
        raise ValueError('viewport contains unavailable samples')
    margins = [x, y, width - x - w, height - y - h]
    out.mkdir(parents=True)
    producers = ['probes/export_valid_viewport.py', 'probes/render_exposure_control.py',
                 'cadence/camera.py', 'tools/layered.py', 'tools/playback.py']
    hashes = {}
    for name in producers:
        data = (ROOT / name).read_bytes()
        target = out / 'producer' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    fps = Fraction(original['output_fps'])
    report = dict(status='running', scope='fixed viewport viewing option, not full-frame reconstruction',
                  source_run=str(run.resolve()), source_report_sha256=hashlib.sha256((run / 'report.json').read_bytes()).hexdigest(),
                  rectangle_xywh=list(rectangle), removed_left_top_right_bottom=margins,
                  retained_area_fraction=w * h / (width * height), geometry_only_selection=True,
                  full_field_of_view_preserved=False, viewport_resized=False, viewport_time_varying=False,
                  retained_viewport_pixels_preserved=True, output_fps=str(fps), output_frames=original['output_frames'],
                  independent_character_motion_recovered=False, quality_accepted=False,
                  precision='exact crop of rendered RGB8; compatibility previews are separately lossy',
                  code_sha256=hashes, exports={})
    processes, opened = [], []
    try:
        decoded, input_digests = [], [hashlib.sha256(), hashlib.sha256()]
        for name in ['source-rgb8.mp4', 'candidate-rgb8.mp4']:
            path = run / name
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != original['exports'][name]['file_sha256']:
                    raise ValueError('input video differs from completed run')
            container = av.open(str(path))
            opened.append(container)
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 4
            decoded.append(iter(container.decode(stream)))
        preview_panel = panel(np.zeros((h, w, 3), np.uint8), np.zeros((h, w, 3), np.uint8), margins)
        commands = {}
        for name, size, rgb in [('candidate-rgb8.mp4', (w, h), True),
                                ('candidate-preview.mp4', (w, h), False),
                                ('comparison.mp4', preview_panel.shape[1::-1], False)]:
            process, commands[name] = start_encoder(out / name, size, fps, rgb=rgb)
            processes.append(process)
        report['encoder_commands'] = commands
        expected = hashlib.sha256()
        for index in range(original['output_frames']):
            images = []
            for decoder, digest in zip(decoded, input_digests):
                frame = next(decoder)
                if frame.pts is None or frame.pts * frame.time_base != index / fps:
                    raise ValueError('input timing mismatch')
                image = frame.to_ndarray(format='bgr24')
                digest.update(image.tobytes())
                images.append(trim(image, rectangle))
            source, candidate = images
            expected.update(candidate.tobytes())
            comparison = panel(source, candidate, margins)
            for process, pixels in zip(processes, (candidate, candidate, comparison)):
                process.stdin.write(pixels.tobytes())
            if index in (10, 100, 200):
                if not cv2.imwrite(str(out / ('review-%05d.png' % index)), comparison):
                    raise IOError('review image write failed')
            if index % 60 == 0:
                print('fixed viewport %d/%d' % (index, original['output_frames']), flush=True)
        for decoder in decoded:
            if next(decoder, None) is not None:
                raise ValueError('input has extra frames')
        for name, digest in zip(['source-rgb8.mp4', 'candidate-rgb8.mp4'], input_digests):
            if digest.hexdigest() != original['exports'][name]['decoded_pixel_sha256']:
                raise ValueError('input decoded pixels differ')
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        for container in opened:
            container.close()
        try:
            finish_encoders(processes)
        except BaseException as error:
            report.update(status='failed', error=str(error))
            raise
        finally:
            (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    try:
        for name in ['candidate-rgb8.mp4', 'candidate-preview.mp4', 'comparison.mp4']:
            report['exports'][name] = verify_video(out / name, fps, original['output_frames'],
                                                  expected.hexdigest() if name == 'candidate-rgb8.mp4' else None)
        for name, expected_hash in hashes.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected_hash:
                raise ValueError('producer changed during run: ' + name)
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    report = export(args.run, args.out)
    print(json.dumps({key: report[key] for key in ['status', 'rectangle_xywh', 'removed_left_top_right_bottom']}, indent=2))


if __name__ == '__main__':
    main()
