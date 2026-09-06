"""Native fixed-window placement controls, not composited character cutouts.

Each corrected view moves one complete source raster according to a declared
local-reference track, then takes a fixed crop. Surrounding background therefore
moves with that raster too. These clips isolate placement; they cannot establish
silhouette, matte, occlusion, or full-frame reconstruction quality.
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
from cadence.placement import placement_at, source_registration
from probes.render_exposure_control import render_exposure, start_encoder, verify_video
from tools.layered import finish_encoders
from tools.playback import quantize8


# Explicit evaluation windows shared by every stage and time, never masks.
VIEWS = [('right', (1310, 505, 510, 300)), ('left_main', (70, 415, 510, 300))]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def corrected_exposure(images, group, source_time):
    """Choose held artwork independently of continuous local-reference placement."""
    drawing, registration = source_registration(group, source_time)
    donor = int(group['exposure_times'][drawing])
    desired = placement_at(group, source_time)
    transform = registration.copy()
    transform[:2, 2] += desired
    pixels, valid = render_exposure(images[donor], transform)
    return pixels, valid, dict(donor=donor, drawing_index=drawing,
                              desired_position_xy=desired.tolist(),
                              observed_position_xy=(-registration[:2, 2]).tolist(),
                              transform=transform.tolist())


def fixed_crop(image, rectangle):
    x, y, width, height = rectangle
    if min(x, y) < 0 or min(width, height) < 1 or x + width > image.shape[1] or y + height > image.shape[0]:
        raise ValueError('fixed evaluation view must fit the raster')
    return np.ascontiguousarray(image[y:y + height, x:x + width])


def comparison_panel(views, source_time, original_output, *, repetition=None):
    height, width = views[0][0].shape[:2]
    if any(image.shape != (height, width, 3) for row in views for image in row):
        raise ValueError('comparison views need identical native crop dimensions')
    panel = np.zeros((78 + len(views) * (height + 28), width * 3, 3), np.uint8)
    title = 'Placement-only fixed crops | no matte or background reconstruction claim'
    cv2.putText(panel, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .53, (240, 240, 240), 1, cv2.LINE_AA)
    text = 'Source %.3f | original output %d | first interval uses declared continuity' % (float(source_time), original_output)
    if repetition is not None:
        text += ' | replay %d' % repetition
    cv2.putText(panel, text, (10, 47), cv2.FONT_HERSHEY_SIMPLEX, .43, (225, 225, 225), 1, cv2.LINE_AA)
    for column, title in enumerate(('Source exposures', 'Previous camera-only control', 'Registered drawing placement')):
        cv2.putText(panel, title, (column * width + 10, 70), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
    for row_index, images in enumerate(views):
        top = 78 + row_index * (height + 28)
        label = 'Right head' if row_index == 0 else 'Left head / combined artwork reference'
        cv2.putText(panel, label, (10, top + 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
        for column, image in enumerate(images):
            panel[top + 28:top + 28 + height, column * width:(column + 1) * width] = image
    return panel


def export(source, old_run, placement_run, out, *, repeats=6):
    if out.exists() or not isinstance(repeats, int) or repeats < 1:
        raise ValueError('new output directory and positive integer repeat count required')
    old = json.loads((old_run / 'report.json').read_text())
    placement = json.loads((placement_run / 'report.json').read_text())
    if old.get('status') != 'complete' or old.get('scope') != 'camera-only control, NOT recovered cels':
        raise ValueError('completed original camera-only run required')
    groups = {group['name']:group for group in placement['groups']}
    first, last = placement['valid_interval_source_units']
    chosen = [row for row in old['frame_ledger'] if first <= Fraction(row['source_time']) <= last]
    if not chosen or any(b['output'] != a['output'] + 1 for a, b in zip(chosen[:-1], chosen[1:])):
        raise ValueError('placement interval must intersect a contiguous output range')
    if Fraction(old['output_fps']) != 60:
        raise ValueError('this viewing control expects the actual60fps baseline')
    for name, expected in placement['artifact_sha256'].items():
        if sha(placement_run / name) != expected:
            raise ValueError('placement artifact differs from report')
    old_video = old_run / 'candidate-rgb8.mp4'
    if sha(old_video) != old['exports']['candidate-rgb8.mp4']['file_sha256']:
        raise ValueError('original control video bytes differ')
    source_ids = {row['donor'] for row in chosen}
    source_ids.update(int(time) for name, _ in VIEWS for time in groups[name]['exposure_times'])
    images, manifest = {}, []
    for index in sorted(source_ids):
        item = old['source_manifest'][index]
        path = source / item['name']
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if (raw is None or raw.dtype != np.uint16 or list(raw.shape) != item['shape']
                or hashlib.sha256(raw.tobytes()).hexdigest() != item['pixel_sha256']):
            raise ValueError('raw source pixels differ from baseline')
        images[index] = raw
        manifest.append(dict(source=index, **item))
    out.mkdir(parents=True)
    frame_lookup = {row['output']:row for row in chosen}
    source_frames, previous_frames, corrected_frames, panels, ledger = [], [], [], [], []
    with av.open(str(old_video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts * frame.time_base != Fraction(index, 60):
                raise ValueError('original control timestamp mismatch')
            if index in frame_lookup:
                old_pixels = frame.to_ndarray(format='bgr24')
                row = frame_lookup[index]
                source_time = Fraction(row['source_time'])
                source_pixels = quantize8(images[row['donor']])
                view_rows, corrections = [], []
                for name, rectangle in VIEWS:
                    corrected, valid, evidence = corrected_exposure(images, groups[name], float(source_time))
                    if not fixed_crop(valid, rectangle).all():
                        raise ValueError('corrected evaluation crop contains unavailable samples')
                    view_rows.append([fixed_crop(image, rectangle) for image in (source_pixels, old_pixels, corrected)])
                    corrections.append(dict(group=name, evaluation_view_xywh=list(rectangle), **evidence))
                source_frames.append(np.vstack([views[0] for views in view_rows]))
                previous_frames.append(np.vstack([views[1] for views in view_rows]))
                corrected_frames.append(np.vstack([views[2] for views in view_rows]))
                panels.append(comparison_panel(view_rows, source_time, index))
                ledger.append(dict(output=len(ledger), original_output=index, source_time=str(source_time),
                                   original_donor=row['donor'], corrections=corrections))
            if index >= chosen[-1]['output']:
                break
    if len(ledger) != len(chosen):
        raise ValueError('original video truncated before evaluation range')
    arrays = {'source-rgb8.mp4':source_frames, 'previous-rgb8.mp4':previous_frames,
              'candidate-rgb8.mp4':corrected_frames, 'candidate-preview.mp4':corrected_frames,
              'comparison.mp4':panels}
    loop = []
    for repeat in range(1, repeats + 1):
        separator = np.zeros_like(panels[0])
        cv2.putText(separator, 'REPLAY %d/%d | short measured interval restarts' % (repeat, repeats),
                    (60, separator.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, .8, (245, 245, 245), 2, cv2.LINE_AA)
        loop.extend([separator] * 12)
        for panel in panels:
            copy = panel.copy()
            cv2.putText(copy, 'Replay %d/%d' % (repeat, repeats), (copy.shape[1] - 170, 23),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
            loop.append(copy)
    arrays['comparison-loop.mp4'] = loop
    report = dict(status='running', scope='Native placement-only fixed crops, not a decomposed frame.',
                  quality_accepted=False, contour_quality_tested=False, background_reconstructed=False,
                  whole_source_raster_moves_with_each_reference=True,
                  interpretation='Surrounding pixels move with each patch; do not infer matte quality from intact raster warps.',
                  fixed_evaluation_views=[dict(group=name, rectangle_xywh=list(box)) for name, box in VIEWS],
                  source_manifest=manifest, frame_ledger=ledger, output_fps='60', output_frames=len(ledger),
                  source_time_range=[ledger[0]['source_time'], ledger[-1]['source_time']],
                  placement_report_sha256=sha(placement_run / 'report.json'),
                  old_report_sha256=sha(old_run / 'report.json'), old_video_sha256=sha(old_video),
                  repeated_review_loop=dict(repeats=repeats, separator_frames=12, frames=len(loop)),
                  exports={}, encoder_commands={}, code_sha256={})
    for name in ['probes/render_placement_crops.py', 'cadence/placement.py', 'probes/render_exposure_control.py',
                 'tools/layered.py', 'tools/playback.py']:
        report['code_sha256'][name] = sha(ROOT / name)
        target = out / 'producer' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    try:
        for name, frames in arrays.items():
            rgb = name.endswith('-rgb8.mp4')
            encoder, command = start_encoder(out / name, frames[0].shape[1::-1], Fraction(60), rgb=rgb)
            report['encoder_commands'][name] = command
            expected = hashlib.sha256()
            try:
                for pixels in frames:
                    encoder.stdin.write(pixels.tobytes())
                    expected.update(pixels.tobytes())
            finally:
                finish_encoders([encoder])
            report['exports'][name] = verify_video(out / name, Fraction(60), len(frames),
                                                   expected.hexdigest() if rgb else None)
            print(name, 'verified', len(frames), 'frames', flush=True)
        for index in (0, len(panels) // 2, len(panels) - 1):
            if not cv2.imwrite(str(out / f'review-{index:05d}.png'), panels[index]):
                raise IOError('review sheet write failed')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('old_run', type=Path)
    parser.add_argument('placement_run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--repeats', type=int, default=6)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    export(args.source, args.old_run, args.placement_run, args.out, repeats=args.repeats)


if __name__ == '__main__':
    main()
