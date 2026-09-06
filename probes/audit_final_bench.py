#!/usr/bin/env python3
"""Measure final synthetic tails and isolate support completion at fixed camera."""

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer
import cadence.segmentation as segmentation
from eval.bench_layered import mask_scores
from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs


def tail(values):
    return dict(mae=float(values.mean()), p99=float(np.percentile(values, 99)),
                p999=float(np.percentile(values, 99.9)), maximum=float(values.max()),
                fraction_gt10=float((values > 10).mean()),
                fraction_gt25=float((values > 25).mean()))


def label(image, name):
    result = np.full((image.shape[0] + 26, image.shape[1], 3), 24, np.uint8)
    result[26:] = np.clip(image, 0, 255).astype(np.uint8)
    cv2.putText(result, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .44,
                (235, 235, 235), 1, cv2.LINE_AA)
    return result


def run(folder):
    folder = Path(folder)
    scores = json.loads((folder / 'scores.json').read_text())
    fixture = LayeredFixture(FixtureConfig(**scores['config']))
    data = np.load(folder / 'automatic.npz')
    source = fixture.source_frames.astype(np.float32) / 257
    complete = data['output']
    camera = CameraPath.from_matrices(data['camera_matrices'])
    original = segmentation._complete_support
    try:
        segmentation._complete_support = lambda support, *args: (support, 0, 0)
        masks, diagnostics = segmentation.segment_screen(source, camera)
    finally:
        segmentation._complete_support = original
    renderer = LayeredRenderer(source, camera, masks)
    without = np.stack([renderer.render(float(t)) for t in fixture.output_times])
    truth_masks = np.stack([fixture.render(t).screen_alpha > .5 for t in fixture.source_times])
    report = dict(config=scores['config'], complete=scores['arms']['layered'],
                  without_completion=evaluate_outputs(fixture, without),
                  mask_without_completion=mask_scores(masks, truth_masks))
    added = data['screen_masks'] & ~masks
    removed = masks & ~data['screen_masks']
    report['mask_completion'] = dict(added=int(added.sum()), removed=int(removed.sum()),
                                    added_true=int((added & truth_masks).sum()),
                                    added_false=int((added & ~truth_masks).sum()))
    fractional = np.flatnonzero(np.abs(fixture.output_times - np.round(fixture.output_times)) > 1e-8)
    pixel_errors, no_errors, regions = [], [], []
    frame_details = []
    for index in fractional:
        time = float(fixture.output_times[index])
        truth = fixture.render(time)
        pixels = truth.image.astype(np.float32) / 257
        error = np.abs(complete[index] - pixels).mean(axis=2)
        no_error = np.abs(without[index] - pixels).mean(axis=2)
        count, _, stats, _ = cv2.connectedComponentsWithStats((error > 10).astype(np.uint8), 8)
        largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
        frame_details.append(dict(index=int(index), time=time, **tail(error),
                                  largest_gt10_component=largest,
                                  completion_mae_change=float((error - no_error).mean()),
                                  completion_worse_gt10=int((error - no_error > 10).sum())))
        pixel_errors.append(error)
        no_errors.append(no_error)
        regions.append(dict(background=truth.background_mask, boundary=truth.boundary_mask,
                            foreground=truth.foreground_mask,
                            observed_background=truth.background_mask & fixture.observable_background_mask(time)))
    error_stack, no_error_stack = np.stack(pixel_errors), np.stack(no_errors)
    report['tails_full_frame'] = dict(complete=tail(error_stack), without_completion=tail(no_error_stack))
    report['tails_by_truth_region'] = {}
    for region in regions[0]:
        mask = np.stack([entry[region] for entry in regions])
        report['tails_by_truth_region'][region] = dict(
            complete=tail(error_stack[mask]), without_completion=tail(no_error_stack[mask]))
    report['per_fractional_frame'] = frame_details
    worst = sorted(frame_details, key=lambda x: x['fraction_gt10'], reverse=True)[:2]
    regression = sorted(frame_details, key=lambda x: x['completion_mae_change'], reverse=True)[:2]
    report['worst_frames'] = worst
    report['completion_worst_frames'] = regression
    rows = []
    for item in worst + regression:
        index, time = item['index'], item['time']
        truth = fixture.render(time).image.astype(np.float32) / 257
        error = np.abs(complete[index] - truth).mean(axis=2)
        no_error = np.abs(without[index] - truth).mean(axis=2)
        heat = cv2.applyColorMap(np.clip(error * 5, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        change = np.zeros_like(truth)
        change[:, :, 2] = np.clip((error - no_error) * 10, 0, 255)
        change[:, :, 1] = np.clip((no_error - error) * 10, 0, 255)
        rows.append(np.concatenate([label(truth, 'truth t=%.1f' % time),
                                    label(complete[index], 'completed support'),
                                    label(without[index], 'without completion'),
                                    label(heat, 'absolute error x5'),
                                    label(change, 'completion worse red / better green')], axis=1))
    cv2.imwrite(str(folder / 'tail-completion-contact-sheet.png'), np.concatenate(rows, axis=0))
    np.savez_compressed(folder / 'completion-ab.npz', without=without, screen_masks_without=masks)
    probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                            '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames',
                            '-of', 'json', str(folder / 'comparison.mp4')],
                           check=True, capture_output=True, text=True)
    report['video'] = json.loads(probe.stdout)
    capture = cv2.VideoCapture(str(folder / 'comparison.mp4'))
    first, previous, motion, decoded = None, None, [], 0
    while True:
        success, frame = capture.read()
        if not success:
            break
        if first is None:
            first = frame
        if previous is not None:
            motion.append(float(np.abs(frame.astype(np.float32) - previous).mean()))
        previous = frame.astype(np.float32)
        decoded += 1
    capture.release()
    report['video'].update(decoded_frames=decoded, first_frame_std=float(first.std()),
                           mean_frame_change=float(np.mean(motion)))
    (folder / 'tail-completion-scores.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(folder.name, json.dumps(dict(
        full_tails=report['tails_full_frame'],
        complete_boundary=report['complete']['boundary_mae'],
        without_boundary=report['without_completion']['boundary_mae'],
        complete_all=report['complete']['all_mae'],
        without_all=report['without_completion']['all_mae'],
        complete_mask_iou=report['complete']['mask']['iou'],
        without_mask_iou=report['mask_without_completion']['iou'],
        mask_completion=report['mask_completion'], worst=worst,
        completion_worst=regression, video=report['video'])), flush=True)


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        run(folder)
