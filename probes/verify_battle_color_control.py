#!/usr/bin/env python3
"""Independently compare decoded battle color-control RGB and retained support."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_crop(path, before, after, roi):
    x, y, w, h = roi
    result = np.zeros((h + 24, 2*w, 3), np.uint8)
    result[24:, :w] = before[y:y+h, x:x+w]
    result[24:, w:] = after[y:y+h, x:x+w]
    for offset, label in ((0, 'Previous decoded RGB'), (w, 'Color control decoded RGB')):
        cv2.putText(result, label, (offset+5, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (230, 230, 230), 1)
    cv2.imwrite(str(path), result)


def verify(before, after):
    reports = [json.loads((directory / 'report.json').read_text()) for directory in (before, after)]
    if any(report['status'] != 'complete' for report in reports):
        raise ValueError('both video runs must be complete')
    if reports[0]['output_frames'] != reports[1]['output_frames']:
        raise ValueError('different output counts')
    input_hashes = reports[1]['input_sha256']
    for name, expected in reports[0]['input_sha256'].items():
        if input_hashes.get(name) != expected:
            raise ValueError('original source-bound input differs: ' + name)
    for name, expected in input_hashes.items():
        if sha(name) != expected:
            raise ValueError('input artifact changed: ' + name)
    for directory, report in zip((before, after), reports):
        for name, expected in report['code_sha256'].items():
            if sha(directory / 'producer' / name) != expected:
                raise ValueError('producer snapshot differs: ' + name)
        if sha(directory / 'candidate-rgb8.mp4') != report['exports']['candidate-rgb8.mp4']['file_sha256']:
            raise ValueError('video differs from completed producer')
    compared_fields = ('source_manifest', 'camera', 'placement_assumptions', 'frame_layer_names',
                       'source_fps', 'output_fps', 'start_source_time', 'global_output_clock',
                       'contour_coverage', 'background', 'reference_atlas')
    if any(reports[0][key] != reports[1][key] for key in compared_fields):
        raise ValueError('control changed geometry, placement, source, coverage or background')
    ledgers = [report['frame_ledger'] for report in reports]
    ledger_fields = ('source_time', 'donor', 'drawing_indices', 'transforms',
                     'direct_background_donor_counts', 'unknown_pixels')
    if any(a[key] != b[key] for a, b in zip(*ledgers) for key in ledger_fields):
        raise ValueError('control changed declared frame geometry, donors or unknown count')
    targets = (0, 3, 6, 12, 22)
    points = {'left_sky_halo': (280, 450), 'central_left_glow': (855, 768), 'right_body_trail': (1611, 1003)}
    audit = dict(status='running', quality_accepted=False, artifact_free_target_met=False,
                 before=str(before.resolve()), after=str(after.resolve()),
                 verified_input_sha256=input_hashes, verified_invariant_fields=list(compared_fields),
                 verified_ledger_invariants_all_frames=list(ledger_fields),
                 script_sha256=sha(__file__), report_sha256=[sha(directory / 'report.json') for directory in (before, after)],
                 frames=[], points_output_6={})
    caps = [cv2.VideoCapture(str(directory / 'candidate-rgb8.mp4')) for directory in (before, after)]
    digests = [hashlib.sha256(), hashlib.sha256()]
    for frame in range(reports[0]['output_frames']):
        pixels = []
        for cap, digest in zip(caps, digests):
            ok, image = cap.read()
            if not ok or image.shape != (1080, 1920, 3):
                raise ValueError('native candidate decode failed')
            digest.update(image.tobytes())
            pixels.append(image)
        delta = np.abs(pixels[1].astype(np.int16) - pixels[0].astype(np.int16))
        changed = delta.any(axis=2)
        item = dict(output=frame, changed_rgb_pixels=int(changed.sum()), maximum_channel_delta=int(delta.max()))
        if frame in targets:
            masks = [cv2.imread(str(directory / f'unknown-{frame:03d}.png'), cv2.IMREAD_GRAYSCALE)
                     for directory in (before, after)]
            if any(mask is None or mask.shape != (1080, 1920) for mask in masks):
                raise ValueError('missing native unknown-mask observation')
            if any(not np.isin(mask, [0, 255]).all() for mask in masks):
                raise ValueError('unknown masks are not binary')
            known = masks[0] == 0
            item.update(unknown_masks_bit_exact=bool(np.array_equal(*masks)),
                        before_known_pixels=int(known.sum()),
                        previously_known_changed_pixels=int((changed & known).sum()),
                        previously_known_maximum_channel_delta=int(delta[known].max()),
                        mask_sha256=[sha(directory / f'unknown-{frame:03d}.png') for directory in (before, after)])
            if not item['unknown_masks_bit_exact'] or item['previously_known_changed_pixels']:
                raise ValueError('unknown mask or previously known RGB changed')
            if any(int((mask != 0).sum()) != ledger[frame]['unknown_pixels'] for mask, ledger in zip(masks, ledgers)):
                raise ValueError('observed unknown mask disagrees with frame ledger')
        if frame == 6:
            for name, (x, y) in points.items():
                audit['points_output_6'][name] = dict(xy=[x, y], before_bgr=pixels[0][y, x].tolist(),
                    after_bgr=pixels[1][y, x].tolist(), before_known=bool(masks[0][y, x] == 0),
                    after_known=bool(masks[1][y, x] == 0))
            for name, roi in [('left-head', (180,400,300,280)), ('central-left', (740,600,320,400)),
                              ('right-rear', (1600,560,320,450))]:
                write_crop(after / f'verification-output-006-{name}.png', *pixels, roi)
        audit['frames'].append(item)
    for cap in caps:
        if cap.read()[0]:
            raise ValueError('unexpected extra video frame')
        cap.release()
    for digest, report in zip(digests, reports):
        if digest.hexdigest() != report['exports']['candidate-rgb8.mp4']['decoded_pixel_sha256']:
            raise ValueError('decoded RGB stream differs from producer checksum')
    audit.update(status='complete', decoded_bgr_sha256=[digest.hexdigest() for digest in digests],
                 all_sampled_previously_known_rgb_unchanged=True, all_sampled_unknown_masks_unchanged=True,
                 all_frame_ledger_unknown_counts_unchanged=True,
                 visual_review_required=True, overall_quality='Not accepted: remaining contour and background gaps require visual inspection')
    (after / 'verification.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({key: audit[key] for key in ('status', 'all_sampled_previously_known_rgb_unchanged',
        'all_sampled_unknown_masks_unchanged', 'all_frame_ledger_unknown_counts_unchanged', 'points_output_6')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    verify(args.before, args.after)
