#!/usr/bin/env python3
"""Measure independently translated drawing patches without changing rendering.

Example:
    ./py probes/probe_rigid_cel.py work/shots/street-busy --start 75 --stop 85 \
        --roi 1270,485,1400,548 --search 320,64 --out work/rigid-cel/fletching

The ROI is a diagnostic measurement, not a pipeline annotation. Matching uses
OpenCV normalized template correlation on lightly denoised luma structure;
photometric residuals are then measured independently on BGR pixels. A patch
can establish its own rigid motion, not the identity of an entire character.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.shot import Shot


def structure(image):
    """Return luma structure with grain reduced and broad lighting suppressed."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (0, 0), .7) - cv2.GaussianBlur(gray, (0, 0), 4)


def patch(image, position, size):
    """Sample a patch at fractional top-left coordinates using bilinear sampling."""
    width, height = size
    center = (float(position[0] + (width - 1) / 2), float(position[1] + (height - 1) / 2))
    return cv2.getRectSubPix(image, (width, height), center)


def match(first, second, position, size, search):
    """Find a local translation by template correlation, returning peak evidence."""
    width, height = size
    x0, y0 = np.maximum(np.floor(np.asarray(position) - search).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(np.asarray(position) + size + search).astype(int),
                        second.shape[1::-1])
    if x1 - x0 < width or y1 - y0 < height:
        raise ValueError('template no longer fits the frame')
    template = patch(structure(first), position, size)
    candidate = structure(second)[y0:y1, x0:x1]
    correlation = cv2.matchTemplate(candidate, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(correlation)
    offset = np.array(loc, float)
    for axis in (0, 1):
        x, y = loc
        index = x if axis == 0 else y
        limit = correlation.shape[1] if axis == 0 else correlation.shape[0]
        if 0 < index < limit - 1:
            values = correlation[y, x - 1:x + 2] if axis == 0 else correlation[y - 1:y + 2, x]
            denominator = float(values[0] - 2 * values[1] + values[2])
            if abs(denominator) > 1e-8:
                offset[axis] += np.clip(.5 * float(values[0] - values[2]) / denominator, -.5, .5)
    exclusion = correlation.copy()
    exclusion[max(0, loc[1] - 3):loc[1] + 4, max(0, loc[0] - 3):loc[0] + 4] = -1
    alternate = float(exclusion.max())
    target = np.array([x0, y0], float) + offset
    return target, dict(correlation=float(peak), alternate_correlation=alternate,
                       peak_margin=float(peak - alternate))


def residual(first, second, position, displacement, size):
    """Measure RGB and edge residuals, including coherent changed pixel support.

    Consistency means a maximum-channel residual below three luma levels after
    mild denoising. It is an inspectable fixed threshold, not a redraw verdict.
    """
    a = patch(first, position, size)
    b = patch(second, np.asarray(position) + displacement, size)
    a = cv2.GaussianBlur(a, (0, 0), .65)
    b = cv2.GaussianBlur(b, (0, 0), .65)
    absolute = np.abs(a - b)
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = np.hypot(gx, gy) > max(8, float(np.percentile(np.hypot(gx, gy), 65)))
    maximum = absolute.max(axis=2)
    consistent = maximum < 3
    return dict(mae=float(absolute.mean()), p90=float(np.percentile(maximum, 90)),
                edge_mae=float(absolute[edges].mean()) if edges.any() else None,
                consistent_fraction=float(consistent.mean()),
                consistent_edge_fraction=float(consistent[edges].mean()) if edges.any() else None), a, b


def affine_residual(first, second):
    """Test whether affine geometry explains a failed translation comparison.

    ECC fits the same local patches with extra geometric freedom. Its residual
    still includes changing background inside the ROI, so it cannot prove that
    an entire object redrew. The alignment sheet supplies the visual control.
    """
    size = first.shape[1::-1]
    matrix = np.eye(2, 3, dtype=np.float32)
    try:
        correlation, matrix = cv2.findTransformECC(
            structure(first), structure(second), matrix, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-6), None, 3)
    except cv2.error:
        return dict(status='fit_failed')
    aligned = cv2.warpAffine(second, matrix, size,
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    keep = np.zeros(first.shape[:2], bool)
    margin = min(5, min(size) // 4)
    keep[margin:-margin, margin:-margin] = True
    return dict(status='measured', correlation=float(correlation), matrix=matrix.tolist(),
                mae=float(np.abs(first - aligned)[keep].mean()))


def probe(shot, start, stop, roi, search, motion=None):
    """Track an ROI, returning pair measurements and source/aligned/difference strips."""
    x0, y0, x1, y1 = roi
    size = (x1 - x0, y1 - y0)
    if min(size) < 8 or min(x0, y0) < 0 or x1 > shot.w or y1 > shot.h:
        raise ValueError('ROI must fit inside the source and be at least 8 pixels wide and high')
    if not 0 <= start < stop < shot.n:
        raise ValueError('start and stop must name a nonempty source interval')
    position = np.array([x0, y0], float)
    rows, strips = [], []
    first = shot.bgr(start).astype(np.float32) / 257
    for index in range(start, stop):
        second = shot.bgr(index + 1).astype(np.float32) / 257
        target, confidence = match(first, second, position, size, np.asarray(search))
        displacement = target - position
        fitted, source, aligned = residual(first, second, position, displacement, size)
        held, _, _ = residual(first, second, position, np.zeros(2), size)
        row = dict(source=index, source_roi_origin=position.tolist(),
                   next_roi_origin=target.tolist(), translation=displacement.tolist(),
                   **confidence, translated=fitted, screen_held=held)
        row['affine'] = affine_residual(patch(first, position, size), patch(second, target, size))
        if motion is not None:
            camera, _, _ = residual(first, second, position, motion[index + 1] - motion[index], size)
            row['camera_held'] = camera
        difference = np.abs(source - aligned) * 6
        strip = np.clip(np.hstack([source, aligned, difference]), 0, 255).astype(np.uint8)
        label = np.zeros((28, strip.shape[1], 3), np.uint8)
        cv2.putText(label, '%d>%d: dx %.2f dy %.2f NCC %.3f' %
                    (index, index + 1, *displacement, confidence['correlation']), (4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
        strips.append(np.vstack([label, strip]))
        rows.append(row)
        position, first = target, second
    return rows, np.vstack(strips)


def main():
    """Write measurements and an inspection sheet for a caller-selected source patch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', type=Path)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--stop', type=int, required=True)
    parser.add_argument('--roi', required=True, help='source coordinates x0,y0,x1,y1')
    parser.add_argument('--search', default='160,96', help='maximum x,y displacement per source pair')
    parser.add_argument('--motion', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    roi = tuple(int(value) for value in args.roi.split(','))
    search = tuple(int(value) for value in args.search.split(','))
    if len(roi) != 4 or len(search) != 2 or min(search) < 1:
        parser.error('ROI requires four coordinates and search requires two positive distances')
    shot = Shot(str(args.shot))
    motion = None
    if args.motion:
        motion = np.asarray(json.loads(args.motion.read_text())['positions'], np.float64)
        if motion.ndim == 3:
            motion = motion[0]
    rows, sheet = probe(shot, args.start, args.stop, roi, search, motion)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'measurements.json').write_text(json.dumps(dict(
        source=str(args.shot), start=args.start, stop=args.stop, roi=roi,
        units='source-resolution pixels; residual in 8-bit BGR levels', pairs=rows), indent=2) + '\n')
    if not cv2.imwrite(str(args.out / 'alignment.png'), sheet):
        raise IOError('could not write alignment sheet')
    for row in rows:
        print('%d>%d dx=%8.3f dy=%7.3f ncc=%.3f edge_mae=%.3f edge_match=%.3f hold_mae=%.3f'
              % (row['source'], row['source'] + 1, *row['translation'], row['correlation'],
                 row['translated']['edge_mae'] or 0, row['translated']['consistent_edge_fraction'] or 0,
                 row['screen_held']['mae']))


if __name__ == '__main__':
    main()
