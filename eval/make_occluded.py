#!/usr/bin/env python3
"""Manufacture ground truth on real footage by covering it ourselves.

    ./py eval/make_occluded.py <shot-dir> <out-dir> [--mode sweep] [--seed 0]

There is no ground truth background for a real anime shot: nobody shipped us the painting without
the characters on it. So we make some. Take a real shot, paste an opaque occluder over it, and
keep the untouched originals. Now we know EXACTLY what is behind the occluder in every frame,
because we put it there, and a plate builder fed the occluded copy can be scored against the
original pixels it never saw.

This is the one test in the project that cannot be satisfied by a broken implementation. A
builder that quietly passes its input through returns the occluder itself and scores near zero.
A builder that misregisters by half a pixel loses measurable dB on the edges. A builder that
invents plausible texture scores worse than one that copies the right pixels from another frame,
which is the ranking this project wants.

MODES, which differ in what evidence they leave:
  sweep      the occluder travels across the frame, so every covered background pixel is
             uncovered in some other frame. Everything is recoverable. This is the main test.
  static-bg  the occluder is pinned to the BACKGROUND and rides the camera, so the pixels behind
             it are never revealed in the whole shot. Nothing is recoverable, and the correct
             answer is to report unknown. A builder that fills this region with anything at all
             is inventing pixels, which this project forbids.
  static-cam the occluder is pinned to the FRAME while the camera pans, so it covers different
             background over time: recoverable, but only from frames far apart in time, which
             stresses long range registration rather than neighbour frames.

The occluder is drawn to have anime statistics, flat colour fills inside a hard dark outline,
because a soft or noisy blob would make the recovery boundary easier than a real character does.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.io import frame_names, load16, save16   # noqa: E402


def occluder_sprite(w, h, rng):
    """Flat colour fills inside a hard outline, on an alpha of 0 or 65535 only."""
    spr = np.zeros((h, w, 3), np.uint16)
    alpha = np.zeros((h, w), np.uint8)
    cx, cy = w // 2, h // 2
    body = (int(rng.integers(40, 210)), int(rng.integers(40, 210)), int(rng.integers(40, 210)))
    head = (int(rng.integers(40, 210)), int(rng.integers(40, 210)), int(rng.integers(40, 210)))
    cv2.ellipse(alpha, (cx, int(h * 0.62)), (int(w * 0.40), int(h * 0.36)), 0, 0, 360, 255, -1)
    cv2.ellipse(alpha, (cx, int(h * 0.22)), (int(w * 0.27), int(h * 0.20)), 0, 0, 360, 255, -1)
    cv2.rectangle(alpha, (int(w * 0.30), int(h * 0.20)), (int(w * 0.70), int(h * 0.70)), 255, -1)
    body16 = tuple(int(c) * 257 for c in body)
    head16 = tuple(int(c) * 257 for c in head)
    spr[:] = body16
    cv2.ellipse(spr, (cx, int(h * 0.22)), (int(w * 0.27), int(h * 0.20)), 0, 0, 360, head16, -1)
    # hard ink outline, the feature that makes a character boundary hard to recover
    edge = cv2.morphologyEx(alpha, cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
    spr[edge > 0] = (6000, 6000, 7000)
    return spr, alpha > 0


def camera_track(shot_dir, names):
    """Per frame translation of the dominant plane, used only to pin an occluder to it."""
    acc = [(0.0, 0.0)]
    prev = None
    win = None
    for nm in names:
        g = cv2.cvtColor(load16(os.path.join(shot_dir, nm)).astype(np.float32) / 65535.0,
                         cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float64)
        if win is None:
            win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_64F)
        if prev is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
            acc.append((acc[-1][0] + dx * 4.0, acc[-1][1] + dy * 4.0))
        prev = g
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('out')
    ap.add_argument('--mode', choices=('sweep', 'static-bg', 'static-cam'), default='sweep')
    ap.add_argument('--width', type=int, default=280)
    ap.add_argument('--height', type=int, default=460)
    ap.add_argument('--speed', type=float, default=14.0, help='sweep px per frame, frame coords')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    names = frame_names(args.shot)
    if not names:
        sys.exit('no frames in %s' % args.shot)
    rng = np.random.default_rng(args.seed)
    spr, sal = occluder_sprite(args.width, args.height, rng)

    first = load16(os.path.join(args.shot, names[0]))
    H, W = first.shape[:2]
    track = camera_track(args.shot, names) if args.mode == 'static-bg' else None

    os.makedirs(os.path.join(args.out, 'frames'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'truth_mask'), exist_ok=True)

    y0 = (H - args.height) // 2
    covered_total = np.zeros((H, W), np.int32)
    placements = []
    for i, nm in enumerate(names):
        img = load16(os.path.join(args.shot, nm))
        if args.mode == 'sweep':
            x = int(round(-args.width + args.speed * i))
            y = y0
        elif args.mode == 'static-cam':
            x = (W - args.width) // 2
            y = y0
        else:
            x = int(round((W - args.width) // 2 + track[i][0]))
            y = int(round(y0 + track[i][1]))
        placements.append((int(x), int(y)))

        mask = np.zeros((H, W), bool)
        sx0, sy0 = max(0, -x), max(0, -y)
        dx0, dy0 = max(0, x), max(0, y)
        ww = min(args.width - sx0, W - dx0)
        hh = min(args.height - sy0, H - dy0)
        if ww > 0 and hh > 0:
            sub = sal[sy0:sy0 + hh, sx0:sx0 + ww]
            region = mask[dy0:dy0 + hh, dx0:dx0 + ww]
            region |= sub
            dst = img[dy0:dy0 + hh, dx0:dx0 + ww]
            src = spr[sy0:sy0 + hh, sx0:sx0 + ww]
            dst[sub] = src[sub]
        covered_total += mask
        save16(os.path.join(args.out, 'frames', nm), img)
        cv2.imwrite(os.path.join(args.out, 'truth_mask', nm),
                    (mask * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        print('\r  %d/%d' % (i + 1, len(names)), end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)

    ever = int((covered_total > 0).sum())
    meta = dict(source=os.path.abspath(args.shot), mode=args.mode, frames=len(names),
                width=args.width, height=args.height, speed=args.speed, seed=args.seed,
                placements=placements,
                pixels_ever_covered=ever,
                mean_cover_per_frame=float(covered_total.sum() / len(names) / (H * W)),
                max_frames_a_pixel_is_covered=int(covered_total.max()))
    with open(os.path.join(args.out, 'occlusion.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    print('%s [%s]: covered %.2f%% of each frame on average, worst pixel hidden for %d of %d '
          'frames' % (args.out, args.mode, 100 * meta['mean_cover_per_frame'],
                      meta['max_frames_a_pixel_is_covered'], len(names)))
    print('truth is the untouched shot at %s' % os.path.abspath(args.shot))


if __name__ == '__main__':
    main()
