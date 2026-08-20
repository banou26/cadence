#!/usr/bin/env python3
"""Recover a shot's background plate and write it in the contract the scoreboard reads.

    ./py tools/plate.py <shot-dir> <out-dir> [--motion work/motion] [--force]

Writes, per frame:
    <out>/f%05d.png            the background, 16 bit, this frame's camera coordinates
    <out>/unknown/f%05d.png    255 where NO frame of this shot ever observed the background
    <out>/provenance/f%05d.png 16 bit, the source frame number each pixel came from

Refuses to run unless the registration passed its independent gate, because a plate built on a
registration that is quietly wrong is worse than no plate: it looks like a picture, so nobody
checks it again. Pass --force to build one anyway for diagnosis.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.shot import Shot                       # noqa: E402
from cadence import plate as P                      # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('out')
    ap.add_argument('--motion', default='work/motion')
    ap.add_argument('--stride', type=int, default=2,
                    help='frames sampled for the agreement analysis')
    ap.add_argument('--trust-shrink', type=int, default=8,
                    help='px to shrink the trusted background region by')
    ap.add_argument('--min-spaced', type=int, default=3,
                    help='independent observations required to call a pixel known')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--ignore-labels', action='store_true',
                    help='ignore the registration occlusion evidence, for comparison')
    args = ap.parse_args()

    t0 = time.time()
    shot = Shot(args.shot)
    mp = os.path.join(args.motion, shot.tag, 'motion.json')
    if not os.path.exists(mp):
        sys.exit('no registration at %s: run tools/motion.py on this shot first' % mp)
    m = json.load(open(mp))
    if m.get('refused'):
        sys.exit('this shot was refused by registration: %s' % m['refused'])
    if len(m['planes']) != 1:
        sys.exit('this shot has %d background planes. Plate recovery for multi plane shots is '
                 'not built yet, and guessing would put one painting where another belongs.'
                 % len(m['planes']))
    pl = m['planes'][0]
    if pl['verdict'] != 'PASS' and not args.force:
        sys.exit('registration gate says %s at %.3f px. Refusing to build a plate on it; pass '
                 '--force to look at it anyway.' % (pl['verdict'], pl['gate_c']))

    positions = np.array(m['positions'][0], np.float64)
    maes = [p[0]['mae'] for p in m['per_pair'] if p[0]['mae'] == p[0]['mae']]
    # The frame to frame noise, measured on this shot's own aligned background. A Gaussian's mean
    # absolute deviation is sqrt(2/pi) of its sigma, so this converts the residual we already
    # measured during registration into the scale the agreement window is expressed in.
    sigma_pair = float(np.median(maes)) * 1.2533
    print('%s: %d frames, %d px of camera travel, noise scale %.2f luma levels'
          % (shot.tag, shot.n, pl['total_travel'], sigma_pair))

    def progress(what, i, total):
        print('\r  %s %d/%d' % (what, i, total), end='', file=sys.stderr, flush=True)

    bg = None
    lab_p = os.path.join(args.motion, shot.tag, 'labels.i8')
    if os.path.exists(lab_p) and not args.ignore_labels:
        lab = np.memmap(lab_p, np.int8, 'r', shape=(shot.n - 1, shot.h, shot.w))
        bg = np.empty((shot.n, shot.h, shot.w), bool)
        # Shrink the trusted region. The residual test that produced these labels is tight and
        # low contrast edges leak: a pale coat against snow moves the residual by less than the
        # threshold, so the outer band of a character reads as background and contributes rubbish
        # observations. Trusting a slightly smaller region costs coverage, which is reported, and
        # buys correctness, which is not recoverable later.
        ker = np.ones((2 * args.trust_shrink + 1, 2 * args.trust_shrink + 1), np.uint8)
        for f in range(shot.n):
            m = (np.asarray(lab[min(f, shot.n - 2)]) == 0).astype(np.uint8)
            bg[f] = cv2.erode(m, ker) > 0
        print('  occlusion evidence from registration: %.1f%% of pixels move with the painting'
              % (100.0 * bg.mean()))

    donor, flags, info = P.build(shot, positions, sigma_pair, analysis_stride=args.stride,
                                 min_spaced=args.min_spaced, bg_mask=bg, progress=progress)
    print(file=sys.stderr)

    os.makedirs(os.path.join(args.out, 'unknown'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'provenance'), exist_ok=True)
    known = 0
    total = 0
    for f in range(shot.n):
        img = P.render(shot, positions, donor, flags, f)
        nm = shot.names[f]
        cv2.imwrite(os.path.join(args.out, nm), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        unk = (flags[f] != P.KNOWN).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(args.out, 'unknown', nm), unk, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        prov = np.where(flags[f] == P.KNOWN, donor[f], 65535).astype(np.uint16)
        cv2.imwrite(os.path.join(args.out, 'provenance', nm), prov,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        known += int((flags[f] == P.KNOWN).sum())
        total += flags[f].size
        print('\r  render %d/%d' % (f + 1, shot.n), end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)

    hop = np.abs(donor - np.arange(shot.n)[:, None, None])
    hop = hop[flags == P.KNOWN]
    print('  mosaic %d x %d, agreement window %.2f levels, %d frames analysed'
          % (info['mosaic'][2], info['mosaic'][3], info['tol'], info['analysis_frames']))
    print('  KNOWN %.2f%% of all pixels, from real observations only' % (100.0 * known / total))
    print('  donor distance: %.1f%% of known pixels come from the frame itself, median hop %d '
          'frames, worst %d' % (100.0 * float((hop == 0).mean()), int(np.median(hop)),
                                int(hop.max())))
    print('  %.0fs -> %s' % (time.time() - t0, args.out))


if __name__ == '__main__':
    main()
