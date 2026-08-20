#!/usr/bin/env python3
"""Measure every frame of an episode once, so shot boundaries can be tuned without rescanning.

    ./py tools/scan_shots.py <video> [--out work/scan.npz] [--limit-seconds N]

Writes per-frame statistics only. Turning those into shots is tools/cuts.py, because the cut
rule needs tuning against real failures and a full episode scan costs a minute of eight cores.

Per frame, against its predecessor, on a 320x180 gray stream:
  mad    mean absolute difference
  hist   L1 distance between 64-bin luma histograms
  dx dy  dominant global translation from phase correlation, in scan pixels
  resp   phase-correlation peak response: how well ONE translation explains the pair
  resid  share of pixels still changed after compensating that translation

resid and resp are the pair that separates a cut from fast camera motion, which mad alone
cannot: a fast pan changes almost every pixel, but one translation explains it and the residual
collapses, while across a cut no translation explains anything.
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

SW, SH = 320, 180


def decode_gray(path, limit_seconds=None):
    cmd = ['ffmpeg', '-v', 'error']
    if limit_seconds:
        cmd += ['-t', str(limit_seconds)]
    cmd += ['-i', path, '-vf', 'scale=%d:%d:flags=area,format=gray' % (SW, SH),
            '-f', 'rawvideo', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=SW * SH * 64)
    n = SW * SH
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(SH, SW).astype(np.float32) / 255.0
    finally:
        proc.stdout.close()
        proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit-seconds', type=float, default=None)
    args = ap.parse_args()

    win = cv2.createHanningWindow((SW, SH), cv2.CV_64F)
    prev = None
    mad, hist, dx, dy, resp, resid, luma = [], [], [], [], [], [], []
    for i, g in enumerate(decode_gray(args.video, args.limit_seconds)):
        luma.append(float(g.mean()))
        if prev is None:
            mad.append(0.0); hist.append(0.0); dx.append(0.0); dy.append(0.0)
            resp.append(1.0); resid.append(0.0)
        else:
            mad.append(float(np.abs(g - prev).mean()))
            hp = cv2.calcHist([(prev * 255).astype(np.uint8)], [0], None, [64], [0, 256])
            hg = cv2.calcHist([(g * 255).astype(np.uint8)], [0], None, [64], [0, 256])
            cv2.normalize(hp, hp, 1, 0, cv2.NORM_L1)
            cv2.normalize(hg, hg, 1, 0, cv2.NORM_L1)
            hist.append(float(np.abs(hp - hg).sum()))
            (ddx, ddy), r = cv2.phaseCorrelate(prev.astype(np.float64), g.astype(np.float64), win)
            dx.append(float(ddx)); dy.append(float(ddy)); resp.append(float(r))
            M = np.float32([[1, 0, ddx], [0, 1, ddy]])
            w = cv2.warpAffine(prev, M, (SW, SH), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            b = 10
            resid.append(float((np.abs(g - w)[b:-b, b:-b] > 0.06).mean()))
        prev = g
        if i % 4000 == 0:
            print('\r  %d frames' % i, end='', file=sys.stderr, flush=True)
    print('\r  %d frames' % len(mad), file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    np.savez_compressed(args.out, video=args.video, mad=np.array(mad, np.float32),
                        hist=np.array(hist, np.float32), dx=np.array(dx, np.float32),
                        dy=np.array(dy, np.float32), resp=np.array(resp, np.float32),
                        resid=np.array(resid, np.float32), luma=np.array(luma, np.float32))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
