#!/usr/bin/env python3
"""Extract one shot to lossless 16-bit frames, and verify it really is one shot.

    ./py tools/extract_shot.py <video> <start-frame> <count> <out-dir> [--trim 1]

The source is 10-bit HEVC, so frames are written as 16-bit PNG: the plate is built by averaging
many observations of the same painting, which recovers precision below one 8-bit step, and
quantising the input first throws that away for nothing. Frame files are f%05d.png from 0.

Seeking is fast input seek, which ffmpeg makes frame accurate by decoding forward from the
keyframe, but "fast and accurate" is a claim about ffmpeg rather than about this shot: a cut
landing inside the extracted range would silently poison every later stage, so the extracted
frames are re-checked here for an internal cut and the command fails if one is found.

The check is a LUMA HISTOGRAM distance, not a frame difference. Frame difference cannot tell a
cut from fast camera motion: a hard pan changes nearly every pixel and scores higher than many
real cuts, and it rejected two perfectly continuous shots the first time this ran. A cut changes
which painting is on screen, so it moves the colour distribution; a pan slides the same painting
past the frame and barely moves it. Measured on one episode, cuts sit near 0.5 and above while
the 90th percentile of within-shot pairs is 0.046.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image

FPS = 24000 / 1001


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('start', type=int)
    ap.add_argument('count', type=int)
    ap.add_argument('out')
    ap.add_argument('--trim', type=int, default=1, help='frames dropped at each end')
    args = ap.parse_args()

    start = args.start + args.trim
    count = args.count - 2 * args.trim
    os.makedirs(args.out, exist_ok=True)
    for f in os.listdir(args.out):
        if f.endswith('.png'):
            os.remove(os.path.join(args.out, f))

    cmd = ['ffmpeg', '-v', 'error', '-ss', '%.6f' % (start / FPS), '-i', args.video,
           '-frames:v', str(count), '-vsync', '0', '-pix_fmt', 'rgb48le',
           '-start_number', '0', os.path.join(args.out, 'f%05d.png')]
    subprocess.run(cmd, check=True)

    names = sorted(f for f in os.listdir(args.out) if f.endswith('.png'))
    if len(names) != count:
        sys.exit('expected %d frames, got %d' % (count, len(names)))

    # internal-cut check on the extracted frames themselves
    prev = None
    worst = (0.0, -1)
    dup = 0
    for i, nm in enumerate(names):
        im = Image.open(os.path.join(args.out, nm)).convert('L').resize((480, 270), Image.BOX)
        g = np.asarray(im, np.uint8)
        h = np.bincount(g.reshape(-1) >> 2, minlength=64).astype(np.float64)
        h /= h.sum()
        if prev is not None:
            d = float(np.abs(h - prev[0]).sum())
            if d > worst[0]:
                worst = (d, i)
            if np.array_equal(g, prev[1]):
                dup += 1
        prev = (h, g)
    print('%s: %d frames, %d repeated, worst histogram distance %.3f at f%05d'
          % (args.out, len(names), dup, worst[0], worst[1]))
    if worst[0] > 0.30:
        sys.exit('a cut appears to be INSIDE this range at frame %d; adjust the bounds'
                 % worst[1])


if __name__ == '__main__':
    main()
