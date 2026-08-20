#!/usr/bin/env python3
"""Watch a plate: source beside recovered background, with unknown pixels called out.

    ./py eval/preview_plate.py <frames-dir> <plates-dir> <out.mp4> [--truth <dir>]

Numbers decide whether a plate is right, but only looking decides whether it is right for the
reason we think. Unknown pixels are tinted magenta rather than left black, because black is a
colour the painting can legitimately have and magenta is not: a plate that silently fills a
region it never observed looks identical to a correct one in greyscale, and obvious here.

With --truth (the untouched shot behind an occluded dataset) a third panel shows the error,
amplified 8 times, so a misregistration that costs 3 dB is visible as structure rather than
having to be believed from a number.
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cadence.io import frame_names, load16, to8   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('frames')
    ap.add_argument('plates')
    ap.add_argument('out')
    ap.add_argument('--truth', default=None)
    ap.add_argument('--scale', type=float, default=0.5)
    args = ap.parse_args()

    names = [n for n in frame_names(args.plates) if os.path.exists(os.path.join(args.frames, n))]
    if not names:
        sys.exit('no matching frames between %s and %s' % (args.frames, args.plates))

    tmp = os.path.join(os.path.dirname(args.out) or '.', '_preview_tmp')
    os.makedirs(tmp, exist_ok=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))

    for i, nm in enumerate(names):
        src = to8(load16(os.path.join(args.frames, nm)))
        pla = to8(load16(os.path.join(args.plates, nm)))
        um = os.path.join(args.plates, 'unknown', nm)
        if os.path.exists(um):
            unk = cv2.imread(um, cv2.IMREAD_GRAYSCALE) > 127
            pla = pla.copy()
            pla[unk] = (255, 0, 255)
        panels = [src, pla]
        if args.truth:
            tru = to8(load16(os.path.join(args.truth, nm)))
            err = np.clip(np.abs(pla.astype(np.int16) - tru.astype(np.int16)) * 8, 0, 255)
            panels.append(err.astype(np.uint8))
        row = np.hstack(panels)
        row = cv2.resize(row, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(tmp, 'p%05d.png' % i), row)
        print('\r  %d/%d' % (i + 1, len(names)), end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)

    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24',
                    '-i', os.path.join(tmp, 'p%05d.png'),
                    '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', args.out], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print('wrote %s (%d frames, magenta marks pixels no frame ever observed)'
          % (args.out, len(names)))


if __name__ == '__main__':
    main()
