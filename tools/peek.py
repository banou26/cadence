#!/usr/bin/env python3
"""Look at a shot: a contact sheet and a playable preview.

    ./py tools/peek.py <shot-dir> [--rows 4] [--cols 5] [--out work/peek]

Every stage of this project gets judged by eye as well as by number, so looking at the input has
to be one command. The contact sheet samples the shot evenly across its whole length rather than
taking the first N frames, because the interesting thing about a shot is usually how far the
camera travelled by the end.
"""
import argparse
import os
import subprocess

import cv2
import numpy as np


def load(p):
    """Frames are 16 bit; cv2 keeps that, PIL would silently truncate to 8 bit."""
    return cv2.imread(p, cv2.IMREAD_UNCHANGED)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shot')
    ap.add_argument('--rows', type=int, default=4)
    ap.add_argument('--cols', type=int, default=5)
    ap.add_argument('--out', default='work/peek')
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(args.shot) if f.endswith('.png'))
    tag = os.path.basename(args.shot.rstrip('/'))
    os.makedirs(args.out, exist_ok=True)

    n = args.rows * args.cols
    idx = np.linspace(0, len(names) - 1, n).round().astype(int)
    tw, th = 384, 216
    sheet = np.zeros((th * args.rows, tw * args.cols, 3), np.uint8)
    for k, i in enumerate(idx):
        img = load(os.path.join(args.shot, names[i]))
        small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        small = (small >> 8).astype(np.uint8)
        cv2.putText(small, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(small, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        r, c = divmod(k, args.cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = small
    sheet_path = os.path.join(args.out, '%s-sheet.png' % tag)
    cv2.imwrite(sheet_path, sheet)

    mp4 = os.path.join(args.out, '%s.mp4' % tag)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '24',
                    '-i', os.path.join(args.shot, 'f%05d.png'),
                    '-vf', 'scale=1280:720', '-c:v', 'libx264', '-crf', '16',
                    '-pix_fmt', 'yuv420p', mp4], check=True)
    print('%s: %d frames -> %s , %s' % (tag, len(names), sheet_path, mp4))


if __name__ == '__main__':
    main()
