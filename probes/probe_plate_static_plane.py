#!/usr/bin/env python3
"""
probe_plate_static_plane.py -- plane structure from a LONG baseline offset sweep.

Over one adjacent pair a flat region matches at EVERY candidate shift, so the
area-vs-velocity curve cannot separate planes. Over an 8 frame baseline the planes
have separated by tens of pixels, and restricting the count to TEXTURED pixels
removes the flat-region ambiguity entirely. Nothing is assumed about the velocity:
the cumulative offset is swept, so a quantised (held then jumped) pan is handled.

Each peak in the resulting curve is one plane. Its height is the share of textured
pixels that plane owns. The map written per case shows where each plane lives.
"""

import os
import json
import numpy as np
import cv2

ROOT = '/home/banou/dev/cadence'
SHOTS_DIR = os.path.join(ROOT, 'work', 'shots')
OUT_DIR = os.path.join(ROOT, 'probes', 'out')
K = 8
OFFS = np.arange(-260, 21)
cv2.setNumThreads(16)

CASES = {'street-busy': [20, 45, 70], 'long-pan': [20, 60, 100], 'market-pan': [20, 50, 80]}


def gray(shot, i):
    p = os.path.join(SHOTS_DIR, shot, 'f%05d.png' % i)
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * (255.0 / 65535.0)


def sweep(a, b, tex, thr):
    h, w = a.shape
    nt = max(int(tex.sum()), 1)
    curve, best = {}, {}
    for o in OFFS:
        o = int(o)
        if o > 0:
            aa, bb, sl = a[:, :w - o], b[:, o:], np.s_[:, :w - o]
        elif o < 0:
            aa, bb, sl = a[:, -o:], b[:, :w + o], np.s_[:, -o:]
        else:
            aa, bb, sl = a, b, np.s_[:, :]
        d = cv2.blur(np.abs(aa - bb), (5, 5))
        m = np.zeros((h, w), bool)
        m[sl] = d < thr
        m &= tex
        curve[o] = float(m.sum() / nt)
        best[o] = m
    return curve, best


def find_peaks(curve, minshare=0.02, sep=4):
    ks = sorted(curve)
    pk = []
    for i, k in enumerate(ks):
        lo = curve[ks[i - 1]] if i else -1
        hi = curve[ks[i + 1]] if i + 1 < len(ks) else -1
        if curve[k] >= lo and curve[k] > hi and curve[k] >= minshare:
            pk.append((k, curve[k]))
    pk.sort(key=lambda t: -t[1])
    out = []
    for k, v in pk:
        if all(abs(k - o) >= sep for o, _ in out):
            out.append((k, round(v, 4)))
        if len(out) >= 4:
            break
    return out


def run(shot, frames):
    print('=' * 74)
    print('%s   baseline %d frames' % (shot, K))
    rows = []
    for f0 in frames:
        a, b = gray(shot, f0), gray(shot, f0 + K)
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        tex = cv2.magnitude(gx, gy) > 6.0
        curve, masks = sweep(a, b, tex, 8.0)
        pk = find_peaks(curve)
        claimed = np.zeros(a.shape, bool)
        excl = []
        for o, _ in pk:
            m = masks[o] & ~claimed
            excl.append((o, round(float(m.sum() / max(tex.sum(), 1)), 4),
                         round(o / K, 2)))
            claimed |= masks[o]
        unex = float((tex & ~claimed).sum() / max(tex.sum(), 1))
        rows.append(dict(frame=f0, textured_frac=float(tex.mean()),
                         peaks_offset_share_velocity=excl, unexplained=round(unex, 4)))
        print('  f%03d..f%03d  textured %.3f of frame | planes (offset px, excl share, px/frame): %s'
              ' | none of them %.3f'
              % (f0, f0 + K, tex.mean(),
                 '  '.join('%+d %.3f %.2f' % e for e in excl), unex))
        vis = np.zeros(a.shape + (3,), np.uint8)
        vis[tex] = (50, 50, 50)
        cols = [(0, 255, 0), (0, 140, 255), (255, 80, 80), (255, 0, 255)]
        claimed = np.zeros(a.shape, bool)
        for i, (o, _) in enumerate(pk):
            m = masks[o] & ~claimed
            vis[m] = cols[i % 4]
            claimed |= masks[o]
        cv2.imwrite(os.path.join(OUT_DIR, '%s_planes_f%03d.png' % (shot, f0)), vis)
    return rows


def main():
    res = {k: run(k, v) for k, v in CASES.items()}
    with open(os.path.join(OUT_DIR, 'static_plane.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote static_plane.json')


if __name__ == '__main__':
    main()
