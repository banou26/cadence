#!/usr/bin/env python3
"""
probe_plate_spectrum.py -- area explained as a function of horizontal velocity.

Full resolution, 1 px steps, no resampling (integer slices only). For each sampled
adjacent pair this prints every velocity that explains at least 1.5% of the frame,
which shows the plane structure directly instead of summarising it. It also settles
whether a 0 px/frame layer is a genuinely screen static plane or just the background
pan being HELD on that pair: on a held pair nothing at all moves at the pan speed.
"""

import os
import sys
import json
import numpy as np
import cv2

ROOT = '/home/banou/dev/cadence'
SHOTS_DIR = os.path.join(ROOT, 'work', 'shots')
OUT_DIR = os.path.join(ROOT, 'probes', 'out')
VS = np.arange(-56, 9)
cv2.setNumThreads(16)


def gray(p):
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * (255.0 / 65535.0)


def spectrum(a, b, thr):
    h, w = a.shape
    tot = float(h * w)
    out = {}
    for v in VS:
        v = int(v)
        if v > 0:
            aa, bb = a[:, :w - v], b[:, v:]
        elif v < 0:
            aa, bb = a[:, -v:], b[:, :w + v]
        else:
            aa, bb = a, b
        d = cv2.blur(np.abs(aa - bb), (5, 5))
        out[v] = float((d < thr).sum() / tot)
    return out


def peaks(sp, minshare=0.015):
    ks = sorted(sp)
    out = []
    for i, k in enumerate(ks):
        lo = sp[ks[i - 1]] if i else -1
        hi = sp[ks[i + 1]] if i + 1 < len(ks) else -1
        if sp[k] >= lo and sp[k] > hi and sp[k] >= minshare:
            out.append((k, round(sp[k], 4)))
    out.sort(key=lambda t: -t[1])
    return out[:5]


def main():
    shots = {'market-pan': 117, 'street-busy': 100, 'long-pan': 169}
    res = {}
    for name, n in shots.items():
        d = os.path.join(SHOTS_DIR, name)
        idxs = list(range(20, min(n - 1, 44)))          # 24 consecutive pairs
        print('=' * 74)
        print(name)
        rows = []
        prev = gray(os.path.join(d, 'f%05d.png' % (idxs[0] - 1)))
        for i in idxs:
            cur = gray(os.path.join(d, 'f%05d.png' % i))
            rd = np.abs(prev - cur)
            s = 1.4826 * np.median(np.abs(rd - np.median(rd)))
            thr = max(3.0 * max(s, 0.2), 1.5)
            sp = spectrum(prev, cur, thr)
            pk = peaks(sp)
            rows.append(dict(pair=i, thr=round(thr, 2), peaks=pk,
                             area_at_0=round(sp[0], 4)))
            print('  pair %3d thr=%5.2f  area@v=0 %.3f  peaks %s'
                  % (i, thr, sp[0], ' '.join('%+d:%.3f' % p for p in pk)))
            prev = cur
        res[name] = rows
    with open(os.path.join(OUT_DIR, 'spectrum.json'), 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
