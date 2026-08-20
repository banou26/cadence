#!/usr/bin/env python3
"""
probe_plate_area_layers.py -- rank motion layers by the FRAME AREA they explain.

RANSAC over LK tracks ranks layers by track count, which is a texture-density
vote, not an area vote. For a background plate the thing that matters is area.
This sweeps integer horizontal shifts (no resampling, so no interpolation error),
counts the area each shift explains, claims it, and repeats. Vertical motion is
held at 0, which the previous probe measured as correct for these three pans
(|dy| net over the whole shot: 1.2, 1.1, 3.0 px full res).

Runs at half resolution; every reported pixel figure is doubled back to full res.
"""

import os
import sys
import json
import time
import numpy as np
import cv2

ROOT = '/home/banou/dev/cadence'
SHOTS_DIR = os.path.join(ROOT, 'work', 'shots')
OUT_DIR = os.path.join(ROOT, 'probes', 'out')
SHOTS = ['market-pan', 'street-busy', 'long-pan']
# candidate motions v, half-res px: a point at x in frame a sits at x+v in frame b.
# -30 .. +6 half res is -60 .. +12 full res, which brackets every measured pan here.
DXS = np.arange(-30, 7)
MAX_LAYERS = 4
cv2.setNumThreads(16)


def log(*a):
    print(*a, flush=True)


def half_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) * (255.0 / 65535.0)
    return cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)


def layers(a, b, thr):
    """a, b adjacent half-res frames. Returns [(dx, area_share_new)] biggest first,
    plus the area nothing explains. Area is counted over the whole frame."""
    h, w = a.shape
    tot = float(h * w)
    fits = {}
    for v in DXS:
        # test the hypothesis "this region moved by v": a[x] should equal b[x+v]
        v = int(v)
        if v > 0:
            aa, bb, sl = a[:, :w - v], b[:, v:], np.s_[:, :w - v]
        elif v < 0:
            aa, bb, sl = a[:, -v:], b[:, :w + v], np.s_[:, -v:]
        else:
            aa, bb, sl = a, b, np.s_[:, :]
        d = cv2.blur(np.abs(aa - bb), (5, 5))
        m = np.zeros((h, w), bool)
        m[sl] = d < thr
        fits[v] = m
    claimed = np.zeros((h, w), bool)
    out = []
    for _ in range(MAX_LAYERS):
        best, bn = None, 0
        for v, m in fits.items():
            n = int((m & ~claimed).sum())
            if n > bn:
                bn, best = n, v
        if bn < 0.005 * tot:
            break
        out.append((int(best), bn / tot))
        claimed |= fits[best]
    return out, float((~claimed).sum() / tot)


def run(name):
    d = os.path.join(SHOTS_DIR, name)
    files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.png')]
    t0 = time.time()
    prev = half_gray(files[0])
    recs = []
    for f in files[1:]:
        cur = half_gray(f)
        n = 1.4826 * np.median(np.abs(np.abs(prev - cur) - np.median(np.abs(prev - cur))))
        thr = max(3.0 * max(n, 0.2), 1.5)
        L, un = layers(prev, cur, thr)
        recs.append((L, un, float(thr)))
        prev = cur
    top1 = np.array([r[0][0][0] if r[0] else 0 for r in recs], float)
    a1 = np.array([r[0][0][1] if r[0] else 0.0 for r in recs])
    nl = np.array([len(r[0]) for r in recs])
    un = np.array([r[1] for r in recs])
    cum2 = np.array([sum(x[1] for x in r[0][:2]) for r in recs])
    cum3 = np.array([sum(x[1] for x in r[0][:3]) for r in recs])

    # second layer, where present
    d2 = [(r[0][1][0] - r[0][0][0], r[0][1][1]) for r in recs if len(r[0]) >= 2]
    R = dict(
        n_pairs=len(recs),
        layers_per_pair_mean=float(nl.mean()),
        layers_per_pair_hist={str(k): int((nl == k).sum()) for k in range(0, MAX_LAYERS + 1)},
        top_layer_dx_full_px_p50=float(2 * np.median(top1)),
        top_layer_dx_full_px_p10_p90=[float(2 * np.percentile(top1, 10)),
                                      float(2 * np.percentile(top1, 90))],
        top_layer_area_share_p50=float(np.median(a1)),
        area_2_layers_p50=float(np.median(cum2)),
        area_3_layers_p50=float(np.median(cum3)),
        area_unexplained_p50=float(np.median(un)),
        net_travel_full_px_from_top_layer=float(2 * np.abs(top1.sum())),
        net_travel_full_px_fastest_layer=float(
            2 * abs(sum(min(x[0] for x in r[0]) if r[0] else 0 for r in recs))),
        net_travel_full_px_slowest_layer=float(
            2 * abs(sum(max(x[0] for x in r[0]) if r[0] else 0 for r in recs))),
        top_layer_at_range_edge_share=float(np.mean((top1 <= DXS[0]) | (top1 >= DXS[-1]))),
        runtime_s=round(time.time() - t0, 1))
    if d2:
        rel = np.array([x[0] for x in d2], float)
        R['second_layer'] = dict(
            n_pairs=len(d2), share_of_pairs=float(len(d2) / len(recs)),
            rel_dx_full_px_p50=float(2 * np.median(rel)),
            rel_dx_full_px_p10_p90=[float(2 * np.percentile(rel, 10)),
                                    float(2 * np.percentile(rel, 90))],
            area_share_p50=float(np.median([x[1] for x in d2])))
    # per-pair top-1 dx series, to see flipping
    R['top_layer_dx_full_px_first40'] = [float(2 * x) for x in top1[:40]]
    return R


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else SHOTS
    res = {}
    for n in only:
        log('=' * 70)
        log(n)
        res[n] = run(n)
        log(json.dumps(res[n], indent=1))
    with open(os.path.join(OUT_DIR, 'area_layers.json'), 'w') as f:
        json.dump(res, f, indent=1)
    log('wrote area_layers.json')


if __name__ == '__main__':
    main()
