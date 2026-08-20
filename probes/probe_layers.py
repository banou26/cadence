#!/usr/bin/env python3
"""
probe_layers.py  -  how many motion layers does each shot really have, and what is the
camera (background) velocity once the layers are separated.

probe_motion.py fits ONE global model per adjacent pair with RANSAC. That silently picks
whichever layer owns the most tracks, and in two of the four shots that is not the camera:
street-busy has a screen static sky plus a background panning 11.5 px/frame, and long-pan
has a near trunk and a far forest at very different speeds. This probe:

  1. extracts every translation cluster per adjacent pair (sequential RANSAC on LK tracks)
  2. measures each cluster's DENSE area support, so layers are ranked by frame area, not by
     track count
  3. picks a temporally smooth velocity path through the clusters with a dynamic program,
     which is the camera velocity series
  4. checks that series against independent direct (0, k) registrations
"""

import os
import sys
import json
import time
import math

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_motion as P

OUT = "/home/banou/dev/cadence/work/probe_motion"
CLUSTER_PX = 0.75      # a track belongs to a cluster if it is within this of its translation
MIN_TRACKS = 25
MAX_LAYERS = 5
AREA_EVERY = 6         # dense area support is measured on every Nth pair


def clusters(pa, pb, max_layers=MAX_LAYERS):
    """sequential RANSAC for pure translations. returns [(tx, ty, n_tracks)] biggest first."""
    idx = np.arange(len(pa))
    out = []
    while len(idx) >= MIN_TRACKS and len(out) < max_layers:
        d = (pa[idx] - pb[idx])
        # RANSAC on a 1 point model: every candidate translation is a single track's vector
        best_n, best_t = -1, None
        pick = np.random.default_rng(0).choice(len(idx), size=min(200, len(idx)), replace=False)
        for k in pick:
            t = d[k]
            n = int((np.linalg.norm(d - t, axis=1) < CLUSTER_PX).sum())
            if n > best_n:
                best_n, best_t = n, t
        if best_n < MIN_TRACKS:
            break
        sel = np.linalg.norm(d - best_t, axis=1) < CLUSTER_PX
        t = d[sel].mean(axis=0)                       # refine on the consensus
        sel = np.linalg.norm(d - t, axis=1) < CLUSTER_PX
        t = d[sel].mean(axis=0)
        out.append((float(t[0]), float(t[1]), int(sel.sum())))
        idx = idx[~sel]
    return out


def area_support(a, b, vels, sigma):
    """dense area fraction each translation explains, and the area nothing explains."""
    h, w = a.shape
    thr = max(3.0 * sigma * 1.5, 1.5)
    inner = np.zeros((h, w), bool)
    inner[24:h - 24, 24:w - 24] = True
    claimed = np.zeros((h, w), bool)
    res = []
    for (tx, ty) in vels:
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        wb = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_CUBIC)
        v = cv2.warpAffine(np.ones_like(b), M, (w, h), flags=cv2.INTER_NEAREST) > 0.5
        r = cv2.blur(np.abs(a - wb), (9, 9))
        sup = inner & v & (r < thr)
        res.append((float(sup.mean()), float((sup & ~claimed).mean())))
        claimed |= sup
    return res, float((inner & ~claimed).mean())


def dp_path(cands, lam=0.6):
    """pick one velocity per pair, trading cluster size against velocity continuity."""
    n = len(cands)
    costs = [np.array([-math.log(max(c[2], 1)) for c in cs]) for cs in cands]
    prev = [None] * n
    acc = costs[0].copy()
    for i in range(1, n):
        cur = np.empty(len(cands[i]))
        arg = np.empty(len(cands[i]), int)
        for j, cj in enumerate(cands[i]):
            d = np.array([lam * math.hypot(cj[0] - ck[0], cj[1] - ck[1]) for ck in cands[i - 1]])
            tot = acc + d
            k = int(np.argmin(tot))
            cur[j] = tot[k] + costs[i][j]
            arg[j] = k
        acc, prev[i] = cur, arg
    j = int(np.argmin(acc))
    path = [j]
    for i in range(n - 1, 0, -1):
        j = prev[i][j]
        path.append(j)
    return path[::-1]


def run(shot, log):
    n = P.n_frames(shot)
    t0 = time.time()
    cands, areas, sig = [], {}, []
    a32 = P.load_grey(shot, 0)
    a8 = P.as8(a32)
    for i in range(1, n):
        b32 = P.load_grey(shot, i)
        b8 = P.as8(b32)
        s = P.noise_sigma(b32)
        sig.append(s)
        pa, pb = P.tracks(a8, b8)
        cs = clusters(pa, pb) if pa is not None and len(pa) >= MIN_TRACKS else []
        if not cs:
            cs = [(0.0, 0.0, 1)]
        cands.append(cs)
        if (i - 1) % AREA_EVERY == 0:
            sup, un = area_support(a32, b32, [(c[0], c[1]) for c in cs], s)
            areas[i] = (sup, un, [(c[0], c[1], c[2]) for c in cs])
        a32, a8 = b32, b8

    log("=" * 78)
    log("SHOT %s  (%d frames, %d pairs, %.1f s)" % (shot, n, len(cands), time.time() - t0))
    nl = np.array([len(c) for c in cands])
    log("  translation clusters per adjacent pair: mean %.2f  median %d  max %d  "
        "pairs with >1: %d/%d" % (nl.mean(), int(np.median(nl)), nl.max(),
                                  int((nl > 1).sum()), len(nl)))

    # dense area support
    dom, l2, l3, un = [], [], [], []
    for i, (sup, u, cs) in areas.items():
        inc = [s[1] for s in sup]
        dom.append(sup[0][0])
        l2.append(sum(inc[:2]))
        l3.append(sum(inc[:3]))
        un.append(u)
    log("  dense area explained by the LARGEST single translation: mean %.3f  min %.3f"
        % (np.mean(dom), np.min(dom)))
    log("  area explained by 2 translations: mean %.3f | by 3: mean %.3f | by nothing: mean %.3f"
        % (np.mean(l2), np.mean(l3), np.mean(un)))

    # velocity path
    path = dp_path(cands)
    vel = np.array([[cands[i][path[i]][0], cands[i][path[i]][1]] for i in range(len(cands))])
    ntr = np.array([cands[i][path[i]][2] for i in range(len(cands))])
    rank = np.array([path[i] for i in range(len(cands))])
    log("  selected layer was the LARGEST cluster in %d/%d pairs" % (int((rank == 0).sum()), len(rank)))
    log("  selected vx: mean %.4f median %.4f min %.4f max %.4f"
        % (vel[:, 0].mean(), np.median(vel[:, 0]), vel[:, 0].min(), vel[:, 0].max()))
    log("  selected vy: mean %.4f median %.4f min %.4f max %.4f"
        % (vel[:, 1].mean(), np.median(vel[:, 1]), vel[:, 1].min(), vel[:, 1].max()))
    log("  first 24 selected vx: %s" % np.round(vel[:24, 0], 3).tolist())
    # what the discarded layers were doing
    alt = []
    for i, cs in enumerate(cands):
        for j, c in enumerate(cs):
            if j != path[i] and c[2] >= 40:
                alt.append(math.hypot(c[0] - vel[i, 0], c[1] - vel[i, 1]))
    if alt:
        log("  other layers (>=40 tracks) differ from the selected one by px: %s" % P.stat(alt))

    # subpixel, on the selected layer
    fx = np.abs(vel[:, 0] - np.round(vel[:, 0]))
    fy = np.abs(vel[:, 1] - np.round(vel[:, 1]))
    cum = np.cumsum(vel, 0)
    cfx = np.abs(cum[:, 0] - np.round(cum[:, 0]))
    cfy = np.abs(cum[:, 1] - np.round(cum[:, 1]))
    log("  |frac| per frame  x %s" % P.stat(fx))
    log("  |frac| cumulative x %s" % P.stat(cfx))
    log("  pairs within 0.05 px of an integer step in both axes: %.1f%%"
        % (100 * np.mean((fx < 0.05) & (fy < 0.05))))
    log("  frames whose cumulative offset is within 0.05 px of integer: %.1f%%"
        % (100 * np.mean((cfx < 0.05) & (cfy < 0.05))))
    log("  net travel from the selected layer: dx=%.2f dy=%.2f px" % (cum[-1, 0], cum[-1, 1]))
    W = 1920 + (cum[:, 0].max() - min(0, cum[:, 0].min())) - min(0, cum[:, 0].max())
    x0 = min(0.0, float(cum[:, 0].min()))
    x1 = max(0.0, float(cum[:, 0].max()))
    y0 = min(0.0, float(cum[:, 1].min()))
    y1 = max(0.0, float(cum[:, 1].max()))
    mw, mh = 1920 + (x1 - x0), 1080 + (y1 - y0)
    log("  mosaic from the selected layer: %.1f x %.1f px = %.2f Mpx (%.2f frames)"
        % (mw, mh, mw * mh / 1e6, mw * mh / (1920 * 1080)))

    # independent check against direct (0,k)
    log("  chained selected velocity vs INDEPENDENT direct (0,k) clusters:")
    a0 = P.load_grey(shot, 0)
    a08 = P.as8(a0)
    for k in [2, 4, 8, 16, 32, 64, min(n - 1, 128)]:
        if k >= n:
            continue
        pred = cum[k - 1]
        if abs(pred[0]) > 1700 or abs(pred[1]) > 950:
            log("    k=%-4d chain says dx=%.2f, no overlap left to check" % (k, pred[0]))
            continue
        bk = P.load_grey(shot, k)
        bk8 = P.as8(bk)
        D = P.direct_register(a08, bk8)
        pa, pb = P.tracks(a08, bk8)
        cs = clusters(pa, pb) if pa is not None and len(pa) >= MIN_TRACKS else []
        best = min(cs, key=lambda c: math.hypot(c[0] - pred[0], c[1] - pred[1])) if cs else None
        log("    k=%-4d chain dx=%9.2f | direct clusters %s | nearest %s off by %.3f px"
            % (k, pred[0],
               ", ".join("%.2f(n=%d)" % (c[0], c[2]) for c in cs[:4]) or "none",
               ("%.2f" % best[0]) if best else "-",
               math.hypot(best[0] - pred[0], best[1] - pred[1]) if best else float("nan")))
    return dict(shot=shot, vel=vel.tolist(), dom_area=float(np.mean(dom)),
                area2=float(np.mean(l2)), area3=float(np.mean(l3)),
                unexplained=float(np.mean(un)),
                mosaic=[float(mw), float(mh)],
                travel=[float(cum[-1, 0]), float(cum[-1, 1])],
                frac_x=P.stat(fx), frac_y=P.stat(fy), cum_frac_x=P.stat(cfx),
                near_int=float(np.mean((fx < 0.05) & (fy < 0.05))),
                cum_near_int=float(np.mean((cfx < 0.05) & (cfy < 0.05))))


def main():
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, "layers.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()

    res = {}
    t0 = time.time()
    for shot in (sys.argv[1:] or P.SHOTS):
        res[shot] = run(shot, log)
        json.dump(res, open(os.path.join(OUT, "layers.json"), "w"), indent=1)
        log("  elapsed %.1f s" % (time.time() - t0))
    f.close()


if __name__ == "__main__":
    main()
