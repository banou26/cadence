#!/usr/bin/env python3
"""
Question 1, redone on the CORRECT background layer.

probe_motion.py scored the four models on whatever cluster RANSAC happened to pick, which
in street-busy and long-pan is often not the camera. Here the background layer comes from
probe_layers.py's temporally smooth velocity series, the inlier tracks are the ones that
follow it, and the dense mask is that layer's own photometric support. So every number
below describes ONE layer, the one a plate would be built in.

The mask is defined by the layer's pure TRANSLATION, so it favours translation by
construction. That is the intended direction: if a richer model still wins on a mask built
for translation, the shot really needs the richer model.
"""

import os
import sys
import json
import math

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_motion as P

OUT = "/home/banou/dev/cadence/work/probe_motion"
STRIDE = 3
SEL_PX = 1.5


def main():
    lay = json.load(open(os.path.join(OUT, "layers.json")))
    f = open(os.path.join(OUT, "model_on_layer.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()

    for shot in (sys.argv[1:] or P.SHOTS):
        vel = np.array(lay[shot]["vel"])
        n = P.n_frames(shot)
        rows = {k: dict(geo=[], mae=[], p95=[], flat=[], edge=[])
                for k in ["translation", "euclidean", "affine", "homography"]}
        ident, nsel, bgf, sigs = [], [], [], []
        for i in range(1, n, STRIDE):
            a = P.load_grey(shot, i - 1)
            b = P.load_grey(shot, i)
            a8, b8 = P.as8(a), P.as8(b)
            h, w = a.shape
            sig = P.noise_sigma(a)
            sigs.append(sig)
            pa, pb = P.tracks(a8, b8)
            if pa is None or len(pa) < 40:
                continue
            v = vel[i - 1]
            d = pa - pb
            sel = np.linalg.norm(d - v, axis=1) < SEL_PX
            if sel.sum() < 40:
                continue
            src, dst = pb[sel], pa[sel]
            nsel.append(int(sel.sum()))
            models = dict(translation=P.fit_translation(src, dst),
                          euclidean=P.fit_euclidean(src, dst),
                          affine=P.fit_affine(src, dst),
                          homography=P.fit_homography(src, dst))
            # this layer's dense support, from its pure translation
            T = models["translation"]
            wb = P.warp_into(b, T, a.shape)
            vv = cv2.erode((P.warp_into(np.ones_like(b), T, a.shape, cv2.INTER_NEAREST) > 0.5)
                           .astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            inner = np.zeros((h, w), bool)
            inner[24:h - 24, 24:w - 24] = True
            r = cv2.blur(np.abs(a - wb), (5, 5))
            thr = max(3.0 * 1.5 * sig, 1.5)
            bg = inner & vv & (r < thr)
            if bg.sum() < 20000:
                continue
            bgf.append(float(bg.mean()))
            g = P.gradmag(a)
            gv = g[bg]
            flat = bg & (g <= np.percentile(gv, 50))
            edge = bg & (g >= np.percentile(gv, 90))
            for k, M in models.items():
                e = np.linalg.norm(P.apply_M(M, src) - dst, axis=1)
                rows[k]["geo"].append(float(np.sqrt((e ** 2).mean())))
                wk = P.warp_into(b, M, a.shape)
                rr = np.abs(a - wk)
                rows[k]["mae"].append(float(rr[bg].mean()))
                rows[k]["p95"].append(float(np.percentile(rr[bg], 95)))
                rows[k]["flat"].append(float(rr[flat].mean()))
                rows[k]["edge"].append(float(rr[edge].mean()))
            ident.append(float(np.abs(a - b)[bg].mean()))

        log("=" * 78)
        log("SHOT %s   pairs sampled %d (every %d), tracks on the layer %s"
            % (shot, len(nsel), STRIDE, P.stat(nsel)))
        log("  layer dense support, fraction of frame %s" % P.stat(bgf))
        log("  grain sigma %.3f -> two frame MAE floor %.3f" % (np.mean(sigs), 1.5958 * np.mean(sigs)))
        log("  %-12s %8s %8s | %9s %9s %8s %8s" %
            ("model", "geo_rms", "geo_max", "photo_MAE", "photo_p95", "MAE_flat", "MAE_edge"))
        for k in ["translation", "euclidean", "affine", "homography"]:
            r = rows[k]
            log("  %-12s %8.4f %8.4f | %9.4f %9.4f %8.4f %8.4f"
                % (k, np.mean(r["geo"]), np.max(r["geo"]), np.mean(r["mae"]),
                   np.mean(r["p95"]), np.mean(r["flat"]), np.mean(r["edge"])))
        log("  %-12s %8s %8s | %9.4f" % ("(identity)", "-", "-", np.mean(ident)))
    f.close()


if __name__ == "__main__":
    main()
