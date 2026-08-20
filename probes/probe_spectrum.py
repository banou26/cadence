#!/usr/bin/env python3
"""
(a) the velocity spectrum of each shot: every translation cluster at sampled pairs, with
    its track count, so the number of layers and their speed ratio are explicit.
(b) what INTEGER SHIFTING would cost: photometric residual of the fitted subpixel
    translation against the same translation rounded to whole pixels, on the same pixels.
"""

import os
import sys
import math

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_motion as P
import probe_layers as L

OUT = "/home/banou/dev/cadence/work/probe_motion"


def main():
    f = open(os.path.join(OUT, "spectrum.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()

    for shot in (sys.argv[1:] or P.SHOTS):
        n = P.n_frames(shot)
        sam = [max(1, int(x)) for x in np.linspace(1, n - 1, 7)]
        log("=" * 78)
        log("SHOT %s" % shot)
        sub, rnd, half = [], [], []
        for i in sam:
            a = P.load_grey(shot, i - 1)
            b = P.load_grey(shot, i)
            a8, b8 = P.as8(a), P.as8(b)
            h, w = a.shape
            pa, pb = P.tracks(a8, b8)
            cs = L.clusters(pa, pb) if pa is not None and len(pa) >= L.MIN_TRACKS else []
            sup, un = L.area_support(a, b, [(c[0], c[1]) for c in cs], P.noise_sigma(a)) \
                if cs else ([], 1.0)
            log("  pair(%3d,%3d) clusters: %s | unexplained area %.3f"
                % (i - 1, i,
                   "  ".join("v=(%.2f,%.2f) n=%d area=%.3f" % (c[0], c[1], c[2], s[0])
                             for c, s in zip(cs, sup)), un))
            if not cs:
                continue
            tx, ty = cs[0][0], cs[0][1]
            inner = np.zeros((h, w), bool)
            inner[40:h - 40, 40:w - 40] = True

            def mae(dx, dy, mask):
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                wb = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_CUBIC)
                v = cv2.warpAffine(np.ones_like(b), M, (w, h), flags=cv2.INTER_NEAREST) > 0.5
                m = mask & v
                return float(np.abs(a - wb)[m].mean()), m

            r0, m0 = mae(tx, ty, inner)
            bgm = inner & (cv2.blur(np.abs(a - cv2.warpAffine(
                b, np.float32([[1, 0, tx], [0, 1, ty]]), (w, h), flags=cv2.INTER_CUBIC)),
                (5, 5)) < max(3 * P.noise_sigma(a), 1.5))
            if bgm.sum() < 20000:
                continue
            e_sub, _ = mae(tx, ty, bgm)
            e_rnd, _ = mae(round(tx), round(ty), bgm)
            e_half, _ = mae(tx + 0.5, ty, bgm)
            sub.append(e_sub)
            rnd.append(e_rnd)
            half.append(e_half)
        if sub:
            log("  cost of alignment error on this layer's own pixels, 8 bit grey levels:")
            log("    exact subpixel fit          MAE %.4f" % np.mean(sub))
            log("    rounded to the nearest px   MAE %.4f  (%.2fx)"
                % (np.mean(rnd), np.mean(rnd) / np.mean(sub)))
            log("    deliberately off by 0.5 px  MAE %.4f  (%.2fx)"
                % (np.mean(half), np.mean(half) / np.mean(sub)))
    f.close()


if __name__ == "__main__":
    main()
