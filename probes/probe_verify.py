#!/usr/bin/env python3
"""
probe_verify.py

(a) LAYERED vs SINGLE global model. For sampled pairs, compare the photometric residual of
    the single best global model (homography, fit robustly) against a per pixel best of the
    N cluster translations. Same region, same interpolator, so the numbers are comparable.

(b) IS THE FITTED SUBPIXEL TRANSLATION REAL? Sweep a pure shift around the fitted value on
    the background pixels only and report where the photometric minimum actually sits.
    A fit that is dragged by foreground animation shows up as a gap between the two.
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


def resid(a, b, tx, ty, blur=True):
    h, w = a.shape
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    wb = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_CUBIC)
    v = cv2.warpAffine(np.ones_like(b), M, (w, h), flags=cv2.INTER_NEAREST) > 0.5
    r = np.abs(a - wb)
    return (cv2.blur(r, (5, 5)) if blur else r), v


def main():
    f = open(os.path.join(OUT, "verify.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()

    for shot in (sys.argv[1:] or P.SHOTS):
        n = P.n_frames(shot)
        step = max(1, n // 10)
        sam = list(range(1, n, step))[:10]
        log("=" * 78)
        log("SHOT %s   sampled pairs %s" % (shot, [(i - 1, i) for i in sam]))
        single, layered, nlay, gain = [], [], [], []
        sweep_rows = []
        for i in sam:
            a = P.load_grey(shot, i - 1)
            b = P.load_grey(shot, i)
            a8, b8 = P.as8(a), P.as8(b)
            h, w = a.shape
            inner = np.zeros((h, w), bool)
            inner[40:h - 40, 40:w - 40] = True
            fit = P.robust_pair(a8, b8)
            if fit is None:
                continue
            H = fit["models"]["homography"]
            wb = P.warp_into(b, H, a.shape)
            vv = cv2.erode((P.warp_into(np.ones_like(b), H, a.shape, cv2.INTER_NEAREST) > 0.5)
                           .astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            rH = cv2.blur(np.abs(a - wb), (5, 5))

            pa, pb = P.tracks(a8, b8)
            cs = L.clusters(pa, pb) if pa is not None and len(pa) >= L.MIN_TRACKS else []
            if not cs:
                t = fit["models"]["translation"]
                cs = [(float(t[0, 2]), float(t[1, 2]), 1)]
            best = None
            okall = inner & vv
            for (tx, ty, _) in cs:
                r, v = resid(a, b, tx, ty)
                r = np.where(v, r, 1e6)
                best = r if best is None else np.minimum(best, r)
                okall &= v
            m = inner & vv & okall
            s_mae = float(rH[m].mean())
            l_mae = float(best[m].mean())
            single.append(s_mae)
            layered.append(l_mae)
            nlay.append(len(cs))
            gain.append(s_mae - l_mae)

            # (b) subpixel sweep on background pixels of the DOMINANT cluster
            tx0, ty0 = cs[0][0], cs[0][1]
            r0, v0 = resid(a, b, tx0, ty0)
            bgm = inner & v0 & (r0 < max(3.0 * P.noise_sigma(a), 1.5))
            if bgm.sum() > 20000:
                ds = np.arange(-0.8, 0.801, 0.05)
                cost = []
                for d in ds:
                    r, v = resid(a, b, tx0 + d, ty0, blur=False)
                    cost.append(float(r[bgm & v].mean()))
                cost = np.array(cost)
                k = int(np.argmin(cost))
                if 0 < k < len(ds) - 1:
                    y0_, y1_, y2_ = cost[k - 1], cost[k], cost[k + 1]
                    den = (y0_ - 2 * y1_ + y2_)
                    sub = 0.5 * (y0_ - y2_) / den * 0.05 if den != 0 else 0.0
                else:
                    sub = 0.0
                sweep_rows.append((i, tx0, float(ds[k] + sub), float(cost.min()),
                                   float(cost[np.argmin(np.abs(ds))]), float(bgm.mean())))
        log("  layers per pair %s" % nlay)
        log("  photometric MAE, single global homography : mean %.4f  %s"
            % (np.mean(single), np.round(single, 3).tolist()))
        log("  photometric MAE, per pixel best of layers : mean %.4f  %s"
            % (np.mean(layered), np.round(layered, 3).tolist()))
        log("  layered improvement in 8 bit grey levels  : mean %.4f  max %.4f"
            % (np.mean(gain), np.max(gain)))
        if sweep_rows:
            off = np.array([r[2] for r in sweep_rows])
            log("  subpixel check on background pixels only (dominant cluster):")
            log("    fitted tx           %s" % np.round([r[1] for r in sweep_rows], 3).tolist())
            log("    photometric optimum offset from the fit %s"
                % np.round(off, 3).tolist())
            log("    |offset| mean %.4f px  max %.4f px  (bg area frac mean %.3f)"
                % (np.abs(off).mean(), np.abs(off).max(),
                   float(np.mean([r[5] for r in sweep_rows]))))
            log("    MAE at the optimum %.4f vs at the fit %.4f grey levels"
                % (np.mean([r[3] for r in sweep_rows]), np.mean([r[4] for r in sweep_rows])))
    f.close()


if __name__ == "__main__":
    main()
