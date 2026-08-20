#!/usr/bin/env python3
"""
probe_motion.py  -  measure the BACKGROUND MOTION MODEL of the cadence shots.

Answers, per shot:
  1. how well pure translation / euclidean / affine / homography explain the background
     (geometric residual in px on a shared inlier set, photometric residual in 8 bit grey
      levels on a shared dense background mask)
  2. are the camera steps subpixel (per frame and cumulative fractional offsets)
  3. drift: chained adjacent transforms vs direct registration of (0, k)
  4. does any shot need scale or rotation
  5. size of the union of all frames (mosaic bounding box)

Loading rule: cv2.imread(..., IMREAD_UNCHANGED) -> uint16 BGR. PIL truncates to 8 bit.
Greyscale is kept as float32 in 0..255 units so every photometric number is directly in
8 bit grey levels while retaining the full 16 bit precision of the source.

run:  /home/banou/dev/cadence/py /home/banou/dev/cadence/probes/probe_motion.py
"""

import os
import sys
import json
import time
import math

import cv2
import numpy as np

ROOT = "/home/banou/dev/cadence/work/shots"
OUT = "/home/banou/dev/cadence/work/probe_motion"
SHOTS = ["market-pan", "street-busy", "long-pan", "cart-parallax"]

BORDER = 16          # px excluded at the frame edge from every photometric measurement
RANSAC_PX = 1.5      # inlier threshold for the shared background track set
FB_PX = 0.3          # forward-backward check on LK tracks
LK = dict(winSize=(21, 21), maxLevel=4,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.001))


# ---------------------------------------------------------------- loading

def load_grey(shot, i):
    """float32 grey in 0..255 units, full 16 bit precision preserved."""
    p = os.path.join(ROOT, shot, "f%05d.png" % i)
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(p)
    assert img.dtype == np.uint16, (p, img.dtype)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)          # uint16
    return g.astype(np.float32) * (1.0 / 257.0)


def as8(g):
    return np.clip(g, 0, 255).astype(np.uint8)


def n_frames(shot):
    n = len([f for f in os.listdir(os.path.join(ROOT, shot)) if f.endswith(".png")])
    cap = int(os.environ.get("CADENCE_MAXN", "0"))
    return min(n, cap) if cap else n


def gradmag(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def noise_sigma(g):
    """Immerkaer high frequency noise estimate, in 8 bit grey levels."""
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(g, cv2.CV_32F, M)
    h, w = g.shape
    return float(np.abs(r[1:-1, 1:-1]).sum() * math.sqrt(math.pi / 2) / (6.0 * (w - 2) * (h - 2)))


# ---------------------------------------------------------------- model fits
# every fit maps src -> dst as a 3x3 matrix

def fit_translation(src, dst):
    t = (dst - src).mean(axis=0)
    M = np.eye(3)
    M[0, 2], M[1, 2] = t
    return M


def _umeyama(src, dst, with_scale):
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    C = (d0.T @ s0) / len(src)
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    c = 1.0
    if with_scale:
        var = (s0 ** 2).sum() / len(src)
        c = float((S * np.diag(D)).sum() / var) if var > 0 else 1.0
    M = np.eye(3)
    M[:2, :2] = c * R
    M[:2, 2] = md - c * R @ ms
    return M


def fit_euclidean(src, dst):
    return _umeyama(src, dst, False)


def fit_similarity(src, dst):
    return _umeyama(src, dst, True)


def fit_affine(src, dst):
    A = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(A, dst, rcond=None)
    M = np.eye(3)
    M[:2, :] = sol.T
    return M


def fit_homography(src, dst):
    H, _ = cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2), 0)
    if H is None:
        return np.eye(3)
    return H / H[2, 2]


def apply_M(M, pts):
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ M.T
    return p[:, :2] / p[:, 2:3]


def decompose(M):
    """rotation deg, scale, and affine detail of the linear part."""
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    rot = math.degrees(math.atan2(c, a))
    sx = math.hypot(a, c)
    shear = (a * b + c * d) / (sx ** 2) if sx > 0 else 0.0
    sy = math.hypot(b - shear * a, d - shear * c)
    return dict(rot_deg=rot, sx=sx, sy=sy, shear=shear,
                scale=math.sqrt(abs(np.linalg.det(M[:2, :2]))))


# ---------------------------------------------------------------- tracking

def tracks(a8, b8, max_corners=4000):
    """LK tracks from a to b, forward-backward checked. returns (pa, pb)."""
    p0 = cv2.goodFeaturesToTrack(a8, maxCorners=max_corners, qualityLevel=0.01,
                                 minDistance=8, blockSize=7)
    if p0 is None or len(p0) < 20:
        return None, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a8, b8, p0, None, **LK)
    pr, st2, _ = cv2.calcOpticalFlowPyrLK(b8, a8, p1, None, **LK)
    fb = np.linalg.norm((p0 - pr).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_PX)
    return p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]


def robust_pair(a8, b8):
    """fit frame b -> frame a. returns dict or None."""
    pa, pb = tracks(a8, b8)
    if pa is None or len(pa) < 30:
        return None
    # src = points in b, dst = points in a  ->  M maps b coords into a coords
    H, mask = cv2.findHomography(pb.reshape(-1, 1, 2), pa.reshape(-1, 1, 2),
                                 cv2.RANSAC, RANSAC_PX, maxIters=5000, confidence=0.9999)
    if H is None:
        return None
    inl = mask.ravel().astype(bool)
    if inl.sum() < 20:
        return None
    src, dst = pb[inl], pa[inl]
    models = dict(
        translation=fit_translation(src, dst),
        euclidean=fit_euclidean(src, dst),
        affine=fit_affine(src, dst),
        homography=fit_homography(src, dst),
    )
    sim = fit_similarity(src, dst)
    err = {}
    for k, M in models.items():
        e = np.linalg.norm(apply_M(M, src) - dst, axis=1)
        err[k] = dict(rms=float(np.sqrt((e ** 2).mean())), p95=float(np.percentile(e, 95)),
                      max=float(e.max()))
    # second motion: what do the RANSAC outliers do
    out_pa, out_pb = pa[~inl], pb[~inl]
    second = None
    if len(out_pa) >= 30:
        H2, m2 = cv2.findHomography(out_pb.reshape(-1, 1, 2), out_pa.reshape(-1, 1, 2),
                                    cv2.RANSAC, RANSAC_PX, maxIters=2000)
        if H2 is not None and m2.sum() >= 20:
            i2 = m2.ravel().astype(bool)
            t2 = fit_translation(out_pb[i2], out_pa[i2])
            second = dict(n=int(i2.sum()), tx=float(t2[0, 2]), ty=float(t2[1, 2]))
    return dict(models=models, sim=sim, err=err, n_tracks=int(len(pa)),
                n_inliers=int(inl.sum()), second=second,
                inlier_xy=(float(src[:, 0].mean()), float(src[:, 1].mean())))


# ---------------------------------------------------------------- photometry

def warp_into(img, M, shape, inter=cv2.INTER_CUBIC):
    """resample img (frame b) into frame a's grid, M maps b coords -> a coords.
    cv2.warpPerspective without WARP_INVERSE_MAP computes dst(x) = src(M^-1 x), which is
    exactly what is wanted here. Verified against the inverted flag on market-pan 0/1:
    MAE 0.77 this way, 31.48 with WARP_INVERSE_MAP."""
    h, w = shape
    return cv2.warpPerspective(img, M, (w, h), flags=inter,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=-1e6)


def photometric(a, b, models, sigma, grad):
    """residual in 8 bit grey levels on a dense background mask shared by all models."""
    h, w = a.shape
    inner = np.zeros((h, w), bool)
    inner[BORDER:h - BORDER, BORDER:w - BORDER] = True

    ones = np.ones_like(b)
    warped, valid = {}, {}
    ker = np.ones((7, 7), np.uint8)
    for k, M in models.items():
        warped[k] = warp_into(b, M, a.shape)
        # a cubic kernel is 4 taps wide, so it drags the border value up to 2 px inside.
        # build validity from a nearest neighbour warp of an all ones image and erode.
        v = warp_into(ones, M, a.shape, cv2.INTER_NEAREST) > 0.5
        valid[k] = cv2.erode(v.astype(np.uint8), ker).astype(bool)
    common = inner.copy()
    for k in valid:
        common &= valid[k]

    # background mask from the most general model, robust threshold, shared by all models
    rH = cv2.blur(np.abs(a - warped["homography"]), (5, 5))
    v = rH[common]
    if v.size < 1000:
        return None
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    thr = max(med + 3.0 * 1.4826 * mad, 2.0 * sigma, 1.0)
    bg = common & (rH < thr)
    if bg.sum() < 10000:
        return None

    # split the background by local gradient: flat pixels expose grain, edges expose
    # misalignment
    gv = grad[bg]
    g50, g90 = np.percentile(gv, 50), np.percentile(gv, 90)
    flat = bg & (grad <= g50)
    edge = bg & (grad >= g90)

    out = {}
    for k in models:
        r = np.abs(a - warped[k])
        out[k] = dict(mae=float(r[bg].mean()), p95=float(np.percentile(r[bg], 95)),
                      mae_flat=float(r[flat].mean()), mae_edge=float(r[edge].mean()))
    r0 = np.abs(a - b)
    out["identity"] = dict(mae=float(r0[bg].mean()), p95=float(np.percentile(r0[bg], 95)),
                           mae_flat=float(r0[flat].mean()), mae_edge=float(r0[edge].mean()))
    # resampling cost control: send a through the same interpolator and back
    Hm = models["homography"]
    Hi = np.linalg.inv(Hm)
    rt = warp_into(warp_into(a, Hi, a.shape), Hm, a.shape)
    rtv = warp_into(warp_into(ones, Hi, a.shape, cv2.INTER_NEAREST), Hm, a.shape,
                    cv2.INTER_NEAREST) > 0.5
    rtv = cv2.erode(rtv.astype(np.uint8), ker, iterations=2).astype(bool)
    rr = np.abs(a - rt)
    out["resample_roundtrip"] = dict(mae=float(rr[bg & rtv].mean()),
                                     mae_flat=float(rr[flat & rtv].mean()),
                                     mae_edge=float(rr[edge & rtv].mean()))
    # foreground: everything the global model does NOT explain
    fg = common & ~bg
    fg_mae = float(np.abs(a - warped["homography"])[fg].mean()) if fg.sum() > 2000 else float("nan")
    return dict(res=out, bg_frac=float(bg.sum()) / float(inner.sum()),
                common_frac=float(common.sum()) / float(inner.sum()), thr=thr,
                fg_frac=float(fg.sum()) / float(inner.sum()), fg_mae=fg_mae,
                bg_mask=bg)


def ecc_translation(a, b, t_init, mask=None):
    """dense photometric subpixel translation of a -> b, in float precision."""
    W = np.eye(2, 3, dtype=np.float32)
    W[0, 2] = -t_init[0]
    W[1, 2] = -t_init[1]
    try:
        cc, Wo = cv2.findTransformECC(
            a, b, W, cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-7), mask, 5)
    except cv2.error:
        return None, None
    return (-float(Wo[0, 2]), -float(Wo[1, 2])), float(cc)


# ---------------------------------------------------------------- direct long baseline

def direct_register(a8, b8, a32=None, b32=None):
    """independent SIFT+RANSAC registration of frame b into frame a. no chain used."""
    sift = cv2.SIFT_create(nfeatures=8000)
    k1, d1 = sift.detectAndCompute(a8, None)
    k2, d2 = sift.detectAndCompute(b8, None)
    if d1 is None or d2 is None or len(k1) < 50 or len(k2) < 50:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    mm = bf.knnMatch(d2, d1, k=2)
    good = [m for m, n in mm if m.distance < 0.75 * n.distance]
    if len(good) < 30:
        return None
    src = np.float32([k2[m.queryIdx].pt for m in good])   # frame b
    dst = np.float32([k1[m.trainIdx].pt for m in good])   # frame a
    H, mask = cv2.findHomography(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2),
                                 cv2.RANSAC, 2.0, maxIters=8000, confidence=0.9999)
    if H is None or mask.sum() < 20:
        return None
    inl = mask.ravel().astype(bool)
    s, d = src[inl], dst[inl]
    # subpixel refine: LK from b's inlier points to their SIFT-predicted place in a
    pred = apply_M(H, s).astype(np.float32)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        b8, a8, s.reshape(-1, 1, 2).astype(np.float32), pred.reshape(-1, 1, 2).copy(),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    ok = st.ravel() == 1
    if ok.sum() >= 20:
        s2, d2p = s[ok], p1.reshape(-1, 2)[ok]
        keep = np.linalg.norm(d2p - pred[ok], axis=1) < 3.0
        if keep.sum() >= 20:
            s, d = s2[keep], d2p[keep]
    H2, m2 = cv2.findHomography(s.reshape(-1, 1, 2), d.reshape(-1, 1, 2),
                                cv2.RANSAC, 1.5, maxIters=8000)
    if H2 is None or m2.sum() < 20:
        return None
    i2 = m2.ravel().astype(bool)
    return dict(H=fit_homography(s[i2], d[i2]),
                T=fit_translation(s[i2], d[i2]),
                n=int(i2.sum()))


# ---------------------------------------------------------------- per shot

def run_shot(shot, log):
    n = n_frames(shot)
    t_start = time.time()
    log("=" * 78)
    log("SHOT %s : %d frames" % (shot, n))

    pairs = []
    sigmas = []
    a32 = load_grey(shot, 0)
    a8 = as8(a32)
    grad_a = gradmag(a32)
    sig0 = noise_sigma(a32)
    sigmas.append(sig0)

    for i in range(1, n):
        b32 = load_grey(shot, i)
        b8 = as8(b32)
        sig = noise_sigma(b32)
        sigmas.append(sig)
        fit = robust_pair(a8, b8)
        rec = dict(i=i)
        if fit is None:
            rec["fail"] = True
            pairs.append(rec)
            a32, a8, grad_a = b32, b8, gradmag(b32)
            continue
        rec["n_tracks"] = fit["n_tracks"]
        rec["n_inliers"] = fit["n_inliers"]
        rec["inlier_frac"] = fit["n_inliers"] / max(1, fit["n_tracks"])
        rec["err"] = fit["err"]
        rec["second"] = fit["second"]
        M = fit["models"]
        rec["M"] = {k: v.tolist() for k, v in M.items()}
        rec["t"] = [float(M["translation"][0, 2]), float(M["translation"][1, 2])]
        rec["euc"] = decompose(M["euclidean"])
        rec["sim"] = decompose(fit["sim"])
        rec["aff"] = decompose(M["affine"])
        rec["sigma"] = sig
        # frame to frame absolute difference, to spot held (duplicated) frames
        rec["raw_mad"] = float(np.abs(a32 - b32).mean())

        ph = photometric(a32, b32, M, sig, grad_a)
        mask = None
        if ph is not None:
            rec["photo"] = ph["res"]
            rec["bg_frac"] = ph["bg_frac"]
            rec["fg_frac"] = ph["fg_frac"]
            rec["fg_mae"] = ph["fg_mae"]
            # ECC sees only background, pushed into frame b's grid and eroded
            mb = warp_into(ph["bg_mask"].astype(np.float32), np.linalg.inv(M["homography"]),
                           a32.shape, cv2.INTER_NEAREST)
            mask = cv2.erode((mb > 0.5).astype(np.uint8),
                             np.ones((9, 9), np.uint8), iterations=2)
        # dense subpixel translation, background only, float precision
        te, cc = ecc_translation(a32, b32, rec["t"], mask)
        if te is not None:
            rec["t_ecc"] = [te[0], te[1]]
            rec["ecc_cc"] = cc
        pairs.append(rec)
        a32, a8, grad_a = b32, b8, gradmag(b32)

    log("  pairwise pass %.1f s, %d pairs, %d failed"
        % (time.time() - t_start, len(pairs), sum(1 for p in pairs if p.get("fail"))))
    return dict(shot=shot, n=n, pairs=pairs, sigma_mean=float(np.mean(sigmas)))


# ---------------------------------------------------------------- reporting helpers

def chain(pairs, n, key="homography"):
    """T[i] maps frame i coordinates into frame 0 coordinates."""
    T = [np.eye(3)]
    for i in range(1, n):
        p = pairs[i - 1]
        M = np.array(p["M"][key]) if not p.get("fail") else np.eye(3)
        T.append(T[-1] @ M)
    return T


def stat(a):
    a = np.asarray(a, float)
    if a.size == 0:
        return dict(n=0)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), max=float(a.max()), min=float(a.min()))


def main():
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "report.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    only = sys.argv[1:] or SHOTS
    summary = {}
    t0 = time.time()

    for shot in only:
        S = run_shot(shot, log)
        pairs = S["pairs"]
        n = S["n"]
        good = [p for p in pairs if not p.get("fail")]

        # ---- 1. model comparison -------------------------------------------------
        log("")
        log("  [1] MODEL FIT, background inlier set (homography RANSAC @ %.1f px)" % RANSAC_PX)
        log("      tracks/pair %s" % stat([p["n_tracks"] for p in good]))
        log("      inlier frac %s" % stat([p["inlier_frac"] for p in good]))
        log("      dense bg mask frac %s" % stat([p["bg_frac"] for p in good if "bg_frac" in p]))
        # two frames each carry independent grain, so their difference has std sigma*sqrt(2)
        # and a half normal mean of sqrt(2/pi)*sigma*sqrt(2) = 1.596*sigma
        log("      grain sigma (Immerkaer, 8 bit levels) mean %.3f -> predicted MAE floor %.3f"
            % (S["sigma_mean"], 1.5958 * S["sigma_mean"]))
        log("      %-12s %8s %8s | %9s %8s %9s %8s %8s" %
            ("model", "geo_rms", "geo_p95", "photo_MAE", "ph_med", "photo_p95", "MAE_flat", "MAE_edge"))
        model_tbl = {}
        for k in ["translation", "euclidean", "affine", "homography",
                  "identity", "resample_roundtrip"]:
            ph = [p["photo"][k]["mae"] for p in good if "photo" in p]
            ph95 = [p["photo"][k].get("p95", float("nan")) for p in good if "photo" in p]
            phf = [p["photo"][k]["mae_flat"] for p in good if "photo" in p]
            phe = [p["photo"][k]["mae_edge"] for p in good if "photo" in p]
            if k in ("identity", "resample_roundtrip"):
                log("      %-12s %8s %8s | %9.4f %8.4f %9s %8.4f %8.4f"
                    % ("(" + k + ")", "-", "-", np.mean(ph), np.median(ph), "-",
                       np.mean(phf), np.mean(phe)))
                model_tbl[k] = dict(photo_mae_mean=float(np.mean(ph)),
                                    photo_mae_flat=float(np.mean(phf)),
                                    photo_mae_edge=float(np.mean(phe)))
                continue
            g = [p["err"][k]["rms"] for p in good]
            g95 = [p["err"][k]["p95"] for p in good]
            log("      %-12s %8.4f %8.4f | %9.4f %8.4f %9.4f %8.4f %8.4f"
                % (k, np.mean(g), np.mean(g95), np.mean(ph), np.median(ph), np.mean(ph95),
                   np.mean(phf), np.mean(phe)))
            model_tbl[k] = dict(geo_rms_mean=float(np.mean(g)), geo_rms_p95=float(np.percentile(g, 95)),
                                geo_rms_max=float(np.max(g)), geo_p95_mean=float(np.mean(g95)),
                                photo_mae_mean=float(np.mean(ph)), photo_mae_med=float(np.median(ph)),
                                photo_p95_mean=float(np.mean(ph95)),
                                photo_mae_flat=float(np.mean(phf)),
                                photo_mae_edge=float(np.mean(phe)),
                                photo_mae_worst=float(np.max(ph)))

        # per pair worst case for the simplest model
        wt = max(good, key=lambda p: p["err"]["translation"]["rms"])
        log("      worst translation pair: i=%d geo_rms=%.3f px  (homography %.3f px)"
            % (wt["i"], wt["err"]["translation"]["rms"], wt["err"]["homography"]["rms"]))

        # ---- second motion -------------------------------------------------------
        sec = [p["second"] for p in good if p.get("second")]
        if sec:
            dt = []
            for p in good:
                if p.get("second"):
                    dt.append(math.hypot(p["second"]["tx"] - p["t"][0],
                                         p["second"]["ty"] - p["t"][1]))
            log("      secondary motion cluster found in %d/%d pairs, n_pts %s"
                % (len(sec), len(good), stat([s["n"] for s in sec])))
            log("      secondary vs background displacement difference px %s" % stat(dt))
            summary_sec = dict(pairs=len(sec), of=len(good), diff=stat(dt),
                               npts=stat([s["n"] for s in sec]))
        else:
            log("      no secondary motion cluster")
            summary_sec = None

        # ---- 2. subpixel ---------------------------------------------------------
        log("")
        log("  [2] TRANSLATION AND SUBPIXEL")
        tx = np.array([p["t"][0] for p in good])
        ty = np.array([p["t"][1] for p in good])
        log("      per pair tx px %s" % stat(tx))
        log("      per pair ty px %s" % stat(ty))
        has_ecc = [p for p in good if "t_ecc" in p]
        ex = np.array([p["t_ecc"][0] for p in has_ecc])
        ey = np.array([p["t_ecc"][1] for p in has_ecc])
        if len(has_ecc):
            d = np.hypot(ex - np.array([p["t"][0] for p in has_ecc]),
                         ey - np.array([p["t"][1] for p in has_ecc]))
            log("      LK-fit vs dense-ECC translation disagreement px %s" % stat(d))
        fx = np.abs(ex - np.round(ex))
        fy = np.abs(ey - np.round(ey))
        log("      |frac| per frame  tx %s" % stat(fx))
        log("      |frac| per frame  ty %s" % stat(fy))
        near_int = float(np.mean((fx < 0.05) & (fy < 0.05))) if len(fx) else float("nan")
        log("      pairs within 0.05 px of an integer step in BOTH axes: %.1f%%" % (100 * near_int))
        hist = np.histogram(np.concatenate([ex - np.round(ex), ey - np.round(ey)]),
                            bins=10, range=(-0.5, 0.5))[0]
        log("      frac histogram (both axes, -0.5..0.5 in 10 bins): %s" % hist.tolist())
        # cumulative offsets, which is what the plate actually needs
        cum = np.cumsum(np.stack([ex, ey], 1), 0)
        cfx = np.abs(cum[:, 0] - np.round(cum[:, 0]))
        cfy = np.abs(cum[:, 1] - np.round(cum[:, 1]))
        log("      |frac| of CUMULATIVE offset from frame 0  x %s" % stat(cfx))
        log("      |frac| of CUMULATIVE offset from frame 0  y %s" % stat(cfy))
        cum_near = float(np.mean((cfx < 0.05) & (cfy < 0.05))) if len(cfx) else float("nan")
        log("      frames whose cumulative offset is within 0.05 px of integer: %.1f%%"
            % (100 * cum_near))

        # ---- cadence -------------------------------------------------------------
        mag = np.hypot(tx, ty)
        raw = np.array([p["raw_mad"] for p in good])
        held = int((mag < 0.05).sum())
        log("      pairs with |t| < 0.05 px (held camera): %d / %d" % (held, len(good)))
        log("      raw adjacent frame MAD (8 bit levels) %s" % stat(raw))
        log("      |t| per pair %s" % stat(mag))
        log("      first 24 |t|: %s" % np.round(mag[:24], 3).tolist())
        log("      first 32 raw MAD: %s" % np.round(raw[:32], 2).tolist())
        fgm = np.array([p.get("fg_mae", float("nan")) for p in good], float)
        fgf = np.array([p.get("fg_frac", float("nan")) for p in good], float)
        fin = np.isfinite(fgm)
        if fin.sum():
            log("      residual on the NON background region (foreground drawing), MAE %s"
                % stat(fgm[fin]))
            log("      non background area fraction %s" % stat(fgf[np.isfinite(fgf)]))
            log("      first 32 foreground MAE: %s" % np.round(fgm[:32], 2).tolist())
            lo = float(np.percentile(fgm[fin], 10))
            hi = float(np.percentile(fgm[fin], 90))
            cut = 0.5 * (lo + hi)
            holdmask = fgm < cut
            log("      foreground MAE p10 %.2f p90 %.2f, pairs below midpoint %.2f: %d/%d"
                % (lo, hi, cut, int(holdmask[fin].sum()), int(fin.sum())))

        # ---- 4. scale and rotation ----------------------------------------------
        log("")
        log("  [4] SCALE AND ROTATION")
        rot = np.array([abs(p["sim"]["rot_deg"]) for p in good])
        sc = np.array([p["sim"]["scale"] for p in good])
        ash = np.array([abs(p["aff"]["shear"]) for p in good])
        asx = np.array([p["aff"]["sx"] for p in good])
        asy = np.array([p["aff"]["sy"] for p in good])
        log("      similarity |rotation| deg %s" % stat(rot))
        log("      similarity scale %s" % stat(sc))
        log("      affine sx %s" % stat(asx))
        log("      affine sy %s" % stat(asy))
        log("      affine |shear| %s" % stat(ash))
        # what the residual rotation/scale is WORTH at the frame corner
        rad = math.radians(float(np.median(rot)))
        r_corner = math.hypot(960, 540)
        log("      median rotation moves the frame corner by %.3f px" % (rad * r_corner))
        log("      median |scale-1| moves the frame corner by %.3f px"
            % (abs(float(np.median(sc)) - 1.0) * r_corner))

        # ---- 3. drift ------------------------------------------------------------
        log("")
        log("  [3] DRIFT, chained adjacent transforms vs direct (0,k) registration")
        Th = chain(pairs, n, "homography")
        Tt = chain(pairs, n, "translation")
        # pick k values that still overlap frame 0 by at least 25 percent horizontally
        drift_rows = []
        ks = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, n - 1]
        ks = sorted(set(k for k in ks if 0 < k < n))
        a32 = load_grey(shot, 0)
        a8 = as8(a32)
        for k in ks:
            off = Tt[k][:2, 2]
            ov_x = 1920 - abs(off[0])
            ov_y = 1080 - abs(off[1])
            if ov_x < 480 or ov_y < 270:
                log("      k=%-4d skipped, overlap %.0f x %.0f px" % (k, max(ov_x, 0), max(ov_y, 0)))
                continue
            b32 = load_grey(shot, k)
            b8 = as8(b32)
            D = direct_register(a8, b8)
            if D is None:
                log("      k=%-4d direct registration failed" % k)
                continue
            # compare on a grid of frame-k points that land inside frame 0
            gx, gy = np.meshgrid(np.linspace(0, 1919, 25), np.linspace(0, 1079, 15))
            pts = np.stack([gx.ravel(), gy.ravel()], 1)
            pd = apply_M(D["H"], pts)
            keep = (pd[:, 0] > -100) & (pd[:, 0] < 2020) & (pd[:, 1] > -100) & (pd[:, 1] < 1180)
            if keep.sum() < 20:
                continue
            pts = pts[keep]
            pd = pd[keep]
            ph_ = apply_M(Th[k], pts)
            pt_ = apply_M(Tt[k], pts)
            e_h = np.linalg.norm(ph_ - pd, axis=1)
            e_t = np.linalg.norm(pt_ - pd, axis=1)
            dt_h = Th[k][:2, 2] - D["H"][:2, 2] / D["H"][2, 2]
            row = dict(k=k, n_direct=D["n"],
                       chainH_rms=float(np.sqrt((e_h ** 2).mean())), chainH_max=float(e_h.max()),
                       chainT_rms=float(np.sqrt((e_t ** 2).mean())), chainT_max=float(e_t.max()),
                       direct_t=[float(D["T"][0, 2]), float(D["T"][1, 2])],
                       chain_t=[float(Tt[k][0, 2]), float(Tt[k][1, 2])],
                       overlap=[float(ov_x), float(ov_y)])
            drift_rows.append(row)
            log("      k=%-4d n=%-5d chain(H) vs direct rms %7.3f max %7.3f px | "
                "chain(T) vs direct rms %7.3f max %7.3f px | "
                "chainT t=(%.2f,%.2f) directT t=(%.2f,%.2f)"
                % (k, D["n"], row["chainH_rms"], row["chainH_max"],
                   row["chainT_rms"], row["chainT_max"],
                   row["chain_t"][0], row["chain_t"][1],
                   row["direct_t"][0], row["direct_t"][1]))

        # ---- 5. mosaic -----------------------------------------------------------
        log("")
        log("  [5] MOSAIC EXTENT (union of all frames, chained homography)")
        corners = np.array([[0, 0], [1919, 0], [1919, 1079], [0, 1079]], float)
        allc = np.vstack([apply_M(Th[i], corners) for i in range(n)])
        x0, y0 = allc.min(0)
        x1, y1 = allc.max(0)
        W, H = x1 - x0, y1 - y0
        allc_t = np.vstack([apply_M(Tt[i], corners) for i in range(n)])
        tx0, ty0 = allc_t.min(0)
        tx1, ty1 = allc_t.max(0)
        log("      chained homography bbox %.1f x %.1f px = %.2f Mpx  (%.2f frames)"
            % (W, H, W * H / 1e6, W * H / (1920 * 1080)))
        log("      chained translation bbox %.1f x %.1f px = %.2f Mpx  (%.2f frames)"
            % (tx1 - tx0, ty1 - ty0, (tx1 - tx0) * (ty1 - ty0) / 1e6,
               (tx1 - tx0) * (ty1 - ty0) / (1920 * 1080)))
        log("      net camera travel (chained translation) dx=%.1f dy=%.1f px"
            % (Tt[n - 1][0, 2], Tt[n - 1][1, 2]))

        summary[shot] = dict(
            n_frames=n, models=model_tbl, second=summary_sec,
            grain_sigma=S["sigma_mean"],
            tx=stat(tx), ty=stat(ty), frac_x=stat(fx), frac_y=stat(fy),
            near_integer_frac=near_int, cum_frac_x=stat(cfx), cum_frac_y=stat(cfy),
            cum_near_integer_frac=cum_near,
            held_pairs=held, tmag=stat(mag),
            rot_deg=stat(rot), scale=stat(sc), shear=stat(ash),
            drift=drift_rows,
            mosaic=dict(w=float(W), h=float(H), mpx=float(W * H / 1e6),
                        frames=float(W * H / (1920 * 1080)),
                        travel=[float(Tt[n - 1][0, 2]), float(Tt[n - 1][1, 2])]),
            tmag_series=[float(x) for x in mag],
            inlier_frac=stat([p["inlier_frac"] for p in good]),
        )
        json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
        log("  elapsed total %.1f s" % (time.time() - t0))

    log("")
    log("TOTAL RUNTIME %.1f s" % (time.time() - t0))
    logf.close()


if __name__ == "__main__":
    main()
