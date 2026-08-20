#!/usr/bin/env python3
"""
probe_layers.py

How far does a SINGLE global background motion model get us, and what breaks it.

Stage A (full res, adjacent pairs)
  Fit dominant global motion (partial affine, RANSAC over pyramidal LK matches).
  Warp, measure residual, threshold against a grain-aware + gradient-aware bound,
  connected-component the unexplained part, report size distribution.
  Also fit a SECOND partial affine to the RANSAC outliers, and histogram the raw
  match displacements to look for a bimodal dx (two rigid layers).

Stage B (half res, mosaic)
  Chain the pairwise models into frame -> frame0 transforms, build a mosaic-space
  stack of every frame, then per mosaic pixel:
    coverage count, temporal median, deviation runs (count / mean / longest),
    classification into static / passing-occluder / dynamic-flicker,
    background-sample count (the real ceiling on robust aggregation).

Loading rule: cv2.imread(..., IMREAD_UNCHANGED) -> uint16 BGR. PIL truncates to 8 bit.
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
SHOTS = ['market-pan', 'street-busy', 'long-pan', 'cart-parallax']

SCALE = 0.5            # mosaic analysis resolution
MAX_CORNERS = 4000
LK_WIN = (21, 21)
LK_LEVELS = 4
RANSAC_PX = 1.0
HELD_PX = 0.25         # |median match displacement| below this -> held (drawn on twos/threes)

cv2.setNumThreads(16)


def log(*a):
    print(*a, flush=True)


def robust_scale(x):
    x = np.asarray(x, np.float64).ravel()
    if x.size == 0:
        return 0.0
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def pct(a, ps):
    a = np.asarray(a, np.float64)
    if a.size == 0:
        return [0.0] * len(ps)
    return [float(v) for v in np.percentile(a, ps)]


def load_gray(path):
    """uint16 BGR PNG -> float32 luma on a 0..255 scale (full 16 bit precision kept)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError('cannot read ' + path)
    assert img.dtype == np.uint16, (path, img.dtype)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)          # uint16
    return g.astype(np.float32) * (255.0 / 65535.0)


def track(prev, cur):
    """Pyramidal LK with forward-backward check. Returns (p0, p1) float32 Nx2."""
    p8 = cv2.convertScaleAbs(prev)
    c8 = cv2.convertScaleAbs(cur)
    p0 = cv2.goodFeaturesToTrack(p8, maxCorners=MAX_CORNERS, qualityLevel=0.005,
                                 minDistance=7, blockSize=7)
    if p0 is None or len(p0) < 12:
        return None, None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(p8, c8, p0, None, winSize=LK_WIN,
                                         maxLevel=LK_LEVELS, criteria=crit)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(c8, p8, p1, None, winSize=LK_WIN,
                                          maxLevel=LK_LEVELS, criteria=crit)
    ok = (st.ravel() == 1) & (st2.ravel() == 1)
    fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
    ok &= fb < 1.0
    if ok.sum() < 12:
        return None, None
    return p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]


def fit_affine(a, b):
    """b = A a. Returns (3x3 H, inlier bool) or (None, None)."""
    if a is None or len(a) < 6:
        return None, None
    M, inl = cv2.estimateAffinePartial2D(a.reshape(-1, 1, 2), b.reshape(-1, 1, 2),
                                         method=cv2.RANSAC,
                                         ransacReprojThreshold=RANSAC_PX,
                                         maxIters=4000, confidence=0.999,
                                         refineIters=20)
    if M is None:
        return None, None
    H = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    return H, (inl.ravel().astype(bool) if inl is not None else np.ones(len(a), bool))


def center_disp(H, w, h):
    """Displacement the model applies at the image centre, in px."""
    c = np.array([w * 0.5, h * 0.5, 1.0])
    d = H @ c
    return float(d[0] - c[0]), float(d[1] - c[1])


def dx_modes(a, b, bin_w=0.5):
    """Histogram raw match dx. Return the top peaks (centre, share of matches)."""
    dx = (b[:, 0] - a[:, 0])
    lo, hi = np.floor(dx.min()) - 1, np.ceil(dx.max()) + 1
    nb = max(4, int((hi - lo) / bin_w))
    hist, edges = np.histogram(dx, bins=nb, range=(lo, hi))
    # smooth a touch so grain-level jitter does not split a mode
    k = np.array([1, 2, 3, 2, 1], np.float64)
    k /= k.sum()
    sm = np.convolve(hist.astype(np.float64), k, mode='same')
    peaks = []
    for i in range(1, len(sm) - 1):
        if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] > 0.03 * sm.max():
            peaks.append((float(0.5 * (edges[i] + edges[i + 1])), float(sm[i])))
    peaks.sort(key=lambda p: -p[1])
    tot = sm.sum() + 1e-9
    return [(c, v / tot) for c, v in peaks[:3]]


# ----------------------------------------------------------------------------
# Stage A
# ----------------------------------------------------------------------------

def stage_a(name, files):
    h, w = None, None
    Hs = [np.eye(3)]           # frame i -> frame 0
    pairs = []
    half_stack = []

    prev = None
    grain_samples = []
    comp_areas_all = []
    unexp_fracs = []

    for i, f in enumerate(files):
        g = load_gray(f)
        if h is None:
            h, w = g.shape
        small = cv2.resize(g, (int(w * SCALE), int(h * SCALE)), interpolation=cv2.INTER_AREA)
        half_stack.append(np.clip(small, 1, 255).astype(np.uint8))

        if prev is not None:
            rec = pair_stats(prev, g, i)
            pairs.append(rec)
            if rec['H'] is not None:
                Hs.append(Hs[-1] @ np.linalg.inv(rec['H']))
            else:
                Hs.append(Hs[-1].copy())
            if rec['grain_sigma'] is not None:
                grain_samples.append(rec['grain_sigma'])
            comp_areas_all.append(rec['comp_areas'])
            unexp_fracs.append(rec['unexplained_frac'])
        prev = g

    return dict(h=h, w=w, Hs=Hs, pairs=pairs, half=half_stack,
                grain=grain_samples, comp_areas=comp_areas_all,
                unexp=unexp_fracs)


def pair_stats(prev, cur, idx):
    h, w = prev.shape
    a, b = track(prev, cur)
    rec = dict(idx=idx, H=None, n_match=0, n_in1=0, n_in2=0,
               d1=(0.0, 0.0), d2=None, unexplained_frac=None,
               comp_areas=np.zeros(0, np.int64), grain_sigma=None,
               med_disp=0.0, modes=[], in2_spread=None, in2_resid=None,
               comps=[])
    # ---- cadence signal: raw frame-to-frame difference, no motion model ----
    rd = np.abs(prev - cur)
    rec['raw_mean_abs'] = float(rd.mean())
    rec['raw_frac_gt2'] = float((rd > 2.0).mean())
    rec['raw_max'] = float(rd.max())
    del rd
    if a is None:
        return rec
    rec['n_match'] = int(len(a))
    disp = np.linalg.norm(b - a, axis=1)
    rec['med_disp'] = float(np.median(disp))
    rec['modes'] = dx_modes(a, b)

    H1, inl = fit_affine(a, b)
    if H1 is None:
        return rec
    rec['H'] = H1
    rec['n_in1'] = int(inl.sum())
    rec['d1'] = center_disp(H1, w, h)

    # second model on the outliers of the first
    out_a, out_b = a[~inl], b[~inl]
    if len(out_a) >= 12:
        H2, inl2 = fit_affine(out_a, out_b)
        if H2 is not None and inl2.sum() >= 10:
            rec['n_in2'] = int(inl2.sum())
            rec['d2'] = center_disp(H2, w, h)
            pin = out_a[inl2]
            proj = (H2 @ np.hstack([pin, np.ones((len(pin), 1))]).T).T[:, :2]
            rec['in2_resid'] = float(np.median(np.linalg.norm(proj - out_b[inl2], axis=1)))
            rec['in2_spread'] = (float(pin[:, 0].std()), float(pin[:, 1].std()),
                                 float(pin[:, 0].mean()), float(pin[:, 1].mean()))

    # ---- residual map: warp cur back into prev's frame ----
    Hinv = np.linalg.inv(H1)[:2]
    warped = cv2.warpAffine(cur, Hinv, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    vmask = cv2.warpAffine(np.ones((h, w), np.float32), Hinv, (w, h),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=0)
    valid = cv2.erode((vmask > 0.999).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    pb = cv2.GaussianBlur(prev, (0, 0), 1.0)
    wb = cv2.GaussianBlur(warped, (0, 0), 1.0)
    diff = np.abs(pb - wb)

    gx = cv2.Sobel(wb, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(wb, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = cv2.dilate(cv2.magnitude(gx, gy), np.ones((3, 3), np.uint8))

    lowg = valid & (grad < 2.0)
    if lowg.sum() > 10000:
        s = robust_scale(diff[lowg])
        rec['grain_sigma'] = s / np.sqrt(2.0)   # per-frame grain, diff is of two frames
    else:
        s = robust_scale(diff[valid])
        rec['grain_sigma'] = None

    thr = max(4.0 * s, 3.0) + 0.5 * grad        # 0.5 px of allowed misalignment
    mask = (diff > thr) & valid
    m8 = mask.astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    nvalid = int(valid.sum())
    rec['unexplained_frac'] = float(m8.sum() / max(nvalid, 1))
    rec['unexplained_frac_raw'] = float(mask.sum() / max(nvalid, 1))
    rec['thr_base'] = float(max(4.0 * s, 3.0))

    n, lab, stats, cent = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n > 1:
        rec['comp_areas'] = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
        # per-component motion: is this component a RIGID slab with its own
        # translation (a parallax layer) or a deforming drawing (a character)?
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:6]
        ai = np.round(a).astype(np.int32)
        inb = (ai[:, 0] >= 0) & (ai[:, 0] < w) & (ai[:, 1] >= 0) & (ai[:, 1] < h)
        lb = np.full(len(a), -1, np.int32)
        lb[inb] = lab[ai[inb, 1], ai[inb, 0]]
        d = b - a
        for k in order:
            cid = k + 1
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 1500:
                continue
            # only matches the DOMINANT model failed to explain: those are the
            # ones that actually belong to whatever is moving differently.
            sel = (lb == cid) & (~inl)
            if sel.sum() < 8:
                continue
            dd = d[sel]
            rec['comps'].append(dict(
                area=area, n=int(sel.sum()),
                dx=float(np.median(dd[:, 0])), dy=float(np.median(dd[:, 1])),
                mad_x=robust_scale(dd[:, 0]), mad_y=robust_scale(dd[:, 1]),
                cx=float(cent[cid][0]), cy=float(cent[cid][1])))
    return rec


# ----------------------------------------------------------------------------
# Stage B: mosaic
# ----------------------------------------------------------------------------

def build_mosaic(name, h, w, Hs, half):
    S = np.diag([SCALE, SCALE, 1.0])
    Sinv = np.diag([1.0 / SCALE, 1.0 / SCALE, 1.0])
    Hh = [S @ H @ Sinv for H in Hs]
    hh, ww = half[0].shape

    corners = np.array([[0, 0, 1], [ww, 0, 1], [ww, hh, 1], [0, hh, 1]], np.float64).T
    xs, ys = [], []
    for H in Hh:
        p = H @ corners
        xs += list(p[0]); ys += list(p[1])
    x0, x1 = np.floor(min(xs)), np.ceil(max(xs))
    y0, y1 = np.floor(min(ys)), np.ceil(max(ys))
    MW, MH = int(x1 - x0), int(y1 - y0)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)

    n = len(half)
    log('  mosaic %dx%d (half res), %d frames, %.0f MB' % (MW, MH, n, n * MW * MH / 1e6))
    stack = np.zeros((n, MH, MW), np.uint8)
    ones = np.ones((hh, ww), np.float32)
    for i in range(n):
        M = (T @ Hh[i])[:2]
        wimg = cv2.warpAffine(half[i].astype(np.float32), M, (MW, MH),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
        vm = cv2.warpAffine(ones, M, (MW, MH), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        v = cv2.erode((vm > 0.999).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        stack[i] = np.where(v, np.clip(wimg, 1, 255), 0).astype(np.uint8)
    travel_full = (max(xs) - min(xs) - ww) / SCALE
    return stack, travel_full, (MW, MH)


def analyse_mosaic(name, stack, new_drawing):
    n, MH, MW = stack.shape
    valid_cnt = np.zeros((MH, MW), np.int32)
    draw_cnt = np.zeros((MH, MW), np.int32)     # coverage in DISTINCT drawings
    med = np.zeros((MH, MW), np.uint8)
    out_cnt = np.zeros((MH, MW), np.int32)
    bright_cnt = np.zeros((MH, MW), np.int32)   # outlier frames brighter than the median
    n_runs = np.zeros((MH, MW), np.int32)
    longest = np.zeros((MH, MW), np.int32)
    per_frame_out = np.zeros(n, np.int64)
    per_frame_valid = np.zeros(n, np.int64)
    contig = np.zeros((MH, MW), bool)
    nd = np.asarray(new_drawing, bool)

    # a first pass to get the global temporal scale, on a subsample
    rs = np.random.default_rng(0)
    ys = rs.integers(0, MH, 4000)
    xs = rs.integers(0, MW, 4000)
    samp = stack[:, ys, xs].astype(np.float32)
    samp[samp == 0] = np.nan
    with np.errstate(all='ignore'):
        cm = np.nanmedian(samp, axis=0)
        mad = np.nanmedian(np.abs(samp - cm[None]), axis=0)
    mad = mad[np.isfinite(mad)]
    tmad = float(np.median(mad)) if mad.size else 1.0
    T_base = max(5.0 * tmad, 8.0)

    CH = 96
    for r0 in range(0, MH, CH):
        r1 = min(MH, r0 + CH)
        blk = stack[:, r0:r1, :]                       # n x R x W uint8, 0 = invalid
        v = blk > 0
        cnt = v.sum(0).astype(np.int32)
        valid_cnt[r0:r1] = cnt

        srt = np.sort(blk, axis=0)                     # zeros first
        n_inv = (n - cnt)
        idx = np.clip(n_inv + (cnt - 1) // 2, 0, n - 1)
        m = np.take_along_axis(srt, idx[None], axis=0)[0]
        m = np.where(cnt > 0, m, 0).astype(np.uint8)
        med[r0:r1] = m
        del srt

        # gradient-aware threshold, from the median plate itself
        mf = m.astype(np.float32)
        gx = cv2.Sobel(mf, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(mf, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        grad = cv2.dilate(cv2.magnitude(gx, gy), np.ones((3, 3), np.uint8))
        thr = (T_base + 0.6 * grad).astype(np.float32)

        draw_cnt[r0:r1] = v[nd].sum(0).astype(np.int32)

        sd = blk.astype(np.float32) - mf[None]
        d = np.abs(sd)
        o = v & (d > thr[None]) & (cnt[None] >= 3)
        bright_cnt[r0:r1] = (o & (sd > 0)).sum(0)
        del d, sd

        out_cnt[r0:r1] = o.sum(0)
        per_frame_out += o.reshape(n, -1).sum(1)
        per_frame_valid += v.reshape(n, -1).sum(1)

        starts = o[0].astype(np.int32).copy()
        cur = o[0].astype(np.int32).copy()
        lng = cur.copy()
        for t in range(1, n):
            starts += (o[t] & ~o[t - 1])
            cur = np.where(o[t], cur + 1, 0)
            lng = np.maximum(lng, cur)
        n_runs[r0:r1] = starts
        longest[r0:r1] = lng

        # is each pixel's validity a contiguous frame interval?
        any_v = cnt > 0
        first = np.argmax(v, axis=0)
        last = n - 1 - np.argmax(v[::-1], axis=0)
        contig[r0:r1] = (~any_v) | (cnt == (last - first + 1))
        del blk, v, o

    inside = valid_cnt >= 1
    core = valid_cnt >= 3
    bg_cnt = valid_cnt - out_cnt

    mean_run = np.where(n_runs > 0, out_cnt / np.maximum(n_runs, 1), 0.0)

    static = core & (n_runs == 0)
    passing = core & (n_runs >= 1) & (longest >= 3) & (mean_run >= 2.5)
    flicker = core & (n_runs >= 2) & (mean_run <= 2.0) & (longest <= 3)
    other = core & ~static & ~passing & ~flicker

    A = float(core.sum())
    res = {}
    res['mosaic_px'] = int(inside.sum())
    res['core_px'] = int(core.sum())
    res['temporal_mad_median'] = tmad
    res['thr_base'] = T_base
    res['validity_contiguous_frac'] = float(contig[inside].mean())

    # Q5 coverage
    vc = valid_cnt[inside]
    res['coverage'] = {
        '1': float((vc == 1).mean()),
        '2-5': float(((vc >= 2) & (vc <= 5)).mean()),
        '6-20': float(((vc >= 6) & (vc <= 20)).mean()),
        '21+': float((vc >= 21).mean()),
        'median': float(np.median(vc)),
    }
    dc = draw_cnt[inside]
    res['coverage_distinct_drawings'] = {
        'n_distinct_drawings_in_shot': int(nd.sum()),
        '1': float((dc == 1).mean()),
        '2-5': float(((dc >= 2) & (dc <= 5)).mean()),
        '6-20': float(((dc >= 6) & (dc <= 20)).mean()),
        '21+': float((dc >= 21).mean()),
        'median': float(np.median(dc)),
    }
    bc = bg_cnt[inside]
    res['bg_sample_count'] = {
        '0_UNKNOWN': float((bc == 0).mean()),
        '1': float((bc == 1).mean()),
        '2-5': float(((bc >= 2) & (bc <= 5)).mean()),
        '6-20': float(((bc >= 6) & (bc <= 20)).mean()),
        '21+': float((bc >= 21).mean()),
        'median': float(np.median(bc)),
    }
    # restricted to pixels that are ever occluded (the ones that need filling)
    need = inside & (out_cnt > 0)
    if need.sum() > 0:
        bcn = bg_cnt[need]
        res['bg_sample_count_where_occluded'] = {
            'px_share_of_mosaic': float(need.sum() / max(inside.sum(), 1)),
            '0_UNKNOWN': float((bcn == 0).mean()),
            '1': float((bcn == 1).mean()),
            '2-5': float(((bcn >= 2) & (bcn <= 5)).mean()),
            '6+': float((bcn >= 6).mean()),
            'median': float(np.median(bcn)),
        }

    # Q3 per-frame non-background share
    shares = per_frame_out / np.maximum(per_frame_valid, 1)
    res['nonbg_share_per_frame'] = {
        'mean': float(shares.mean()), 'median': float(np.median(shares)),
        'p10': float(np.percentile(shares, 10)), 'p90': float(np.percentile(shares, 90)),
        'max': float(shares.max()),
    }
    # occlusion duration
    occ = core & (n_runs >= 1)
    if occ.sum() > 0:
        L = longest[occ]
        res['occlusion_longest_run_frames'] = dict(
            zip(['p50', 'p75', 'p90', 'p99', 'max'],
                pct(L, [50, 75, 90, 99, 100])))
        res['occlusion_total_frames'] = dict(
            zip(['p50', 'p90', 'p99', 'max'], pct(out_cnt[occ], [50, 90, 99, 100])))
        nev = core & (bg_cnt == 0)
        res['never_revealed_share_of_core'] = float(nev.sum() / max(A, 1))

    # Q4 raw joint distribution of (n_runs, mean run length): the classification
    # above is a summary of this, so report the thing it summarises.
    rh = {}
    for lo, hi, key in [(0, 0, '0'), (1, 1, '1'), (2, 2, '2'), (3, 5, '3-5'), (6, 10**9, '6+')]:
        sel = core & (n_runs >= lo) & (n_runs <= hi)
        rh[key] = {
            'share_of_core': float(sel.sum() / max(A, 1)),
            'mean_run_len': float(mean_run[sel].mean()) if sel.sum() else 0.0,
            'mean_longest_run': float(longest[sel].mean()) if sel.sum() else 0.0,
            'bright_share_of_outliers': float(bright_cnt[sel].sum() / max(out_cnt[sel].sum(), 1))
            if sel.sum() else 0.0,
        }
    res['run_count_histogram'] = rh

    # Q4 classification
    res['classes_share_of_core'] = {
        'static': float(static.sum() / max(A, 1)),
        'passing_occluder': float(passing.sum() / max(A, 1)),
        'dynamic_flicker': float(flicker.sum() / max(A, 1)),
        'other': float(other.sum() / max(A, 1)),
    }
    if flicker.sum() > 0:
        res['flicker_bright_share_of_its_outliers'] = float(
            bright_cnt[flicker].sum() / max(out_cnt[flicker].sum(), 1))
        res['flicker_mean_run_len'] = float(mean_run[flicker].mean())
        res['flicker_events_per_pixel_mean'] = float(n_runs[flicker].mean())
    if passing.sum() > 0:
        res['passing_bright_share_of_its_outliers'] = float(
            bright_cnt[passing].sum() / max(out_cnt[passing].sum(), 1))

    # spatial character of the flicker class: is it one blob or spread out?
    fm = flicker.astype(np.uint8)
    fm = cv2.morphologyEx(fm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ncc, _, st, _ = cv2.connectedComponentsWithStats(fm, connectivity=8)
    if ncc > 1:
        ar = st[1:, cv2.CC_STAT_AREA]
        res['flicker_components'] = {
            'n': int(ncc - 1),
            'median_area_px_half': float(np.median(ar)),
            'p90_area_px_half': float(np.percentile(ar, 90)),
            'max_area_px_half': int(ar.max()),
            'frac_area_in_comps_lt_50px': float(ar[ar < 50].sum() / max(ar.sum(), 1)),
            'frac_area_in_comps_gt_1000px': float(ar[ar > 1000].sum() / max(ar.sum(), 1)),
        }
    else:
        res['flicker_components'] = {'n': 0}

    # dumps
    cv2.imwrite(os.path.join(OUT_DIR, name + '_median.png'), med)
    vis = np.zeros((MH, MW, 3), np.uint8)
    vis[static] = (60, 60, 60)
    vis[passing] = (0, 0, 255)
    vis[flicker] = (0, 255, 255)
    vis[other] = (0, 140, 255)
    cv2.imwrite(os.path.join(OUT_DIR, name + '_classes.png'), vis)
    cov = np.clip(valid_cnt, 0, 60) * 4
    cv2.imwrite(os.path.join(OUT_DIR, name + '_coverage.png'), cov.astype(np.uint8))
    return res


# ----------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    only = sys.argv[1:] if len(sys.argv) > 1 else SHOTS
    allres = {}
    for name in only:
        t0 = time.time()
        d = os.path.join(SHOTS_DIR, name)
        files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.png')]
        cap = int(os.environ.get('MAX_FRAMES', '0'))
        if cap:
            files = files[:cap]
        log('=' * 78)
        log('%s : %d frames' % (name, len(files)))
        A = stage_a(name, files)
        log('  stage A %.1fs' % (time.time() - t0))

        pairs = A['pairs']
        R = {'n_frames': len(files)}

        grain = [p['grain_sigma'] for p in pairs if p['grain_sigma']]
        R['grain_sigma_luma_0_255'] = float(np.median(grain)) if grain else None
        R['residual_threshold_base_median'] = float(np.median(
            [p['thr_base'] for p in pairs if p.get('thr_base')]))

        # ---- cadence, from the RAW frame difference (no motion model) ----
        rf = np.array([p['raw_frac_gt2'] for p in pairs])
        rm = np.array([p['raw_mean_abs'] for p in pairs])
        dup = rf < 0.02                      # near-identical frames: a held drawing
        new_drawing = np.concatenate([[True], ~dup])
        # run lengths of held drawings = the cadence
        runs, c = [], 1
        for x in dup:
            if x:
                c += 1
            else:
                runs.append(c); c = 1
        runs.append(c)
        rr, cc = np.unique(np.array(runs), return_counts=True)
        R['cadence_raw'] = {
            'distinct_drawings': int(new_drawing.sum()),
            'frames': len(files),
            'frames_per_drawing_mean': float(len(files) / max(new_drawing.sum(), 1)),
            'duplicate_pair_share': float(dup.mean()),
            'hold_length_histogram': {str(int(k)): int(v) for k, v in zip(rr, cc)},
            'raw_frac_gt2_dup_median': float(np.median(rf[dup])) if dup.any() else None,
            'raw_frac_gt2_new_median': float(np.median(rf[~dup])) if (~dup).any() else None,
            'raw_mean_abs_dup_median': float(np.median(rm[dup])) if dup.any() else None,
            'pattern_first48': ''.join('.' if x else 'N' for x in dup[:48]),
        }

        ufa = np.array([p['unexplained_frac'] for p in pairs])
        ufr = np.array([p['unexplained_frac_raw'] for p in pairs])
        uf = ufa[~dup]                       # only pairs where the drawing changed
        R['explained_frac_changed_pairs'] = {
            'mean': float(1 - uf.mean()), 'median': float(1 - np.median(uf)),
            'p10': float(1 - np.percentile(uf, 90)), 'min': float(1 - uf.max()),
        }
        R['unexplained_frac_changed_pairs'] = {
            'mean': float(uf.mean()), 'median': float(np.median(uf)),
            'p90': float(np.percentile(uf, 90)), 'max': float(uf.max()),
            'mean_before_3x3_open': float(ufr[~dup].mean()),
        }
        R['unexplained_frac_all_pairs_mean'] = float(ufa.mean())
        R['unexplained_frac_duplicate_pairs_mean'] = float(ufa[dup].mean()) if dup.any() else None

        areas = np.concatenate([p['comp_areas'] for p in pairs
                                if len(p['comp_areas']) and not dup[p['idx'] - 1]])
        tot = float(areas.sum())
        npairs = max(int((~dup).sum()), 1)
        R['components'] = {
            'per_pair_mean_count': float(len(areas) / npairs),
            'area_px_p50': float(np.median(areas)), 'area_px_p90': float(np.percentile(areas, 90)),
            'area_px_p99': float(np.percentile(areas, 99)), 'area_px_max': int(areas.max()),
            'count_share_lt_25px': float((areas < 25).mean()),
            'count_share_lt_100px': float((areas < 100).mean()),
            'area_share_in_comps_lt_100px': float(areas[areas < 100].sum() / tot),
            'area_share_in_comps_100_2000px': float(areas[(areas >= 100) & (areas < 2000)].sum() / tot),
            'area_share_in_comps_ge_2000px': float(areas[areas >= 2000].sum() / tot),
            'per_pair_mean_count_ge_2000px': float((areas >= 2000).sum() / npairs),
        }

        # camera motion of the dominant model
        d1 = np.array([p['d1'] for p in pairs])
        camov = np.hypot(d1[:, 0], d1[:, 1]) > HELD_PX
        moving = ~dup                        # "the drawing changed"
        R['dominant_motion'] = {
            'camera_moving_pair_share': float(camov.mean()),
            'dx_per_changed_pair_median': float(np.median(d1[moving, 0])) if moving.any() else 0.0,
            'dy_per_changed_pair_median': float(np.median(d1[moving, 1])) if moving.any() else 0.0,
            'abs_disp_p90_px': float(np.percentile(np.hypot(d1[:, 0], d1[:, 1]), 90)),
            'inlier_share_of_matches': float(np.median([p['n_in1'] / max(p['n_match'], 1)
                                                        for p in pairs if p['n_match']])),
            'median_matches': float(np.median([p['n_match'] for p in pairs])),
        }

        # second layer, on pairs where the drawing changed
        sec = [p for i, p in enumerate(pairs) if p['d2'] is not None and moving[i]]
        L2 = {'pairs_with_2nd_model': len(sec), 'changed_pairs': int(moving.sum())}
        if sec:
            dx2 = np.array([p['d2'][0] for p in sec])
            dy2 = np.array([p['d2'][1] for p in sec])
            dx1 = np.array([p['d1'][0] for p in sec])
            n2 = np.array([p['n_in2'] for p in sec])
            nm = np.array([p['n_match'] for p in sec])
            rel = dx2 - dx1
            ratio = dx2 / np.where(np.abs(dx1) > 0.5, dx1, np.nan)
            L2.update({
                'dx2_median': float(np.median(dx2)), 'dx2_mad': robust_scale(dx2),
                'dy2_median': float(np.median(dy2)), 'dy2_mad': robust_scale(dy2),
                'dx1_median': float(np.median(dx1)),
                'rel_dx_median': float(np.median(rel)), 'rel_dx_mad': robust_scale(rel),
                'ratio_dx2_over_dx1_median': float(np.nanmedian(ratio)),
                'ratio_mad': robust_scale(ratio[np.isfinite(ratio)]),
                'inliers2_median': float(np.median(n2)),
                'inliers2_share_of_matches': float(np.median(n2 / nm)),
                'inlier2_reproj_resid_px_median': float(np.median([p['in2_resid'] for p in sec])),
                'inlier2_spread_x_px_median': float(np.median([p['in2_spread'][0] for p in sec])),
                'inlier2_spread_y_px_median': float(np.median([p['in2_spread'][1] for p in sec])),
                'inlier2_centroid_x_median': float(np.median([p['in2_spread'][2] for p in sec])),
                'inlier2_centroid_y_median': float(np.median([p['in2_spread'][3] for p in sec])),
            })
        R['second_layer'] = L2

        bim = [p['modes'] for i, p in enumerate(pairs) if moving[i] and len(p['modes']) >= 2]
        R['dx_bimodality'] = {
            'changed_pairs_with_2plus_dx_modes': len(bim),
            'changed_pairs': int(moving.sum()),
            'mode_gap_px_median': float(np.median([abs(m[0][0] - m[1][0]) for m in bim])) if bim else None,
            'second_mode_share_median': float(np.median([m[1][1] for m in bim])) if bim else None,
        }

        # ---- per-component motion: rigid slab vs deforming drawing ----
        comps = []
        for i, p in enumerate(pairs):
            if not moving[i]:
                continue
            for c in p['comps']:
                c = dict(c)
                c['rel_dx'] = c['dx'] - d1[i, 0]
                c['rel_dy'] = c['dy'] - d1[i, 1]
                comps.append(c)
        if comps:
            mx = np.array([c['mad_x'] for c in comps])
            my = np.array([c['mad_y'] for c in comps])
            rdx = np.array([c['rel_dx'] for c in comps])
            rdy = np.array([c['rel_dy'] for c in comps])
            ar = np.array([c['area'] for c in comps])
            rigid = (mx < 0.6) & (my < 0.6)
            R['large_components'] = {
                'n': len(comps), 'per_changed_pair': float(len(comps) / npairs),
                'area_px_median': float(np.median(ar)),
                'within_comp_disp_mad_x_p50': float(np.median(mx)),
                'within_comp_disp_mad_x_p90': float(np.percentile(mx, 90)),
                'rigid_share_mad_below_0p6px': float(rigid.mean()),
                'rel_dx_p10_p50_p90': pct(rdx, [10, 50, 90]),
                'rel_dy_p10_p50_p90': pct(rdy, [10, 50, 90]),
                'rel_dx_median_of_rigid': float(np.median(rdx[rigid])) if rigid.any() else None,
                'rel_dx_mad_of_rigid': robust_scale(rdx[rigid]) if rigid.any() else None,
                'share_rel_dx_gt_1px': float((np.abs(rdx) > 1.0).mean()),
            }
        else:
            R['large_components'] = {'n': 0}

        log('  building mosaic')
        stack, travel, dims = build_mosaic(name, A['h'], A['w'], A['Hs'], A['half'])
        del A
        R['net_camera_travel_px_full_res'] = float(travel)
        R['mosaic_dims_half_res'] = list(dims)
        R.update(analyse_mosaic(name, stack, new_drawing))
        del stack
        R['runtime_s'] = round(time.time() - t0, 1)
        R = clean(R)
        allres[name] = R
        log(json.dumps(R, indent=2, sort_keys=True))
        log('  total %.1fs' % (time.time() - t0))

    with open(os.path.join(OUT_DIR, 'results.json'), 'w') as f:
        json.dump(allres, f, indent=2, sort_keys=True)
    log('wrote ' + os.path.join(OUT_DIR, 'results.json'))


if __name__ == '__main__':
    main()
