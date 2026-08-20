#!/usr/bin/env python3
"""
probe_plate_layers.py  -- how far does ONE global background motion model get us?

(Authored as probes/probe_layers.py; that path was concurrently taken by another
probe in the same session, so this copy carries a distinct name. Results in
probes/out/results.json were produced by exactly this code.)

Stage A, full res, every adjacent pair:
  - cadence from the raw frame difference (held drawings are not bit identical,
    so the split is on the log-scale gap in mean |diff|, not on a fixed floor)
  - dominant global motion: partial affine (scale, rotation, translation) fitted
    by RANSAC over pyramidal LK matches with a forward-backward check
  - residual map after warping, thresholded against measured grain plus a local
    gradient allowance for half a pixel of misalignment
  - a SECOND global model fitted to features found only inside the unexplained
    region, then a DENSE test of how much of the frame that second model adds
  - dense DIS flow, minus the model's own flow field, so the modes of the
    RESIDUAL flow expose extra rigid layers. This works for a dolly as well as
    a pan, where raw-flow modes only work for a pan.

Stage B, half res, mosaic:
  chain the pairwise models, warp every frame into one mosaic, then per mosaic
  pixel: coverage in frames and in DISTINCT DRAWINGS, temporal median, outlier
  runs (count / mean length / longest), bright-transient share, and the count of
  usable background samples, which is the ceiling on robust aggregation.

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

SCALE = 0.5
MAX_CORNERS = 4000
LK_WIN = (21, 21)
LK_LEVELS = 5
RANSAC_PX = 1.0
STACK_BYTE_BUDGET = 1.1e9

cv2.setNumThreads(16)
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def log(*a):
    print(*a, flush=True)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def robust_scale(x):
    x = np.asarray(x, np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def pct(a, ps):
    a = np.asarray(a, np.float64).ravel()
    if a.size == 0:
        return [0.0] * len(ps)
    return [float(v) for v in np.percentile(a, ps)]


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError('cannot read ' + path)
    assert img.dtype == np.uint16, (path, img.dtype)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32) * (255.0 / 65535.0)


def track(p8, c8, mask=None, maxc=MAX_CORNERS, mind=7):
    p0 = cv2.goodFeaturesToTrack(p8, maxCorners=maxc, qualityLevel=0.005,
                                 minDistance=mind, blockSize=7, mask=mask)
    if p0 is None or len(p0) < 12:
        return None, None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(p8, c8, p0, None, winSize=LK_WIN,
                                         maxLevel=LK_LEVELS, criteria=crit)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(c8, p8, p1, None, winSize=LK_WIN,
                                          maxLevel=LK_LEVELS, criteria=crit)
    ok = (st.ravel() == 1) & (st2.ravel() == 1)
    ok &= np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1) < 1.0
    if ok.sum() < 12:
        return None, None
    return p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]


def fit_affine(a, b):
    if a is None or len(a) < 8:
        return None, None
    M, inl = cv2.estimateAffinePartial2D(a.reshape(-1, 1, 2), b.reshape(-1, 1, 2),
                                         method=cv2.RANSAC,
                                         ransacReprojThreshold=RANSAC_PX,
                                         maxIters=5000, confidence=0.999,
                                         refineIters=20)
    if M is None:
        return None, None
    H = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    return H, (inl.ravel().astype(bool) if inl is not None else np.ones(len(a), bool))


def model_params(H, w, h):
    a, b = H[0, 0], H[1, 0]
    s = float(np.hypot(a, b))
    rot = float(np.degrees(np.arctan2(b, a)))
    c = np.array([w * 0.5, h * 0.5, 1.0])
    d = H @ c
    return dict(scale=s, rot_deg=rot, dx=float(d[0] - c[0]), dy=float(d[1] - c[1]))


def model_flow(H, w, h, step=1):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    u = H[0, 0] * xs + H[0, 1] * ys + H[0, 2] - xs
    v = H[1, 0] * xs + H[1, 1] * ys + H[1, 2] - ys
    return u, v


def residual_mask(prev, warped, valid, extra_floor=3.0):
    pb = cv2.GaussianBlur(prev, (0, 0), 1.0)
    wb = cv2.GaussianBlur(warped, (0, 0), 1.0)
    diff = np.abs(pb - wb)
    gx = cv2.Sobel(wb, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(wb, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = cv2.dilate(cv2.magnitude(gx, gy), np.ones((3, 3), np.uint8))
    lowg = valid & (grad < 2.0)
    s = robust_scale(diff[lowg]) if lowg.sum() > 10000 else robust_scale(diff[valid])
    thr = max(4.0 * s, extra_floor) + 0.5 * grad
    m = (diff > thr) & valid
    return m, s, grad


def warp_pair(cur, H, w, h):
    Hinv = np.linalg.inv(H)[:2]
    warped = cv2.warpAffine(cur, Hinv, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    vm = cv2.warpAffine(np.ones((h, w), np.float32), Hinv, (w, h),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0)
    valid = cv2.erode((vm > 0.999).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return warped, valid


def resid_flow_modes(ru, rv, tex, min_share=0.01, rng=40.0, bw=0.5):
    """Modes of the flow left over after the global model. (0,0) is the dominant
    layer. Any other mode is a second rigid layer moving at a constant offset."""
    if tex.sum() < 5000:
        return [], 1.0
    u = ru[tex]
    v = rv[tex]
    nb = int(2 * rng / bw)
    H, xe, ye = np.histogram2d(np.clip(u, -rng + 1e-3, rng - 1e-3),
                               np.clip(v, -rng + 1e-3, rng - 1e-3),
                               bins=nb, range=[[-rng, rng], [-rng, rng]])
    Hs = cv2.GaussianBlur(H.astype(np.float32), (0, 0), 1.2)
    order = np.argsort(-Hs.ravel())[:600]
    modes = []
    for f in order:
        iy, ix = np.unravel_index(f, Hs.shape)
        cu = 0.5 * (xe[iy] + xe[iy + 1])
        cv_ = 0.5 * (ye[ix] + ye[ix + 1])
        tol = max(1.5, 0.10 * np.hypot(cu, cv_))
        if any(np.hypot(cu - m[0], cv_ - m[1]) < 2 * tol for m in modes):
            continue
        sh = float(((np.abs(u - cu) < tol) & (np.abs(v - cv_) < tol)).mean())
        if sh >= min_share:
            modes.append((float(cu), float(cv_), sh, float(tol)))
        if len(modes) >= 5:
            break
    cov = np.zeros(u.shape, bool)
    for cu, cv_, _, tol in modes:
        cov |= (np.abs(u - cu) < tol) & (np.abs(v - cv_) < tol)
    unmodeled = float(1.0 - cov.mean())
    modes.sort(key=lambda m: -m[2])
    return modes, unmodeled


# ----------------------------------------------------------------------------

def pair_stats(prev, cur, idx):
    h, w = prev.shape
    R = dict(idx=idx, H=None, comps=[], modes=[], m2=None)

    rd = np.abs(prev - cur)
    R['raw_mean_abs'] = float(rd.mean())
    R['raw_frac_gt8'] = float((rd > 8.0).mean())
    R['raw_scale'] = robust_scale(rd[::4, ::4])
    R['raw_p999'] = float(np.percentile(rd[::2, ::2], 99.9))
    del rd

    p8 = cv2.convertScaleAbs(prev)
    c8 = cv2.convertScaleAbs(cur)
    a, b = track(p8, c8)
    if a is None:
        R.update(n_match=0, unexplained=None)
        return R
    R['n_match'] = int(len(a))
    H1, inl = fit_affine(a, b)
    if H1 is None:
        R.update(unexplained=None)
        return R
    R['H'] = H1
    R['n_in1'] = int(inl.sum())
    R['p1'] = model_params(H1, w, h)

    warped, valid = warp_pair(cur, H1, w, h)
    m1, sigma, grad = residual_mask(prev, warped, valid)
    R['grain_sigma'] = sigma
    m8 = cv2.morphologyEx(m1.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nv = max(int(valid.sum()), 1)
    R['unexplained'] = float(m8.sum() / nv)
    R['unexplained_raw'] = float(m1.sum() / nv)
    R['thr_base'] = float(max(4.0 * sigma, 3.0))

    # ---- second global model, fitted only where the first one failed ----
    md = cv2.dilate(m8, np.ones((7, 7), np.uint8))
    a2, b2 = track(p8, c8, mask=md, maxc=2000, mind=5)
    if a2 is not None:
        H2, inl2 = fit_affine(a2, b2)
        if H2 is not None and inl2.sum() >= 15:
            w2, v2 = warp_pair(cur, H2, w, h)
            m2m, _, _ = residual_mask(prev, w2, valid)
            m2m = cv2.morphologyEx(m2m.astype(np.uint8), cv2.MORPH_OPEN,
                                   np.ones((3, 3), np.uint8))
            add = (m8 > 0) & (m2m == 0) & valid
            add8 = cv2.morphologyEx(add.astype(np.uint8), cv2.MORPH_OPEN,
                                    np.ones((5, 5), np.uint8))
            nc, _, stt, _ = cv2.connectedComponentsWithStats(add8, connectivity=8)
            lg = 0.0
            if nc > 1:
                ar = stt[1:, cv2.CC_STAT_AREA]
                lg = float(ar.max() / max(ar.sum(), 1))
            pin = a2[inl2]
            R['m2'] = dict(params=model_params(H2, w, h), n_in=int(inl2.sum()),
                           n_pts=int(len(a2)),
                           adds_frac_of_frame=float(add8.sum() / nv),
                           adds_share_of_unexplained=float(add8.sum() / max(m8.sum(), 1)),
                           largest_comp_share=lg, n_comp=int(nc - 1),
                           spread_x=float(pin[:, 0].std()), spread_y=float(pin[:, 1].std()),
                           cx=float(pin[:, 0].mean()), cy=float(pin[:, 1].mean()))

    # ---- residual dense flow: modes beyond the global model ----
    fl = DIS.calc(p8, c8, None)
    mu, mv = model_flow(H1, w, h)
    ru = fl[..., 0] - mu
    rv = fl[..., 1] - mv
    tex = (grad > 4.0) & valid
    R['flow_tex_frac'] = float(tex.mean())
    modes, unmod = resid_flow_modes(ru, rv, tex)
    R['modes'] = modes
    R['flow_unmodeled'] = unmod
    rmag = np.hypot(ru, rv)[tex]
    R['resid_flow_frac_lt1px'] = float((rmag < 1.0).mean())
    R['resid_flow_p50_p90_p99'] = pct(rmag, [50, 90, 99])
    if len(modes) >= 2:
        cu, cv_, _, tol = modes[1]
        sel = tex & (np.abs(ru - cu) < tol) & (np.abs(rv - cv_) < tol)
        s8 = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((11, 11), np.uint8))
        nc, _, stt, _ = cv2.connectedComponentsWithStats(s8, connectivity=8)
        if nc > 1:
            ar = stt[1:, cv2.CC_STAT_AREA]
            R['mode1_region'] = dict(area=int(s8.sum()), n_comp=int(nc - 1),
                                     largest_share=float(ar.max() / max(ar.sum(), 1)))
    del fl, ru, rv, mu, mv

    n, lab, stats, cent = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n > 1:
        R['comp_areas'] = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
        order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:6]
        ai = np.round(a).astype(np.int32)
        inb = (ai[:, 0] >= 0) & (ai[:, 0] < w) & (ai[:, 1] >= 0) & (ai[:, 1] < h)
        lb = np.full(len(a), -1, np.int32)
        lb[inb] = lab[ai[inb, 1], ai[inb, 0]]
        d = b - a
        for k in order:
            cid, area = k + 1, int(stats[k + 1, cv2.CC_STAT_AREA])
            if area < 1500:
                continue
            sel = (lb == cid) & (~inl)
            if sel.sum() < 8:
                continue
            dd = d[sel]
            R['comps'].append(dict(area=area, n=int(sel.sum()),
                                   dx=float(np.median(dd[:, 0])), dy=float(np.median(dd[:, 1])),
                                   mad_x=robust_scale(dd[:, 0]), mad_y=robust_scale(dd[:, 1]),
                                   cx=float(cent[cid][0]), cy=float(cent[cid][1])))
    else:
        R['comp_areas'] = np.zeros(0, np.int64)
    return R


# ----------------------------------------------------------------------------

def build_mosaic(name, Hs, half):
    hh, ww = half[0].shape
    S = np.diag([SCALE, SCALE, 1.0])
    Sinv = np.diag([1.0 / SCALE, 1.0 / SCALE, 1.0])
    Hh = [S @ H @ Sinv for H in Hs]
    corners = np.array([[0, 0, 1], [ww, 0, 1], [ww, hh, 1], [0, hh, 1]], np.float64).T
    n = len(half)

    def dims(ref):
        Hi = np.linalg.inv(Hh[ref])
        xs, ys = [], []
        for H in Hh:
            p = Hi @ H @ corners
            xs += list(p[0]); ys += list(p[1])
        return (max(xs) - min(xs)), (max(ys) - min(ys)), min(xs), min(ys)

    cands = sorted(set(list(range(0, n, max(1, n // 12))) + [n - 1]))
    ref = min(cands, key=lambda r: dims(r)[0] * dims(r)[1])
    Wf, Hf, x0, y0 = dims(ref)
    extra = 1.0
    while Wf * Hf * n * extra * extra > STACK_BYTE_BUDGET:
        extra *= 0.8
    Hi = np.linalg.inv(Hh[ref])
    MW, MH = int(np.ceil(Wf * extra)) + 2, int(np.ceil(Hf * extra)) + 2
    E = np.diag([extra, extra, 1.0])
    T = np.array([[1, 0, -x0 * extra], [0, 1, -y0 * extra], [0, 0, 1]], np.float64)
    log('  mosaic %dx%d ref=%d extra=%.2f  %d frames  %.0f MB'
        % (MW, MH, ref, extra, n, n * MW * MH / 1e6))
    stack = np.zeros((n, MH, MW), np.uint8)
    ones = np.ones((hh, ww), np.float32)
    for i in range(n):
        M = (T @ E @ Hi @ Hh[i])[:2]
        wi = cv2.warpAffine(half[i].astype(np.float32), M, (MW, MH), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        vm = cv2.warpAffine(ones, M, (MW, MH), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        v = cv2.erode((vm > 0.999).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        stack[i] = np.where(v, np.clip(wi, 1, 255), 0).astype(np.uint8)
    return stack, (MW, MH), ref, extra


def analyse_mosaic(name, stack, new_drawing):
    n, MH, MW = stack.shape
    Z = lambda t: np.zeros((MH, MW), t)
    valid_cnt, draw_cnt = Z(np.int32), Z(np.int32)
    med = Z(np.uint8)
    out_cnt, bright_cnt, n_runs, longest = Z(np.int32), Z(np.int32), Z(np.int32), Z(np.int32)
    inl_sum, inl_cnt = Z(np.float32), Z(np.int32)
    per_frame_out = np.zeros(n, np.int64)
    per_frame_valid = np.zeros(n, np.int64)
    contig = Z(bool)
    nd = np.asarray(new_drawing, bool)

    rs = np.random.default_rng(0)
    ys, xs = rs.integers(0, MH, 6000), rs.integers(0, MW, 6000)
    samp = stack[:, ys, xs].astype(np.float32)
    samp[samp == 0] = np.nan
    with np.errstate(all='ignore'):
        cm = np.nanmedian(samp, axis=0)
        mad = np.nanmedian(np.abs(samp - cm[None]), axis=0)
    mad = mad[np.isfinite(mad)]
    tmad = float(np.median(mad)) if mad.size else 1.0
    T_base = max(5.0 * tmad, 6.0)

    CH = 96
    for r0 in range(0, MH, CH):
        r1 = min(MH, r0 + CH)
        blk = stack[:, r0:r1, :]
        v = blk > 0
        cnt = v.sum(0).astype(np.int32)
        valid_cnt[r0:r1] = cnt
        draw_cnt[r0:r1] = v[nd].sum(0).astype(np.int32)

        srt = np.sort(blk, axis=0)
        idx = np.clip((n - cnt) + (cnt - 1) // 2, 0, n - 1)
        m = np.where(cnt > 0, np.take_along_axis(srt, idx[None], axis=0)[0], 0).astype(np.uint8)
        med[r0:r1] = m
        del srt

        mf = m.astype(np.float32)
        gx = cv2.Sobel(mf, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(mf, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        grad = cv2.dilate(cv2.magnitude(gx, gy), np.ones((3, 3), np.uint8))
        thr = (T_base + 0.6 * grad).astype(np.float32)

        sd = blk.astype(np.float32) - mf[None]
        ad = np.abs(sd)
        o = v & (ad > thr[None]) & (cnt[None] >= 3)
        bright_cnt[r0:r1] = (o & (sd > 0)).sum(0)
        keep = v & ~o
        inl_sum[r0:r1] = np.where(keep, ad, 0).sum(0)
        inl_cnt[r0:r1] = keep.sum(0)
        del sd, ad

        out_cnt[r0:r1] = o.sum(0)
        per_frame_out += o.reshape(n, -1).sum(1)
        per_frame_valid += v.reshape(n, -1).sum(1)

        starts = o[0].astype(np.int32).copy()
        cur = starts.copy()
        lng = cur.copy()
        for t in range(1, n):
            starts += (o[t] & ~o[t - 1])
            cur = np.where(o[t], cur + 1, 0)
            lng = np.maximum(lng, cur)
        n_runs[r0:r1] = starts
        longest[r0:r1] = lng

        first = np.argmax(v, axis=0)
        last = n - 1 - np.argmax(v[::-1], axis=0)
        contig[r0:r1] = (cnt == 0) | (cnt == (last - first + 1))
        del blk, v, o

    inside = valid_cnt >= 1
    core = valid_cnt >= 3
    bg_cnt = valid_cnt - out_cnt
    mean_run = np.where(n_runs > 0, out_cnt / np.maximum(n_runs, 1), 0.0)
    A = float(max(core.sum(), 1))
    res = {}
    res['mosaic_px_half'] = int(inside.sum())
    res['core_px_half'] = int(core.sum())
    res['temporal_mad_median_luma'] = tmad
    res['outlier_threshold_base_luma'] = T_base
    res['validity_contiguous_frac'] = float(contig[inside].mean())

    ok = core & (inl_cnt >= 3)
    if ok.sum():
        mabs = inl_sum[ok] / inl_cnt[ok]
        res['plate_agreement_mean_abs_dev_luma'] = dict(
            zip(['p50', 'p75', 'p90', 'p99'], pct(mabs, [50, 75, 90, 99])))

    vc = valid_cnt[inside]
    dc = draw_cnt[inside]
    bc = bg_cnt[inside]

    def hist(x):
        return {'1': float((x == 1).mean()), '2-5': float(((x >= 2) & (x <= 5)).mean()),
                '6-20': float(((x >= 6) & (x <= 20)).mean()),
                '21+': float((x >= 21).mean()), 'median': float(np.median(x))}

    res['coverage_frames'] = hist(vc)
    res['coverage_distinct_drawings'] = dict(hist(dc), n_distinct_drawings=int(nd.sum()))
    res['bg_sample_count'] = dict(hist(bc), zero_UNKNOWN=float((bc == 0).mean()))

    need = inside & (out_cnt > 0)
    if need.sum():
        bcn = bg_cnt[need]
        res['bg_samples_where_ever_occluded'] = dict(
            hist(bcn), zero_UNKNOWN=float((bcn == 0).mean()),
            share_of_mosaic=float(need.sum() / max(inside.sum(), 1)))

    shares = per_frame_out / np.maximum(per_frame_valid, 1)
    res['nonbg_share_per_frame'] = dict(
        zip(['p10', 'p50', 'p90', 'max'], pct(shares, [10, 50, 90, 100])),
        mean=float(shares.mean()))

    occ = core & (n_runs >= 1)
    if occ.sum():
        res['occlusion_longest_run_frames'] = dict(
            zip(['p50', 'p75', 'p90', 'p99', 'max'], pct(longest[occ], [50, 75, 90, 99, 100])))
        res['occlusion_total_frames'] = dict(
            zip(['p50', 'p90', 'p99', 'max'], pct(out_cnt[occ], [50, 90, 99, 100])))
        res['never_revealed_share_of_core'] = float((core & (bg_cnt == 0)).sum() / A)

    rh = {}
    for lo, hi, key in [(0, 0, '0'), (1, 1, '1'), (2, 2, '2'), (3, 5, '3-5'), (6, 10 ** 9, '6+')]:
        sel = core & (n_runs >= lo) & (n_runs <= hi)
        s = int(sel.sum())
        rh[key] = dict(share_of_core=float(s / A),
                       mean_run_len=float(mean_run[sel].mean()) if s else 0.0,
                       mean_longest_run=float(longest[sel].mean()) if s else 0.0,
                       bright_share=float(bright_cnt[sel].sum() / max(out_cnt[sel].sum(), 1)) if s else 0.0)
    res['run_count_histogram'] = rh

    static = core & (n_runs == 0)
    passing = core & (n_runs >= 1) & (longest >= 3) & (mean_run >= 2.5)
    flicker = core & (n_runs >= 2) & (mean_run <= 2.0) & (longest <= 3)
    other = core & ~static & ~passing & ~flicker
    res['classes_share_of_core'] = {
        'static': float(static.sum() / A), 'passing_occluder': float(passing.sum() / A),
        'dynamic_flicker': float(flicker.sum() / A), 'other': float(other.sum() / A)}
    if flicker.sum():
        res['flicker'] = dict(
            bright_share_of_its_outliers=float(bright_cnt[flicker].sum() / max(out_cnt[flicker].sum(), 1)),
            mean_run_len=float(mean_run[flicker].mean()),
            events_per_pixel_mean=float(n_runs[flicker].mean()))
        fm = cv2.morphologyEx(flicker.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nc, _, st, _ = cv2.connectedComponentsWithStats(fm, connectivity=8)
        if nc > 1:
            ar = st[1:, cv2.CC_STAT_AREA]
            res['flicker']['components'] = dict(
                n=int(nc - 1), area_kept_after_open=float(fm.sum() / max(flicker.sum(), 1)),
                median_area=float(np.median(ar)), max_area=int(ar.max()),
                area_share_lt50=float(ar[ar < 50].sum() / max(ar.sum(), 1)),
                area_share_gt1000=float(ar[ar > 1000].sum() / max(ar.sum(), 1)))
    if passing.sum():
        res['passing_bright_share'] = float(bright_cnt[passing].sum() / max(out_cnt[passing].sum(), 1))

    cv2.imwrite(os.path.join(OUT_DIR, name + '_median.png'), med)
    vis = np.zeros((MH, MW, 3), np.uint8)
    vis[static] = (70, 70, 70)
    vis[passing] = (0, 0, 255)
    vis[flicker] = (0, 255, 255)
    vis[other] = (0, 150, 255)
    vis[core & (bg_cnt == 0)] = (255, 0, 255)
    cv2.imwrite(os.path.join(OUT_DIR, name + '_classes.png'), vis)
    cv2.imwrite(os.path.join(OUT_DIR, name + '_coverage.png'),
                (np.clip(valid_cnt, 0, 64) * 4).astype(np.uint8))
    return res


# ----------------------------------------------------------------------------

def run_shot(name):
    t0 = time.time()
    d = os.path.join(SHOTS_DIR, name)
    files = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.png')]
    cap = int(os.environ.get('MAX_FRAMES', '0'))
    if cap:
        files = files[:cap]
    log('=' * 78)
    log('%s : %d frames' % (name, len(files)))

    Hs = [np.eye(3)]
    pairs = []
    half = []
    prev = None
    h = w = None
    for i, f in enumerate(files):
        g = load_gray(f)
        if h is None:
            h, w = g.shape
        half.append(np.clip(cv2.resize(g, (int(w * SCALE), int(h * SCALE)),
                                       interpolation=cv2.INTER_AREA), 1, 255).astype(np.uint8))
        if prev is not None:
            r = pair_stats(prev, g, i)
            pairs.append(r)
            Hs.append(Hs[-1] @ np.linalg.inv(r['H']) if r['H'] is not None else Hs[-1].copy())
        prev = g
    log('  stage A %.1fs' % (time.time() - t0))

    R = {'n_frames': len(files), 'frame_size': [w, h]}

    # ---------------- cadence ----------------
    rm = np.array([p['raw_mean_abs'] for p in pairs])
    lo, hi = np.percentile(rm, 20), np.percentile(rm, 80)
    sep = float(hi / max(lo, 1e-3))
    thr = min(float(np.sqrt(lo * hi)), 4.0) if (sep > 4.0 and lo < 4.0) else -1.0
    dup = rm < thr
    new_drawing = np.concatenate([[True], ~dup])
    runs, c = [], 1
    for x in dup:
        if x:
            c += 1
        else:
            runs.append(c); c = 1
    runs.append(c)
    rr, cc = np.unique(np.array(runs), return_counts=True)
    R['cadence'] = {
        'distinct_drawings': int(new_drawing.sum()),
        'frames_per_drawing_mean': float(len(files) / max(int(new_drawing.sum()), 1)),
        'duplicate_pair_share': float(dup.mean()),
        'hold_length_histogram': {str(int(k)): int(v) for k, v in zip(rr, cc)},
        'separation_p80_over_p20': sep, 'split_threshold_mean_abs_luma': thr,
        'raw_mean_abs_dup_median': float(np.median(rm[dup])) if dup.any() else None,
        'raw_mean_abs_new_median': float(np.median(rm[~dup])) if (~dup).any() else None,
        'pattern_first60': ''.join('.' if x else 'N' for x in dup[:60])}
    if dup.any():
        R['held_pair_noise_luma'] = {
            'robust_scale': float(np.median([p['raw_scale'] for i, p in enumerate(pairs) if dup[i]])),
            'p99p9_abs_diff': float(np.median([p['raw_p999'] for i, p in enumerate(pairs) if dup[i]])),
            'frac_gt8': float(np.median([p['raw_frac_gt8'] for i, p in enumerate(pairs) if dup[i]])),
            'unexplained_frac_median': float(np.median([p['unexplained'] for i, p in enumerate(pairs) if dup[i]]))}

    mv = ~dup                      # pairs where the drawing changed
    sub = [p for i, p in enumerate(pairs) if mv[i]]
    npairs = max(len(sub), 1)

    # ---------------- Q1: what the global model explains ----------------
    uf = np.array([p['unexplained'] for p in sub])
    R['explained_frac_changed_pairs'] = dict(
        zip(['min', 'p10', 'p50', 'p90'], [1 - x for x in pct(uf, [100, 90, 50, 10])]),
        mean=float(1 - uf.mean()))
    R['unexplained_frac_changed_pairs'] = dict(
        zip(['p50', 'p90', 'p99', 'max'], pct(uf, [50, 90, 99, 100])),
        mean=float(uf.mean()),
        mean_before_3x3_open=float(np.mean([p['unexplained_raw'] for p in sub])))
    R['unexplained_frac_all_pairs_mean'] = float(np.mean([p['unexplained'] for p in pairs]))
    R['grain_sigma_luma_from_flat_areas'] = float(np.median([p['grain_sigma'] for p in sub]))
    R['residual_threshold_base_luma'] = float(np.median([p['thr_base'] for p in sub]))

    areas = [p['comp_areas'] for p in sub if len(p['comp_areas'])]
    if areas:
        ar = np.concatenate(areas)
        tot = float(ar.sum())
        R['unexplained_components'] = {
            'per_changed_pair_count': float(len(ar) / npairs),
            'area_px': dict(zip(['p50', 'p90', 'p99', 'max'], pct(ar, [50, 90, 99, 100]))),
            'count_share_lt25px': float((ar < 25).mean()),
            'count_share_lt100px': float((ar < 100).mean()),
            'area_share_lt100px': float(ar[ar < 100].sum() / tot),
            'area_share_100_2000px': float(ar[(ar >= 100) & (ar < 2000)].sum() / tot),
            'area_share_ge2000px': float(ar[ar >= 2000].sum() / tot),
            'per_changed_pair_count_ge2000px': float((ar >= 2000).sum() / npairs),
            'per_changed_pair_count_ge20000px': float((ar >= 20000).sum() / npairs)}

    p1 = [p['p1'] for p in sub]
    R['dominant_model'] = {
        'dx_px_p50': float(np.median([q['dx'] for q in p1])),
        'dy_px_p50': float(np.median([q['dy'] for q in p1])),
        'dx_px_p10_p90': pct([q['dx'] for q in p1], [10, 90]),
        'scale_p50': float(np.median([q['scale'] for q in p1])),
        'scale_p10_p90': pct([q['scale'] for q in p1], [10, 90]),
        'rot_deg_p50': float(np.median([q['rot_deg'] for q in p1])),
        'inlier_share_of_matches': float(np.median([p['n_in1'] / max(p['n_match'], 1) for p in sub])),
        'matches_p50': float(np.median([p['n_match'] for p in sub]))}

    # ---------------- Q2: is there a coherent SECOND layer? ----------------
    fm = {'changed_pairs': len(sub)}
    nmo = np.array([len(p['modes']) for p in sub])
    fm['resid_flow_mode_count_hist'] = {str(k): int((nmo == k).sum()) for k in range(0, 6)}
    fm['resid_flow_frac_within_1px_of_model_p50'] = float(np.median([p['resid_flow_frac_lt1px'] for p in sub]))
    fm['resid_flow_mag_px_p50_p90_p99'] = [float(np.median([p['resid_flow_p50_p90_p99'][k] for p in sub]))
                                           for k in range(3)]
    fm['flow_unmodeled_share_p50'] = float(np.median([p['flow_unmodeled'] for p in sub]))
    fm['textured_frac_p50'] = float(np.median([p['flow_tex_frac'] for p in sub]))
    two = [p for p in sub if len(p['modes']) >= 2]
    if two:
        m1 = np.array([p['modes'][1][:3] for p in two])
        fm['second_mode'] = {
            'n_pairs': len(two), 'share_of_changed_pairs': float(len(two) / npairs),
            'du_px_p50': float(np.median(m1[:, 0])), 'du_px_mad': robust_scale(m1[:, 0]),
            'dv_px_p50': float(np.median(m1[:, 1])), 'dv_px_mad': robust_scale(m1[:, 1]),
            'du_p10_p90': pct(m1[:, 0], [10, 90]),
            'textured_share_p50': float(np.median(m1[:, 2])),
            'region_largest_comp_share_p50': float(np.median(
                [p.get('mode1_region', {}).get('largest_share', 0.0) for p in two])),
            'region_n_comp_p50': float(np.median(
                [p.get('mode1_region', {}).get('n_comp', 0) for p in two]))}
    R['residual_flow_layers'] = fm

    sec = [p['m2'] for p in sub if p['m2'] is not None]
    L2 = {'changed_pairs': len(sub), 'pairs_with_2nd_model': len(sec)}
    if sec:
        dx2 = np.array([s['params']['dx'] for s in sec])
        dy2 = np.array([s['params']['dy'] for s in sec])
        sc2 = np.array([s['params']['scale'] for s in sec])
        dx1 = np.array([p['p1']['dx'] for p in sub if p['m2'] is not None])
        rel = dx2 - dx1
        L2.update({
            'dx_px_p50': float(np.median(dx2)), 'dx_px_mad': robust_scale(dx2),
            'dy_px_p50': float(np.median(dy2)), 'dy_px_mad': robust_scale(dy2),
            'scale_p50': float(np.median(sc2)), 'scale_mad': robust_scale(sc2),
            'rel_dx_vs_model1_p50': float(np.median(rel)), 'rel_dx_vs_model1_mad': robust_scale(rel),
            'adds_frac_of_frame_p50': float(np.median([s['adds_frac_of_frame'] for s in sec])),
            'adds_share_of_unexplained_p50': float(np.median([s['adds_share_of_unexplained'] for s in sec])),
            'added_region_largest_comp_share_p50': float(np.median([s['largest_comp_share'] for s in sec])),
            'inliers_p50': float(np.median([s['n_in'] for s in sec])),
            'inlier_spread_x_px_p50': float(np.median([s['spread_x'] for s in sec])),
            'inlier_spread_y_px_p50': float(np.median([s['spread_y'] for s in sec]))})
    R['second_global_model'] = L2

    comps = []
    for p in sub:
        for c2 in p['comps']:
            c2 = dict(c2)
            c2['rel_dx'] = c2['dx'] - p['p1']['dx']
            c2['rel_dy'] = c2['dy'] - p['p1']['dy']
            comps.append(c2)
    if comps:
        mx = np.array([c2['mad_x'] for c2 in comps])
        my = np.array([c2['mad_y'] for c2 in comps])
        rdx = np.array([c2['rel_dx'] for c2 in comps])
        rigid = (mx < 0.6) & (my < 0.6)
        R['large_unexplained_components'] = {
            'n': len(comps), 'per_changed_pair': float(len(comps) / npairs),
            'area_px_p50': float(np.median([c2['area'] for c2 in comps])),
            'within_comp_disp_mad_x_p50': float(np.median(mx)),
            'within_comp_disp_mad_x_p90': float(np.percentile(mx, 90)),
            'rigid_share_mad_lt_0p6px': float(rigid.mean()),
            'rel_dx_p10_p50_p90': pct(rdx, [10, 50, 90]),
            'share_rel_dx_gt_1px': float((np.abs(rdx) > 1.0).mean())}

    # ---------------- Stage B ----------------
    log('  building mosaic')
    stack, dims, ref, extra = build_mosaic(name, Hs, half)
    del half
    cum = np.array([model_params(H, w, h) for H in Hs])
    txs = np.array([H[0, 2] for H in Hs])
    tys = np.array([H[1, 2] for H in Hs])
    R['net_camera_travel_px_full_res'] = [float(txs.max() - txs.min()), float(tys.max() - tys.min())]
    R['cumulative_scale_range'] = [float(min(c['scale'] for c in cum)),
                                   float(max(c['scale'] for c in cum))]
    R['mosaic'] = {'dims_half_res': list(dims), 'ref_frame': int(ref), 'extra_downscale': float(extra)}
    R.update(analyse_mosaic(name, stack, new_drawing))
    del stack
    R['runtime_s'] = round(time.time() - t0, 1)
    return clean(R)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    only = sys.argv[1:] if len(sys.argv) > 1 else SHOTS
    allres = {}
    for name in only:
        R = run_shot(name)
        allres[name] = R
        log(json.dumps(R, indent=1, sort_keys=True))
        log('  total %.1fs' % R['runtime_s'])
    out = os.path.join(OUT_DIR, 'results.json')
    old = {}
    if os.path.exists(out) and len(only) < len(SHOTS):
        try:
            old = json.load(open(out))
        except Exception:
            old = {}
    old.update(allres)
    with open(out, 'w') as f:
        json.dump(old, f, indent=1, sort_keys=True)
    log('wrote ' + out)


if __name__ == '__main__':
    main()
