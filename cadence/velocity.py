"""Per plane, per frame pair: how far did that plane move, to a fraction of a pixel.

Plane discovery says how many paintings are sliding and roughly how fast. This says exactly how
fast, for every pair, and which pixels belong to which plane while doing it.

WHY SUBPIXEL IS NOT OPTIONAL. Measured on this footage, the cumulative offset from frame 0 lands
within 0.05 px of an integer for 0.0 percent of market-pan's frames and 0.6 percent of long-pan's.
So the plate is essentially never integer aligned to a frame, and rounding to the nearest pixel
costs 2.45x the error on edges (MAE_edge 1.002 exact against 2.454 rounded on market-pan's first
pair). Edges are exactly where a wrong plate is visible.

WHY EVERY READING IS GATED. A pair where nothing matches still returns a number, and a number
that is wrong by a whole plane is indistinguishable from a good one when you only look at the
local residual: street-busy accumulated 357 px of chained error while every single pair reported
0.245 px. So a reading only enters the chain if its own support is large enough and its own
correlation peak is decisive. Otherwise the pair is a GAP, and the solver interpolates across it
and says so.
"""
import cv2
import numpy as np

from .planes import _modes, tile_shifts
from .shot import highpass, warp

MIN_SUPPORT = 0.02        # share of frame area a plane needs before its reading is trusted
GAP_RESPONSE = 0.20       # kept as a diagnostic only
INT_PEAK = 0.25           # kept as a diagnostic only
DECISIVE = 0.05           # the cost must rise by this share 2 px off the answer


def _mae(a, b_hp, mask, vx, vy):
    """Mean absolute difference over mask after moving b back by (vx, vy)."""
    w = warp(b_hp, -vx, -vy)
    d = np.abs(a - w)
    return float(d[mask].mean()) if mask.any() else float('inf')


def integer_search(a_hp, b_hp, bbox, v0, rad=8):
    """Nearest integer translation to v0 that best matches, over a plus or minus rad window.

    The subpixel parabola below can only move about half a pixel from where it starts, so it
    tracks a CONSTANT velocity well and lags a changing one. market-pan decelerates from 25 to 0
    px per frame across its length, and without this stage the tracked velocity trailed the real
    one by about 0.4 px per frame: the chain then read 53.7 px over an interval where 28 of 28
    tiles independently and unanimously voted 57.0.
    """
    x0, y0, x1, y1 = bbox
    h, w = a_hp.shape
    hx, hy = int(round(v0[0])), int(round(v0[1]))
    pad = rad + 2
    # template must stay inside b after the hinted shift plus the search radius
    tx0 = max(x0, pad - min(hx, 0), pad)
    tx1 = min(x1, w - pad - max(hx, 0))
    ty0 = max(y0, pad - min(hy, 0), pad)
    ty1 = min(y1, h - pad - max(hy, 0))
    if tx1 - tx0 < 48 or ty1 - ty0 < 48:
        return v0[0], v0[1], 0.0
    tmpl = a_hp[ty0:ty1, tx0:tx1]
    if float(tmpl.std()) < 0.3:
        return v0[0], v0[1], 0.0
    sx0, sy0 = tx0 + hx - rad, ty0 + hy - rad
    sx1, sy1 = tx1 + hx + rad, ty1 + hy + rad
    if sx0 < 0 or sy0 < 0 or sx1 > w or sy1 > h:
        return v0[0], v0[1], 0.0
    res = cv2.matchTemplate(b_hp[sy0:sy1, sx0:sx1], tmpl, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    return float(sx0 + loc[0] - tx0), float(sy0 + loc[1] - ty0), float(peak)


def refine(a_hp, b_hp, mask, v0, iters=2, step=0.4):
    """Subpixel translation by parabola on the masked photometric cost, one axis at a time.

    Motion here is pure translation per plane (affine and homography were measured to buy at most
    0.026 px and to raise photometric error where parallax exists), so two scalars is the whole
    model and a separable search is exact enough: the photometric optimum was measured to sit
    within 0.051 px of an independent estimator's answer.
    """
    vx, vy = float(v0[0]), float(v0[1])
    for _ in range(iters):
        for axis in (0, 1):
            offs = np.array([-step, -step / 2, 0.0, step / 2, step])
            cost = []
            for o in offs:
                cost.append(_mae(a_hp, b_hp, mask, vx + o if axis == 0 else vx,
                                 vy + o if axis == 1 else vy))
            cost = np.array(cost)
            i = int(np.argmin(cost))
            if 0 < i < len(offs) - 1:
                c0, c1, c2 = cost[i - 1], cost[i], cost[i + 1]
                den = c0 - 2 * c1 + c2
                shift = 0.5 * (c0 - c2) / den if abs(den) > 1e-12 else 0.0
                shift = float(np.clip(shift, -1.0, 1.0))
                best = offs[i] + shift * (offs[i] - offs[i - 1])
            else:
                best = offs[i]
            if axis == 0:
                vx += best
            else:
                vy += best
        step *= 0.35
    return vx, vy


CANDIDATE_TOL = 4.0       # px/frame a fresh candidate may sit from a plane's carried velocity


def pair_velocities(shot, t, inits, tau=None, win=None):
    """Velocities of every plane between frames t and t+1, plus a per pixel plane label.

    inits is the list of per plane velocities carried from the previous pair, used ONLY to decide
    which fresh candidate belongs to which plane. The velocities themselves are measured again
    from scratch at every pair, by wide integer tile matching, because a tracker that refines the
    previous answer death spirals: a plane whose velocity drifts explains its pixels worse, so it
    loses support, so it is refined on a worse mask, so it drifts further. Measured before this
    changed: long-pan's fastest plane went to 86 gaps out of 168 pairs and a total travel of 0.0
    px, and street-busy tracked 207 px of a 1138 px pan.

    Returns a list of dicts (vx, vy, support, mae, response, gap) parallel to inits, and the
    label image where -1 means no plane explains this pixel, which is the moving object evidence.
    """
    a, b = shot.y(t), shot.y(t + 1)
    a_hp, b_hp = highpass(a), highpass(b)
    h, w = a.shape
    k = len(inits)

    reach = int(max(48, 1.6 * max(abs(v[0]) for v in inits) + 24,
                    1.6 * max(abs(v[1]) for v in inits) + 24))
    votes = tile_shifts(a, b, search=min(reach, 400), tx=6, ty=4)
    cands = _modes(np.array([[v[2], v[3]] for v in votes], np.float64).reshape(-1, 2),
                   min_share=0.05, min_count=2)
    starts = []
    for (vx, vy) in inits:
        near = [c for c in cands
                if np.hypot(c['vx'] - vx, c['vy'] - vy) <= CANDIDATE_TOL]
        if near:
            best = max(near, key=lambda c: c['support'])
            starts.append((best['vx'], best['vy']))
        else:
            starts.append((vx, vy))
    inits = starts

    # assign pixels to the plane that currently explains them best
    res = np.empty((k, h, w), np.float32)
    for i, (vx, vy) in enumerate(inits):
        res[i] = cv2.GaussianBlur(np.abs(a_hp - warp(b_hp, -vx, -vy)), (0, 0), 4.0)
    label = np.argmin(res, axis=0).astype(np.int8)
    best = res.min(axis=0)
    if tau is None:
        # A threshold in absolute luma levels cannot be fixed in advance: the residual has been
        # blurred, which scales the noise by an amount that depends on the kernel, and grain
        # differs per shot. Take it from this pair's own residual instead, where the background
        # is the bulk and anything a plane fails to explain is the tail.
        med = float(np.median(best))
        mad = 1.4826 * float(np.median(np.abs(best - med)))
        tau = med + 5.0 * max(mad, 1e-3)
    label[best > tau] = -1

    out = []
    fixed = []
    for i, (vx, vy) in enumerate(inits):
        mask = label == i
        support = float(mask.mean())
        if support < MIN_SUPPORT:
            out.append(dict(vx=float(vx), vy=float(vy), support=support, mae=float('nan'),
                            response=0.0, peak=0.0, decisive=0.0, gap=True))
            fixed.append((vx, vy))
            continue
        ys, xs = np.nonzero(mask)
        y0, y1 = max(0, ys.min() - 8), min(h, ys.max() + 9)
        x0, x1 = max(0, xs.min() - 8), min(w, xs.max() + 9)
        # integer first so a changing velocity cannot outrun the subpixel search, then subpixel
        ivx, ivy, ipeak = integer_search(a_hp, b_hp, (x0, y0, x1, y1), (vx, vy))
        sub_a, sub_b = a_hp[y0:y1, x0:x1], b_hp[y0:y1, x0:x1]
        sub_m = mask[y0:y1, x0:x1]
        nvx, nvy = refine(sub_a, sub_b, sub_m, (ivx, ivy))
        fixed.append((nvx, nvy))

        # an independent opinion on whether ANY single translation explains this support
        pa = np.where(sub_m, sub_a, 0.0).astype(np.float64)
        pb = np.where(sub_m, sub_b, 0.0).astype(np.float64)
        if win is None or win.shape != pa.shape:
            wnd = cv2.createHanningWindow((pa.shape[1], pa.shape[0]), cv2.CV_64F)
        else:
            wnd = win
        try:
            _, response = cv2.phaseCorrelate(pa, pb, wnd)
        except cv2.error:
            response = 0.0
        mae = _mae(sub_a, sub_b, sub_m, nvx, nvy)
        # DECISIVENESS, not correlation strength. Ask whether the answer is a real minimum by
        # measuring the cost 2 px away on each side: if moving off it does not make things
        # worse, nothing was measured.
        #
        # Two thresholds were tried and both failed on real shots, in opposite directions. A
        # masked phase correlation collapses when the mask is fragmented, and gapped long-pan's
        # middle plane on 165 of 168 pairs while it plainly covered 23 percent of the frame. An
        # absolute normalised correlation peak fails on dark material, and gapped street-busy on
        # 80 of 99 pairs whose velocities were all correct to 0.05 px. A cost that must rise when
        # you step away from the answer is scale free, so it survives a dark shot, and it is
        # meaningful for a static plane, where there is no motion for a correlation peak to key on.
        decoy = min(_mae(sub_a, sub_b, sub_m, nvx + o, nvy + p)
                    for o, p in ((2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)))
        decisive = float(1.0 - mae / decoy) if decoy > 1e-9 else 0.0
        gap = bool(decisive < DECISIVE)
        out.append(dict(vx=float(nvx), vy=float(nvy), support=support, mae=float(mae),
                        response=float(response), peak=float(ipeak),
                        decisive=decisive, gap=gap))

    # relabel with the corrected velocities: the first labelling used the previous pair's
    # numbers, so on a shot whose speed changes it assigns pixels with a stale motion. The
    # returned map is what the anchor stage restricts itself to and what the character evidence
    # is read from, so it has to reflect what was actually solved.
    for i, (vx, vy) in enumerate(fixed):
        res[i] = cv2.GaussianBlur(np.abs(a_hp - warp(b_hp, -vx, -vy)), (0, 0), 4.0)
    label = np.argmin(res, axis=0).astype(np.int8)
    best = res.min(axis=0)
    label[best > tau] = -1
    for i, v in enumerate(out):
        v['support'] = float((label == i).mean())
    return out, label


def track(shot, seed, tau=None, keep=(), progress=None):
    """Velocities for every pair of the shot, carrying each plane forward through gaps.

    seed is the list of plane velocities to start from. Returns (per_pair, labels) where
    per_pair[t] is the list returned by pair_velocities for the pair (t, t+1), and labels holds
    the plane label image for each t in keep, which the anchor stage needs so a direct
    measurement can be restricted to one plane's own pixels.
    """
    inits = [(p['vx'], p['vy']) for p in seed]
    keep = set(int(t) for t in keep)
    per_pair, labels = [], {}
    for t in range(shot.n - 1):
        vals, label = pair_velocities(shot, t, inits, tau)
        per_pair.append(vals)
        if t in keep:
            labels[t] = label
        inits = [(v['vx'], v['vy']) for v in vals]
        if progress:
            progress(t, label, vals)
    return per_pair, labels
