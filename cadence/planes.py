"""Discover how many background planes a shot has, and how fast each one moves.

Anime is composited from stacked layers that pan at different rates, so "the background" of a
shot is usually several paintings, not one. Measured on this footage: market-pan and cart-parallax
have one plane each, while long-pan carries five at 0.92, 2.25, 5.30, 9.14 and 22.9 px per frame,
a 25 to 1 speed ratio, each covering 22 to 41 percent of the frame.

Getting this wrong is not a small error. Fitting ONE global motion to a multi plane shot makes
the fit jump between planes, and every individual pair still reports a healthy residual while the
chained position walks away: measured 357 px of accumulated error on street-busy with per pair
residuals of 0.245 px throughout. So plane count is decided first, from evidence, and everything
downstream is per plane.

TWO RULES THAT ARE NOT NEGOTIABLE HERE.

Evidence is taken at a baseline of EIGHT frames, never at lag 1. Grain in this source is
temporally correlated, rho about 0.75 at lag 1 and 0.06 by lag 8. At lag 1 that correlation is
itself a bright match at zero shift, so a panning region reads as a second, static plane: an
earlier pass invented a "static sky" in street-busy exactly this way, and at an 8 frame baseline
the same band matches at 91 to 93 px like everything else. A genuinely static plane survives the
longer baseline, and a phantom one does not.

Matching is INTEGER and on the high pass. Integer means no resampling, so the comparison cannot
be biased by an interpolation kernel; high pass means the match keys on painted structure rather
than on overall brightness, which drifts.
"""
import numpy as np

import cv2

from .shot import highpass

SEARCH = 220           # px, covers 22.9 px/frame over an 8 frame baseline with room to spare
TILE_X, TILE_Y = 8, 4
MIN_PEAK = 0.30        # below this a tile has no usable structure
MIN_MARGIN = 0.05      # peak must beat the best rival elsewhere in the map by this much
BIN = 0.25             # px/frame, cluster resolution
MERGE = 0.60           # px/frame, closer than this is one plane


def tile_shifts(a, b, search=SEARCH, tx=TILE_X, ty=TILE_Y):
    """Integer shift of every tile of a into b, with a confidence margin.

    Returns a list of (cx, cy, dx, dy, peak, margin) in frame pixels.
    """
    h, w = a.shape
    ha, wa = highpass(a), highpass(b)
    out = []
    th, tw = h // ty, w // tx
    for j in range(ty):
        for i in range(tx):
            y0, x0 = j * th, i * tw
            y1, x1 = y0 + th, x0 + tw
            tmpl = ha[y0:y1, x0:x1]
            if float(tmpl.std()) < 0.5:
                continue
            sy0, sx0 = max(0, y0 - search), max(0, x0 - search)
            sy1, sx1 = min(h, y1 + search), min(w, x1 + search)
            region = wa[sy0:sy1, sx0:sx1]
            if region.shape[0] <= tmpl.shape[0] or region.shape[1] <= tmpl.shape[1]:
                continue
            res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(res)
            if peak < MIN_PEAK:
                continue
            masked = res.copy()
            r = 12
            ly, lx = loc[1], loc[0]
            masked[max(0, ly - r):ly + r + 1, max(0, lx - r):lx + r + 1] = -1
            second = float(masked.max())
            margin = float(peak) - second
            if margin < MIN_MARGIN:
                continue
            dx = sx0 + lx - x0
            dy = sy0 + ly - y0
            out.append((x0 + tw // 2, y0 + th // 2, float(dx), float(dy),
                        float(peak), margin))
    return out


def _modes(arr, min_share=0.08, min_count=2):
    """Greedy mode finding on a set of 2-D velocities."""
    if len(arr) == 0:
        return []
    keys = np.round(arr / BIN).astype(np.int64)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    modes = []
    for idx in np.argsort(-counts):
        c = uniq[idx] * BIN
        if any(np.hypot(c[0] - m['vx'], c[1] - m['vy']) < MERGE for m in modes):
            continue
        near = np.hypot(arr[:, 0] - c[0], arr[:, 1] - c[1]) < MERGE
        if near.sum() < max(min_count, min_share * len(arr)):
            continue
        vx, vy = arr[near].mean(axis=0)
        modes.append(dict(vx=float(vx), vy=float(vy), support=int(near.sum()),
                          share=float(near.mean()),
                          spread=float(np.hypot(*arr[near].std(axis=0)))))
    modes.sort(key=lambda m: -m['support'])
    return modes


def coarse_speed(shot, samples=10):
    """Rough px per frame of the dominant motion, from cheap low resolution phase correlation.

    Only used to choose a matching baseline. A shot panning at 40 px/frame moves 320 px over the
    8 frame baseline, which is outside the search window, so every tile then matches noise and
    the shot reports no planes at all. That is what s1-day-pan did before this existed: 3 usable
    tiles out of 32, then 1, then 0.
    """
    idx = np.linspace(0, shot.n - 2, min(samples, shot.n - 1)).round().astype(int)
    win = None
    sp = []
    for i in sorted(set(int(x) for x in idx)):
        a = cv2.resize(shot.y(i), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float64)
        b = cv2.resize(shot.y(i + 1), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float64)
        if win is None:
            win = cv2.createHanningWindow((480, 270), cv2.CV_64F)
        (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
        sp.append(np.hypot(dx, dy) * (shot.w / 480.0))
    return float(np.median(sp)) if sp else 0.0


def fit_similarity(tiles, iters=3):
    """Least squares scale plus translation over a set of tile displacements, robustified.

    Returns (scale_rate, tx, ty, residuals).
    """
    p = np.array([[t['cx'], t['cy']] for t in tiles], np.float64)
    d = np.array([[t['vx'], t['vy']] for t in tiles], np.float64)
    c = p.mean(axis=0)
    q = p - c
    wgt = np.ones(len(tiles))
    s, tx, ty = 0.0, 0.0, 0.0
    for _ in range(iters):
        W = wgt[:, None]
        tsum = (W * (d - s * q)).sum(axis=0) / max(wgt.sum(), 1e-9)
        tx, ty = float(tsum[0]), float(tsum[1])
        num = (W * q * (d - np.array([tx, ty]))).sum()
        den = (W * q * q).sum()
        s = float(num / den) if abs(den) > 1e-9 else 0.0
        res = d - (s * q + np.array([tx, ty]))
        r = np.hypot(res[:, 0], res[:, 1])
        wgt = 1.0 / (1.0 + (r / 0.75) ** 2)
    res = d - (s * q + np.array([tx, ty]))
    return s, tx, ty, np.hypot(res[:, 0], res[:, 1])


def zoom_score(per_time, tiles):
    """Does this camera change scale, and by how much.

    Decided by which model EXPLAINS MORE TILES, not by fitting an expansion and reading the
    number off. Two earlier versions of this test both failed on real shots, in opposite
    directions. Fitting an expansion to every tile calls any mixture of two translations a zoom,
    and a synthetic occluder sweeping across a plain pan pushed it from 0.85 to 3.74 px per frame
    and got that pan refused. Fitting only the dominant plane's tiles cannot see a zoom at all,
    because under a zoom the tiles at one radius share a velocity and become their own cluster,
    so the dominant cluster is one ring with no divergence left inside it.

    A zoom is present when scale plus translation covers materially more tiles than the best
    single translation does, and when the scale it finds moves the frame corner by a real amount.
    """
    gains, corners, scales = [], [], []
    for pt in per_time:
        at = [t for t in tiles if t['t'] == pt['t']]
        if len(at) < 8 or not pt['modes']:
            continue
        s, _, _, r = fit_similarity(at)
        inl_sim = int((r < 0.75).sum())
        inl_tr = int(pt['modes'][0]['support'])
        p = np.array([[t['cx'], t['cy']] for t in at], np.float64)
        rad = float(np.hypot(*(p - p.mean(axis=0)).T).max())
        gains.append(inl_sim - inl_tr)
        corners.append(abs(s) * rad)
        scales.append(1.0 + s)
    if not gains:
        return 0.0, 1.0, False
    corner = float(np.median(corners))
    scale = float(np.median(scales))
    detected = bool(np.median(gains) >= 4 and corner >= 1.0)
    return corner, scale, detected


def discover(shot, baseline=None, samples=12):
    """How many planes move SIMULTANEOUSLY, and how fast each one is at each sampled time.

    Clustering must happen WITHIN one instant, never pooled across the shot. A pan that eases in
    and out visits many speeds over its length, so pooling makes one plane look like nine: that
    is exactly what market-pan reported before this was fixed, nine planes from 0 to 25 px/frame
    for a shot the measurements say has one. Plane COUNT is the number of velocities present at
    the same moment; a plane changing speed over time is the same plane, and tracking it is the
    velocity stage's job.

    Returns a dict with per_time, k, tiles, baseline, speed and zoom_px.
    """
    speed = coarse_speed(shot)
    if baseline is None:
        # long enough that correlated grain has decayed (rho 0.06 at 8), short enough that the
        # real match is still inside the search window
        baseline = int(np.clip(np.floor(SEARCH * 0.8 / max(speed, 1e-3)), 2, 8))
    if shot.n <= baseline + 1:
        baseline = max(1, shot.n // 3)
    starts = np.linspace(0, shot.n - 1 - baseline, min(samples, shot.n - baseline)).round()
    starts = sorted(set(int(s) for s in starts))

    per_time, tiles = [], []
    for t in starts:
        a, b = shot.y(t), shot.y(t + baseline)
        obs = []
        for (cx, cy, dx, dy, peak, margin) in tile_shifts(a, b):
            vx, vy = dx / baseline, dy / baseline
            obs.append((vx, vy))
            tiles.append(dict(t=t, cx=cx, cy=cy, vx=vx, vy=vy, peak=peak, margin=margin))
        modes = _modes(np.array(obs, np.float64).reshape(-1, 2))
        per_time.append(dict(t=int(t), tiles=len(obs), modes=modes))

    counts = [len(p['modes']) for p in per_time if p['tiles'] >= 6]
    k = int(np.median(counts)) if counts else 0

    # Scale is measured on the DOMINANT PLANE'S OWN TILES. Fitting an expansion to every tile in
    # the frame reads any mixture of two translations as a zoom, because tiles moving at one rate
    # on one side and another rate elsewhere look exactly like divergence. A synthetic occluder
    # sweeping across market-pan pushed its zoom reading from 0.85 to 3.74 px per frame and got a
    # plain pan refused as a zoom.
    zoom_px, scale, zoomed = zoom_score(per_time, tiles)
    return dict(per_time=per_time, k=k, tiles=tiles, baseline=baseline, speed=speed,
                zoom_px=zoom_px, scale=scale, zoomed=zoomed,
                usable_tiles=int(np.median([p['tiles'] for p in per_time])) if per_time else 0)
