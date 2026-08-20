"""Turn per pair velocities into absolute positions, without letting error accumulate.

Adding up adjacent steps is the obvious thing and it is how registration goes silently wrong. A
per pair error of a hundredth of a pixel is invisible, and over 160 pairs it is a pixel and a
half; a single mis-assigned pair on a multi plane shot is a whole plane's step, and that one
measured 357 px of accumulated error while every pair looked healthy.

So positions are solved jointly against two kinds of evidence at once: the adjacent steps, and
INDEPENDENT direct measurements between frames 8, 16, 32 and 64 apart, taken by integer matching
that never sees the chain. Disagreement between the two is then a number we can print, which is
gate C. Measured drift of an honest chain is 0.093 px at k=48, which is why the robust threshold
sits at 0.25 px: far above the noise, far below a mistake.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix, eye as sparse_eye
from scipy.sparse.linalg import spsolve

from .planes import tile_shifts
from .shot import highpass
from .velocity import refine

HUBER = 0.25          # px, above measured honest drift (0.093 at k=48), below any real mistake
ANCHOR_LAGS = (8, 16, 32, 64)


def direct_offset(shot, t0, t1, v_hint, mask=None, search=48):
    """Independent displacement between two frames, never seeded from the chain.

    Integer matching on the high pass, over a window centred on the hint, then the same subpixel
    parabola the velocity stage uses. Returns (dx, dy, peak) or None when nothing matches.
    """
    a, b = highpass(shot.y(t0)), highpass(shot.y(t1))
    h, w = a.shape
    hx, hy = int(round(v_hint[0])), int(round(v_hint[1]))
    # take a central template that stays inside both frames after the hinted shift
    mx, my = abs(hx) + search + 16, abs(hy) + search + 16
    if mx * 2 + 64 >= w or my * 2 + 64 >= h:
        return None
    ty0, ty1 = my, h - my
    tx0, tx1 = mx, w - mx
    tmpl = a[ty0:ty1, tx0:tx1]
    if tmpl.size == 0 or float(tmpl.std()) < 0.5:
        return None
    sy0, sy1 = max(0, ty0 + hy - search), min(h, ty1 + hy + search)
    sx0, sx1 = max(0, tx0 + hx - search), min(w, tx1 + hx + search)
    region = b[sy0:sy1, sx0:sx1]
    if region.shape[0] <= tmpl.shape[0] or region.shape[1] <= tmpl.shape[1]:
        return None
    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
    _, peak, _, loc = cv2.minMaxLoc(res)
    dx = sx0 + loc[0] - tx0
    dy = sy0 + loc[1] - ty0
    # subpixel: same parabola the velocity stage uses, on the template's own footprint only
    full_mask = np.zeros((h, w), bool)
    full_mask[ty0:ty1, tx0:tx1] = True
    if mask is not None:
        full_mask &= mask
    if not full_mask.any():
        return None
    fx, fy = refine(a, b, full_mask, (dx, dy))
    return float(fx), float(fy), float(peak)


SMOOTH = 0.02         # weight of the constant velocity prior, against step weights near 0.9


def solve_positions(steps, weights, anchors=(), n=None, smooth=SMOOTH):
    """Least squares absolute positions from step and anchor constraints, robustified.

    steps[t] is the measured displacement from frame t to t+1, weights[t] its confidence (0 for a
    GAP). anchors is a list of (i, j, dx, dy, weight). Frame 0 is pinned at the origin.

    A GAP drops its constraint, which DISCONNECTS the chain: the frames after the gap are then
    joined to frame 0 by nothing at all, the normal equations lose rank, and the regulariser pulls
    that whole stretch toward the origin. street-busy measured a total travel of 293.6 px on a
    pan whose 99 steps each read 11.52 px and sum to 1140, purely from 14 gaps. So a weak constant
    velocity prior spans every gap: it is 45 times lighter than a real measurement, so it cannot
    move a frame the data speaks for, and it is the only thing holding a frame the data is silent
    about.
    """
    n = n if n is not None else len(steps) + 1
    rows, cols, vals, rhs, w = [], [], [], [], []
    r = 0

    def add(terms, value, weight):
        """constraint: sum(coef * x[col]) = value"""
        nonlocal r
        if weight <= 0:
            return
        for col, coef in terms:
            rows.append(r); cols.append(col); vals.append(coef)
        rhs.append(value); w.append(weight)
        r += 1

    out = np.zeros((n, 2), np.float64)
    for axis in (0, 1):
        rows, cols, vals, rhs, w = [], [], [], [], []
        r = 0
        add([(0, 1.0)], 0.0, 1e6)                    # pin the origin
        for t, s in enumerate(steps):
            add([(t, -1.0), (t + 1, 1.0)], float(s[axis]), float(weights[t]))
        for (i, j, dx, dy, aw) in anchors:
            add([(i, -1.0), (j, 1.0)], float(dx if axis == 0 else dy), float(aw))
        for t in range(1, n - 1):
            add([(t - 1, 1.0), (t, -2.0), (t + 1, 1.0)], 0.0, smooth)
        A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
        b = np.array(rhs, np.float64)
        ww = np.array(w, np.float64)

        # Solve the normal equations directly, never iteratively. A chain of frame to frame
        # constraints is a path graph, whose condition number grows with the square of its
        # length, and an iterative solver quietly stops short: LSQR at its default limit of 2n
        # returned a total travel of 4.6 px for a shot whose steps sum to 1747.7 px, and reported
        # no error while doing it. The system here is a few hundred unknowns and banded, so a
        # direct factorisation is both exact and faster.
        def normal(weight):
            W = weight * weight
            At = A.T.multiply(W).tocsr()
            M = (At @ A).tocsc() + 1e-9 * sparse_eye(n, format='csc')
            return spsolve(M, At @ b)

        x = normal(ww)
        for _ in range(4):                            # IRLS with a Huber weight
            res = A @ x - b
            scale = np.maximum(np.abs(res), 1e-9)
            hub = np.where(scale <= HUBER, 1.0, HUBER / scale)
            x = normal(ww * np.sqrt(hub))
        out[:, axis] = x
    return out


def gate_chain_vs_direct(shot, positions, mask_at=None, lags=(8, 16, 32)):
    """Gate C: does the solved chain agree with measurements that never saw the chain?

    TWO LEVELS, because one is not enough and the single level version of this gate passed a run
    whose positions were wrong by a factor of 150.

    Level 1 is WIDE and integer: tile matching over a plus or minus 220 px window, which never
    looks at the chain at all. Its job is to catch a chain that locked onto the wrong plane, the
    failure that measured 46 px at a lag of 8 and 357 px cumulatively. The chain must land within
    1.5 px of one of the displacement modes the tiles actually voted for.

    Level 2 is NARROW and subpixel: refine around the chain's own prediction and require
    agreement to 0.25 px, which is well above the 0.093 px an honest chain drifts at k=48.

    Returns (verdict, worst, rows). Verdict is PASS, FAIL, or INCONCLUSIVE. INCONCLUSIVE is a
    real outcome and must never be reported as PASS: the first version of this gate counted only
    rows whose correlation peak cleared 0.3, so a run where NOTHING matched produced an empty
    set, a worst error of 0.0, and a confident PASS on a broken registration.
    """
    rows = []
    worst = 0.0
    usable = 0
    failed = 0
    for k in lags:
        if shot.n <= k + 1:
            continue
        for t in np.linspace(0, shot.n - 1 - k, 5).round().astype(int):
            t = int(t)
            hint = positions[t + k] - positions[t]
            row = dict(t=t, k=k, chain=[float(hint[0]), float(hint[1])])

            # level 1: wide, independent, integer. The window has to cover the displacement being
            # checked or the check reports no evidence for every long lag, which is what the
            # fixed 220 px window did at k=16 and k=32 on a shot moving 780 px in 32 frames.
            reach = int(min(900, np.hypot(*hint) + 60))
            votes = tile_shifts(shot.y(t), shot.y(t + k), search=reach)
            if mask_at is not None and mask_at.get(t) is not None:
                m = mask_at[t]
                votes = [v for v in votes if m[int(v[1]), int(v[0])]]
            # One tile is not a vote. A single surviving tile sitting on a moving cart declared a
            # correct static camera wrong by 67.5 px, so a wide verdict needs a quorum.
            if len(votes) >= 3:
                dv = np.array([[v[2], v[3]] for v in votes], np.float64)
                d2 = np.hypot(dv[:, 0] - hint[0], dv[:, 1] - hint[1])
                row['wide_nearest'] = float(d2.min())
                row['wide_votes'] = len(votes)
                row['wide_best'] = [float(dv[int(np.argmin(d2))][0]),
                                    float(dv[int(np.argmin(d2))][1])]
                if d2.min() > 1.5:
                    row['verdict'] = 'wrong-plane'
                    failed += 1
                    rows.append(row)
                    worst = max(worst, float(d2.min()))
                    continue
            else:
                row['verdict'] = 'no-evidence'
                rows.append(row)
                continue

            # Level 2: subpixel, on THIS PLANE'S PIXELS ONLY, starting from the chain's own
            # prediction and free to move about 1.8 px from it, which covers level 1's tolerance.
            #
            # It does not require a correlation peak. The first version demanded 0.30 from a
            # whole frame template and therefore reported no evidence for every check on
            # street-busy, where fire and characters decorrelate the frame while the background
            # aligns to 0.15 px; and it ran unmasked, so on a static camera it measured the
            # moving cart and called a correct registration wrong by 67.6 px. Correctness is
            # level 1's job, on independent wide evidence. This only asks how far off it is.
            if mask_at is not None and mask_at.get(t) is not None:
                pm = mask_at[t]
            else:
                pm = np.ones((shot.h, shot.w), bool)
            if pm.mean() < 0.01 or len(votes) < 4:
                row['verdict'] = 'no-evidence'
                rows.append(row)
                continue
            a_hp, b_hp = highpass(shot.y(t)), highpass(shot.y(t + k))
            fx, fy = refine(a_hp, b_hp, pm, (hint[0], hint[1]), iters=3, step=1.2)
            err = float(np.hypot(fx - hint[0], fy - hint[1]))
            row.update(direct=[fx, fy], err=err, verdict='ok')
            usable += 1
            worst = max(worst, err)
            rows.append(row)

    if failed:
        return 'FAIL', worst, rows
    if usable < 3:
        return 'INCONCLUSIVE', worst, rows
    return ('PASS' if worst <= 0.25 else 'FAIL'), worst, rows
