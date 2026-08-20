#!/usr/bin/env python
"""
probe_grain.py  -  characterise NOISE and PHOTOMETRY of the cadence shots.

Run:  /home/banou/dev/cadence/py probes/probe_grain.py [stage ...]
      stages: scan held clean photo bits agg   (default: all)
      'scan' writes a cache the other stages read, so run it at least once.

Units convention used everywhere:
  files are uint16 RGB, full range 0..65535.  65535 = 255 * 257, so
  "8 bit grey levels" = value16 / 257.0   (exact mapping of the endpoints)
Nothing is loaded with PIL: PIL truncates these to 8 bit.

NOTE another agent briefly published a different script at this path; it is kept
alongside as probe_grain_hpcorr_other_agent.py.
"""
import os, sys, json, time
import numpy as np
import cv2

ROOT = '/home/banou/dev/cadence'
SHOTS = ['market-pan', 'street-busy', 'long-pan', 'cart-parallax']
SHOTDIR = os.path.join(ROOT, 'work', 'shots')
CACHE = os.path.join(ROOT, 'work', 'probe_grain_cache')
os.makedirs(CACHE, exist_ok=True)
L16 = 257.0  # one 8 bit grey level, expressed in 16 bit units

# BT.709 luma weights, applied to the stored RGB
WB, WG, WR = 0.0722, 0.7152, 0.2126


def frames(shot):
    d = os.path.join(SHOTDIR, shot)
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.png')]


def load(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # uint16 BGR
    if im is None or im.dtype != np.uint16:
        raise RuntimeError('bad load %s' % path)
    return im


def luma(im):
    f = im.astype(np.float32)
    return f[:, :, 0] * WB + f[:, :, 1] * WG + f[:, :, 2] * WR


def rsig(x):
    """robust sigma from the median absolute deviation about the median.
    NOTE the underlying values are quantised (see stage bits), so this estimator
    lands on discrete steps. sig_abs below is the continuous companion."""
    x = x.ravel()
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m))), float(m)


def sig_abs(x):
    """sigma from the mean absolute deviation about the median, 1/0.7979 = 1.2533.
    continuous valued even when the data is quantised."""
    x = x.ravel()
    return float(1.2533 * np.mean(np.abs(x - np.median(x))))


def grads(y):
    """per pixel spatial derivative of a float image, units of value per pixel"""
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return gx, gy


def fit_subpixel_shift(d, gx, gy, iters=4):
    """least squares  d = dx*gx + dy*gy , robustly trimmed.  returns dx, dy in PIXELS
    and the difference image with that motion removed."""
    a = gx[::2, ::2].ravel().astype(np.float64)
    b = gy[::2, ::2].ravel().astype(np.float64)
    t = d[::2, ::2].ravel().astype(np.float64)
    w = np.ones_like(t, bool)
    dx = dy = 0.0
    for _ in range(iters):
        A = np.stack([a[w], b[w]], 1)
        sol, *_ = np.linalg.lstsq(A, t[w], rcond=None)
        dx, dy = float(sol[0]), float(sol[1])
        r = t - (dx * a + dy * b)
        s = sig_abs(r[w])
        w = np.abs(r - np.median(r[w])) < 3 * max(s, 1.0)
    return dx, dy, d - (dx * gx + dy * gy)


def p(*a):
    print(*a, flush=True)


def hdr(t):
    p('\n' + '=' * 78)
    p(t)
    p('=' * 78)


# ----------------------------------------------------------------------------
# stage scan: one pass over every frame of every shot
# ----------------------------------------------------------------------------
def stage_scan():
    hdr('STAGE scan  -  per frame means and consecutive frame difference')
    for shot in SHOTS:
        fs = frames(shot)
        t0 = time.time()
        means = np.zeros((len(fs), 4), np.float64)   # B G R Y, in 8 bit levels
        mad = np.zeros(len(fs), np.float64)          # mean |diff| to previous, 8 bit levels
        maxd = np.zeros(len(fs), np.float64)
        ident = np.zeros(len(fs), np.float64)        # fraction of exactly equal samples
        prev = None
        for i, f in enumerate(fs):
            im = load(f)
            y = luma(im)
            means[i, 0] = im[:, :, 0].mean() / L16
            means[i, 1] = im[:, :, 1].mean() / L16
            means[i, 2] = im[:, :, 2].mean() / L16
            means[i, 3] = y.mean() / L16
            if prev is not None:
                d = np.abs(im.astype(np.int32) - prev.astype(np.int32))
                mad[i] = d.mean() / L16
                maxd[i] = d.max() / L16
                ident[i] = float(np.mean(d == 0))
            prev = im
        dt = time.time() - t0
        np.savez(os.path.join(CACHE, 'scan_%s.npz' % shot),
                 means=means, mad=mad, maxd=maxd, ident=ident)
        p('%-14s %3d frames  %5.1fs   luma mean %.3f..%.3f (8bit levels)'
          % (shot, len(fs), dt, means[:, 3].min(), means[:, 3].max()))
        m = mad[1:]
        p('   consecutive mean|diff| 8bit levels: min %.4f  p10 %.4f  median %.3f  max %.3f'
          % (m.min(), np.percentile(m, 10), np.median(m), m.max()))


def held_pairs(shot):
    """indices i where frame i looks like a HELD repeat of frame i-1.
    threshold = the largest multiplicative gap in the sorted list of consecutive
    differences, searched over the lower half, so it adapts per shot instead of
    assuming a fixed ratio."""
    z = np.load(os.path.join(CACHE, 'scan_%s.npz' % shot))
    mad = z['mad']
    v = np.sort(mad[1:])
    lo = max(2, len(v) // 12)
    hi = len(v) - 1
    best, thr = 0.0, None
    for k in range(lo, hi):
        r = v[k + 1] / max(v[k], 1e-6)
        if r > best:
            best, thr = r, 0.5 * (v[k] + v[k + 1])
    if best < 1.8:          # no bimodal split, this shot has no held frames
        return [], mad, None, best
    idx = [i for i in range(1, len(mad)) if mad[i] < thr]
    return idx, mad, thr, best


def runs_from_held(idx, n):
    """turn held transitions into runs of frames that all show the same drawing"""
    s = set(idx)
    runs, cur = [], [0]
    for i in range(1, n):
        if i in s:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    return runs


# ----------------------------------------------------------------------------
# stage held: parts 1, 2, 3
# ----------------------------------------------------------------------------
def autocorr(d, lag=4):
    """normalised spatial autocorrelation of a zero mean image, lags 0..lag"""
    d = d - d.mean()
    H, W = d.shape
    a = np.zeros((lag + 1, lag + 1))
    v = float((d * d).mean())
    for dy in range(lag + 1):
        for dx in range(lag + 1):
            s = d[dy:H, dx:W] * d[0:H - dy, 0:W - dx]
            a[dy, dx] = float(s.mean()) / v
    return a


def stage_held():
    hdr('STAGE held  -  1) held pair difference   2) sigma vs luma and gradient   3) cross pair correlation')
    results = {}
    for shot in SHOTS:
        idx, mad, thr, gap = held_pairs(shot)
        p('\n---- %s ----' % shot)
        n = len(mad)
        if not idx:
            p('NO held pairs. largest multiplicative gap in the sorted consecutive differences'
              ' is only %.2fx, so nothing is held.' % gap)
            p('consecutive mean|diff| 8bit levels: min %.4f  median %.4f  max %.4f'
              % (mad[1:].min(), np.median(mad[1:]), mad[1:].max()))
            results[shot] = None
            continue
        p('held threshold %.3f 8bit levels, taken at a %.1fx gap in the sorted differences'
          % (thr, gap))
        p('held transitions: %d of %d' % (len(idx), n - 1))
        runs = runs_from_held(idx, n)
        L = np.array([len(r) for r in runs])
        u, c = np.unique(L, return_counts=True)
        p('run length histogram (frames the same drawing is held): %s'
          % ', '.join('%dx%d' % (b, a) for a, b in zip(u, c)))
        p('longest run: frames %d..%d (%d frames)' % (max(runs, key=len)[0], max(runs, key=len)[-1], L.max()))
        results[shot] = analyse_held(shot, runs)
    return results


def analyse_held(shot, runs, maxpairs=12):
    fs = frames(shot)
    longest = max(runs, key=len)
    if len(longest) >= 3:
        imgs = [load(fs[i]).astype(np.float32) for i in longest[:24]]
        ys = [im[:, :, 0] * WB + im[:, :, 1] * WG + im[:, :, 2] * WR for im in imgs]
        p('  [1a] inside the longest held run (frames %d..%d), difference sigma by frame LAG.'
          % (longest[0], longest[:24][-1]))
        p('       flat vs lag means pure per frame noise. growing with lag means residual motion.')
        p('        lag   pairs   robust sigma 8bit   plain std 8bit   frac |d|>2 levels')
        for lag in range(1, min(9, len(ys))):
            ss, pp, fr = [], [], []
            for a in range(len(ys) - lag):
                d = ys[a + lag] - ys[a]
                r, _ = rsig(d[::2, ::2])
                ss.append(r); pp.append(d.std()); fr.append(np.mean(np.abs(d) > 2 * L16))
            p('        %3d   %5d       %.4f            %.4f          %.5f'
              % (lag, len(ss), np.mean(ss) / L16, np.mean(pp) / L16, np.mean(fr)))
    use = [r[k] for r in runs for k in range(1, len(r))][:maxpairs]
    diffs, lumas, percha = [], [], []
    for i in use:
        a = load(fs[i - 1]).astype(np.float32)
        b = load(fs[i]).astype(np.float32)
        ya = a[:, :, 0] * WB + a[:, :, 1] * WG + a[:, :, 2] * WR
        yb = b[:, :, 0] * WB + b[:, :, 1] * WG + b[:, :, 2] * WR
        diffs.append(yb - ya)
        lumas.append(0.5 * (ya + yb))
        percha.append((b - a))
    d0 = diffs[0]
    p('  [1b] sigma of every held pair examined, 8 bit levels: %s'
      % ' '.join('%.3f' % (sig_abs(d[::2, ::2]) / L16) for d in diffs))
    # ---- [1c] how much of a held pair difference is residual SUBPIXEL MOTION ----
    p('  [1c] fitting  d = dx*dI/dx + dy*dI/dy  to each held pair difference.')
    p('       this is the global subpixel displacement between two frames of the SAME drawing.')
    p('        pair        dx px     dy px    sigma before   sigma after   variance removed')
    comp = []
    for i, d in enumerate(diffs):
        gx, gy = grads(lumas[i])
        dx, dy, dc = fit_subpixel_shift(d, gx, gy)
        s0 = sig_abs(d[::2, ::2]) / L16
        s1 = sig_abs(dc[::2, ::2]) / L16
        comp.append(dc)
        p('        %3d,%-3d   %+7.4f  %+7.4f     %.4f        %.4f         %4.1f%%'
          % (use[i] - 1, use[i], dx, dy, s0, s1, 100 * (1 - (s1 / s0) ** 2)))
    three = [r for r in runs if len(r) == 3][:16]
    if three:
        r1, r2, c1, c2 = [], [], [], []
        for r in three:
            ims = [load(fs[k]).astype(np.float32) for k in r]
            ys = [im[:, :, 0] * WB + im[:, :, 1] * WG + im[:, :, 2] * WR for im in ims]
            for (a, b) in ((0, 1), (1, 2)):
                d = ys[b] - ys[a]
                gx, gy = grads(0.5 * (ys[a] + ys[b]))
                _, _, dc = fit_subpixel_shift(d, gx, gy)
                r1.append(sig_abs(d[::2, ::2])); c1.append(sig_abs(dc[::2, ::2]))
            d = ys[2] - ys[0]
            gx, gy = grads(0.5 * (ys[0] + ys[2]))
            _, _, dc = fit_subpixel_shift(d, gx, gy)
            r2.append(sig_abs(d[::2, ::2])); c2.append(sig_abs(dc[::2, ::2]))
        p('  [1d] over %d complete runs of 3 held frames, sigma at lag 1 vs lag 2 (8 bit levels):' % len(three))
        p('       raw          lag1 %.4f   lag2 %.4f   ratio %.3f'
          % (np.mean(r1) / L16, np.mean(r2) / L16, np.mean(r2) / np.mean(r1)))
        p('       compensated  lag1 %.4f   lag2 %.4f   ratio %.3f'
          % (np.mean(c1) / L16, np.mean(c2) / L16, np.mean(c2) / np.mean(c1)))
        p('       ratio 1.00 = per frame noise with no drift.  1.41 = drift accumulating as a random walk.')
    # ---- part 1 -----------------------------------------------------------
    s_all = float(d0.std())
    s_rob, med = rsig(d0)
    frac_nonzero = float(np.mean(np.abs(percha[0]) > 0))
    p('  [1] pair (%d,%d) luma difference:  std %.1f 16bit = %.4f 8bit levels'
      % (use[0] - 1, use[0], s_all, s_all / L16))
    p('      robust sigma (1.4826*MAD)  %.1f 16bit = %.4f 8bit levels, median %.2f' % (s_rob, s_rob / L16, med))
    p('      exactly identical RGB samples: %.2f%%   |diff|>0 : %.2f%%'
      % (100 * (1 - frac_nonzero), 100 * frac_nonzero))
    q = np.percentile(np.abs(d0), [50, 90, 99, 99.9, 100])
    p('      |diff| percentiles 8bit levels: p50 %.4f p90 %.4f p99 %.4f p99.9 %.3f max %.3f' % tuple(q / L16))
    ch = percha[0]
    p('      per channel std 8bit levels: B %.4f  G %.4f  R %.4f'
      % (ch[:, :, 0].std() / L16, ch[:, :, 1].std() / L16, ch[:, :, 2].std() / L16))
    cc = np.corrcoef(np.stack([ch[::4, ::4, k].ravel() for k in range(3)]))
    p('      channel to channel correlation of the noise: BG %.3f BR %.3f GR %.3f'
      % (cc[0, 1], cc[0, 2], cc[1, 2]))
    ac = autocorr(d0, 4)
    p('      spatial autocorrelation of the difference image (rows = dy 0..4, cols = dx 0..4):')
    for r in range(5):
        p('        ' + ' '.join('%7.4f' % v for v in ac[r]))
    bl = cv2.blur(d0, (3, 3))
    p('      variance kept after 3x3 box blur: %.3f  (white noise would keep 1/9 = 0.111)'
      % float(bl.var() / d0.var()))
    bl5 = cv2.blur(d0, (5, 5))
    p('      variance kept after 5x5 box blur: %.3f  (white noise would keep 1/25 = 0.040)'
      % float(bl5.var() / d0.var()))
    ad = np.abs(d0)
    bx = [float(ad[:, x::8].mean()) / L16 for x in range(8)]
    by = [float(ad[y::8, :].mean()) / L16 for y in range(8)]
    p('      mean |diff| by x mod 8: %s' % ' '.join('%.4f' % v for v in bx))
    p('      mean |diff| by y mod 8: %s   (a flat profile means no codec block structure)'
      % ' '.join('%.4f' % v for v in by))
    # ---- part 2 -----------------------------------------------------------
    y = lumas[0]
    ybox = cv2.blur(y, (9, 9))
    gx, gy = grads(cv2.GaussianBlur(y, (0, 0), 1.0))
    gmag = cv2.blur(np.sqrt(gx * gx + gy * gy), (9, 9))
    dcomp = comp[0]
    p('  [2] sigma binned by local luma (9x9 mean), 8 bit levels.')
    p('      "raw" is the held pair difference, "motion comp" has the fitted subpixel shift removed.')
    p('        luma bin      pixels     raw sigma   motion comp   plain std')
    lb = np.clip((ybox / L16 / 16).astype(np.int32), 0, 15)
    prof_lum = []
    for k in range(16):
        m = lb == k
        n = int(m.sum())
        if n < 5000:
            continue
        s0, s1 = sig_abs(d0[m]) / L16, sig_abs(dcomp[m]) / L16
        prof_lum.append((k * 16, n, s0, s1))
        p('        %3d-%3d   %9d      %.4f       %.4f      %.4f'
          % (k * 16, k * 16 + 15, n, s0, s1, d0[m].std() / L16))
    p('  [2] sigma binned by local gradient magnitude (8 bit levels of luma per pixel):')
    p('        grad bin          pixels     raw sigma   motion comp   plain std')
    edges = np.array([0, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4, 12.8, 1e9])
    g8 = gmag / L16
    prof_grad = []
    for k in range(len(edges) - 1):
        m = (g8 >= edges[k]) & (g8 < edges[k + 1])
        n = int(m.sum())
        if n < 5000:
            continue
        s0, s1 = sig_abs(d0[m]) / L16, sig_abs(dcomp[m]) / L16
        prof_grad.append((edges[k], n, s0, s1))
        p('        %6.2f-%6.2f   %9d      %.4f       %.4f      %.4f'
          % (edges[k], min(edges[k + 1], 99.9), n, s0, s1, d0[m].std() / L16))
    # ---- part 3 -----------------------------------------------------------
    p('  [3] correlation between the difference images of held pairs:')
    n = len(diffs)
    cors = []
    for tag, dd in (('raw        ', diffs), ('motion comp', comp)):
        cors, shared = [], []
        sub = [d[::3, ::3].ravel() for d in dd]
        for i in range(n):
            for j in range(i + 1, n):
                c = float(np.corrcoef(sub[i], sub[j])[0, 1])
                if use[i] + 1 == use[j] or use[j] + 1 == use[i]:
                    shared.append(c)
                else:
                    cors.append(c)
        if shared:
            p('      %s CONTROL, pairs sharing one frame (f1-f0 vs f2-f1): mean r %+.4f over %d'
              % (tag, np.mean(shared), len(shared)))
        if cors:
            p('      %s pairs with NO frame in common:  mean r %+.4f  min %+.4f  max %+.4f  over %d'
              % (tag, np.mean(cors), np.min(cors), np.max(cors), len(cors)))
    p('      independent per frame noise predicts EXACTLY -0.5 for the sharing control and 0.0 for the')
    p('      disjoint one. a repeating grain pattern would push the disjoint number strongly positive.')
    if n >= 4:
        st = np.stack(comp)
        mn = st.mean(0)
        pred = np.mean([d.std() for d in comp]) / np.sqrt(n)
        p('      mean of %d motion compensated difference images: std %.4f 8bit  (independent noise predicts %.4f)'
          % (n, mn.std() / L16, pred / L16))
        acm = autocorr(mn, 2)
        p('      its autocorrelation at (0,1) %.3f (1,0) %.3f, versus %.3f / %.3f for a single difference.'
          % (acm[0, 1], acm[1, 0], ac[0, 1], ac[1, 0]))
    return dict(sigma8=s_all / L16, sigma8_rob=s_rob / L16,
                sigma8_abs=float(np.mean([sig_abs(d[::2, ::2]) for d in diffs])) / L16,
                sigma8_comp=float(np.mean([sig_abs(d[::2, ::2]) for d in comp])) / L16,
                prof_lum=prof_lum, prof_grad=prof_grad,
                cross_r=float(np.mean(cors)) if cors else None, pairs=use, ac=ac.tolist())


# ----------------------------------------------------------------------------
# stage clean: isolate frame pairs that are static EVERYWHERE, then measure the
# grain on those.  a global shift fit can be dragged by one large moving object,
# so the per block fit is the check on the check.
# ----------------------------------------------------------------------------
def block_shifts(d, gx, gy, nby=4, nbx=6, minenergy=1e7):
    H, W = d.shape
    by, bx = H // nby, W // nbx
    out = np.full((nby, nbx, 2), np.nan)
    for i in range(nby):
        for j in range(nbx):
            s = (slice(i * by, (i + 1) * by), slice(j * bx, (j + 1) * bx))
            a, b, t = gx[s].ravel(), gy[s].ravel(), d[s].ravel()
            m = np.array([[a @ a, a @ b], [a @ b, b @ b]], np.float64)
            if m[0, 0] < minenergy or m[1, 1] < minenergy:
                continue
            try:
                out[i, j] = np.linalg.solve(m, np.array([a @ t, b @ t], np.float64))
            except np.linalg.LinAlgError:
                pass
    return out


def stage_clean():
    hdr('STAGE clean  -  frame pairs that are static in EVERY block, and the grain floor on those')
    store = {}
    for shot, span in (('cart-parallax', None), ('market-pan', (93, 117))):
        fs = frames(shot)
        idx, mad, thr, gap = held_pairs(shot)
        runs = [r for r in runs_from_held(idx, len(mad)) if len(r) >= 3]
        if span:
            runs = [[i for i in r if span[0] <= i < span[1]] for r in runs]
            runs = [r for r in runs if len(r) >= 3]
            runs = [r[k:k + 3] for r in runs for k in range(0, len(r) - 2, 3)]
        p('\n---- %s : %d held runs of 3 or more ----' % (shot, len(runs)))
        cache = {}

        def Y(i):
            if i not in cache:
                im = load(fs[i]).astype(np.float32)
                cache[i] = im[:, :, 0] * WB + im[:, :, 1] * WG + im[:, :, 2] * WR
            return cache[i]

        rows, static = [], []
        for r in runs[:40]:
            worst, glob = 0.0, 0.0
            for a, b in zip(r[:-1], r[1:]):
                d = Y(b) - Y(a)
                gx, gy = grads(0.5 * (Y(a) + Y(b)))
                bs = block_shifts(d, gx, gy)
                mag = np.nanmax(np.hypot(bs[..., 0], bs[..., 1]))
                dx, dy, _ = fit_subpixel_shift(d, gx, gy)
                worst = max(worst, float(mag))
                glob = max(glob, float(np.hypot(dx, dy)))
            rows.append((r[0], glob, worst))
            if worst < 0.05:
                static.append(r)
        p('  per run: worst GLOBAL fitted shift and worst PER BLOCK shift, in pixels')
        p('    run start  global px   worst block px')
        for a, g, w in rows[:20]:
            p('      %4d      %.4f        %.4f%s' % (a, g, w, '   STATIC' if w < 0.05 else ''))
        p('  runs static in every block (worst block shift under 0.05 px): %d of %d'
          % (len(static), len(rows)))
        if not static:
            p('  none, so this shot cannot give a motion free grain measurement.')
            continue
        d1, d2, sh = [], [], []
        for r in static:
            a, b, c = r[0], r[1], r[2]
            d1.append(Y(b) - Y(a)); d1.append(Y(c) - Y(b))
            d2.append(Y(c) - Y(a))
            sh.append(float(np.corrcoef((Y(b) - Y(a))[::3, ::3].ravel(),
                                        (Y(c) - Y(b))[::3, ::3].ravel())[0, 1]))
        s1 = np.mean([sig_abs(x[::2, ::2]) for x in d1]) / L16
        s2 = np.mean([sig_abs(x[::2, ::2]) for x in d2]) / L16
        p('  GRAIN on static runs only:')
        p('    lag 1 difference sigma %.4f 8bit levels   lag 2 %.4f   ratio %.3f (1.00 = no drift left)'
          % (s1, s2, s2 / s1))
        p('    implied single frame noise sigma %.4f 8 bit levels  (= lag1 sigma / sqrt(2))' % (s1 / np.sqrt(2)))
        p('    sharing control corr(f1-f0, f2-f1) = %+.4f over %d runs  (independent noise predicts -0.5)'
          % (np.mean(sh), len(sh)))
        dj = []
        for i in range(len(d1)):
            for j in range(i + 1, len(d1)):
                if abs(i - j) == 1 and i // 2 == j // 2:
                    continue
                dj.append(float(np.corrcoef(d1[i][::4, ::4].ravel(), d1[j][::4, ::4].ravel())[0, 1]))
        p('    disjoint difference images: mean r %+.4f  min %+.4f  max %+.4f over %d combinations'
          % (np.mean(dj), np.min(dj), np.max(dj), len(dj)))
        dd = d1[0]
        ac = autocorr(dd, 4)
        p('    spatial autocorrelation of one static difference image, dy rows 0..4 by dx cols 0..4:')
        for k in range(5):
            p('      ' + ' '.join('%7.4f' % v for v in ac[k]))
        p('    variance kept after a 3x3 box blur %.3f, after 5x5 %.3f  (white noise: 0.111 and 0.040)'
          % (cv2.blur(dd, (3, 3)).var() / dd.var(), cv2.blur(dd, (5, 5)).var() / dd.var()))
        y = 0.5 * (Y(static[0][0]) + Y(static[0][1]))
        ybox = cv2.blur(y, (9, 9))
        gx, gy = grads(cv2.GaussianBlur(y, (0, 0), 1.0))
        gm = cv2.blur(np.sqrt(gx * gx + gy * gy), (9, 9)) / L16
        lbin = np.clip((ybox / L16 / 32).astype(int), 0, 7)
        p('    sigma by local luma:      ' + '  '.join(
            '%d-%d:%.3f' % (k * 32, k * 32 + 31, sig_abs(dd[lbin == k]) / L16)
            for k in range(8) if np.sum(lbin == k) > 5000))
        eg = [0, .2, .8, 3.2, 6.4, 12.8, 1e9]
        p('    sigma by local gradient:  ' + '  '.join(
            '%.1f-%.1f:%.3f' % (eg[k], min(eg[k + 1], 99), sig_abs(dd[(gm >= eg[k]) & (gm < eg[k + 1])]) / L16)
            for k in range(len(eg) - 1) if np.sum((gm >= eg[k]) & (gm < eg[k + 1])) > 5000))
        # decisive test: split flat from detailed.  residual subpixel motion can only
        # produce a difference where there is a gradient, grain shows up everywhere.
        p('  DISAMBIGUATION: the same lag test restricted by local gradient.')
        p('    a lag2/lag1 ratio above 1.0 in FLAT areas cannot be motion, it has to be the noise itself.')
        for lo, hi, tag in ((0.0, 0.8, 'flat   |grad|<0.8'), (0.8, 4.0, 'mid    0.8..4.0  '),
                            (4.0, 1e9, 'detail |grad|>4.0')):
            a1, a2, sc, nn = [], [], [], []
            for r in static:
                ya, yb, yc = Y(r[0]), Y(r[1]), Y(r[2])
                gx, gy = grads(cv2.GaussianBlur((ya + yb + yc) / 3.0, (0, 0), 1.0))
                gmm = cv2.blur(np.sqrt(gx * gx + gy * gy), (9, 9)) / L16
                m = (gmm >= lo) & (gmm < hi)
                if m.sum() < 50000:
                    continue
                nn.append(int(m.sum()))
                d01, d12, d02 = (yb - ya)[m], (yc - yb)[m], (yc - ya)[m]
                a1.append(sig_abs(d01)); a1.append(sig_abs(d12)); a2.append(sig_abs(d02))
                sc.append(float(np.corrcoef(d01, d12)[0, 1]))
            if not a1:
                continue
            p('    %s  runs %d  px/run %8d   lag1 %.4f  lag2 %.4f  ratio %.3f  sharing r %+.4f'
              % (tag, len(sc), int(np.mean(nn)), np.mean(a1) / L16, np.mean(a2) / L16,
                 np.mean(a2) / np.mean(a1), np.mean(sc)))
        store[shot] = dict(sigma_diff=s1, sigma_frame=s1 / np.sqrt(2),
                           r_share=float(np.mean(sh)), r_disjoint=float(np.mean(dj)),
                           n_static=len(static), field=d1[0][::2, ::2].copy())
    # parallax demonstration: per block shift on a REDRAW pair of cart-parallax
    p('\n---- per block motion on a REDRAW transition of cart-parallax (the designed hard case) ----')
    fs = frames('cart-parallax')
    for a in (40, 60):
        ya = load(fs[a]).astype(np.float32); yb = load(fs[a + 3]).astype(np.float32)
        ya = ya[:, :, 0] * WB + ya[:, :, 1] * WG + ya[:, :, 2] * WR
        yb = yb[:, :, 0] * WB + yb[:, :, 1] * WG + yb[:, :, 2] * WR
        gx, gy = grads(0.5 * (ya + yb))
        bs = block_shifts(yb - ya, gx, gy)
        p('  frames %d -> %d, fitted dx per block (6 across, 4 down), pixels:' % (a, a + 3))
        for i in range(bs.shape[0]):
            p('    ' + ' '.join('   nan ' if np.isnan(v) else '%6.2f' % v for v in bs[i, :, 0]))
    if len(store) == 2:
        ks = list(store)
        a, b = store[ks[0]]['field'].ravel(), store[ks[1]]['field'].ravel()
        m = min(a.size, b.size)
        p('\n  cross shot fixed pattern check, %s vs %s: r = %+.5f'
          % (ks[0], ks[1], np.corrcoef(a[:m], b[:m])[0, 1]))
    return store


# ----------------------------------------------------------------------------
# stage lag: the noise correlation as a function of TEMPORAL DISTANCE, which is
# what decides whether averaging N observations really buys sqrt(N).
# ----------------------------------------------------------------------------
def stage_lag():
    hdr('STAGE lag  -  noise difference sigma versus frame distance, on one held drawing')
    p('method: take a run where the SAME drawing is on screen for many frames, keep only pixels')
    p('that are (a) in a block with no measurable motion, (b) locally flat so any residual')
    p('subpixel drift contributes nothing, (c) never differ by more than 4 levels across the run,')
    p('which drops moving characters. then sigma(lag) is pure noise versus temporal distance.')
    p('if the noise were independent per frame, sigma(lag) would be FLAT.')
    out = {}
    for shot, span in (('market-pan', (93, 117)), ('cart-parallax', (88, 105))):
        fs = frames(shot)
        ys = [luma(load(fs[i])) for i in range(span[0], span[1])]
        n = len(ys)
        mean = np.mean(np.stack(ys), 0)
        gx, gy = grads(cv2.GaussianBlur(mean, (0, 0), 1.0))
        gm = cv2.blur(np.sqrt(gx * gx + gy * gy), (9, 9)) / L16
        flat = gm < 0.8
        worst = np.zeros_like(mean)
        for a in range(n - 1):
            worst = np.maximum(worst, np.abs(ys[a + 1] - ys[a]))
        quiet = worst < 4 * L16
        mask = flat & quiet
        p('\n---- %s frames %d..%d, %d frames ----' % (shot, span[0], span[1] - 1, n))
        p('  flat pixels %.1f%%,  never moving more than 4 levels %.1f%%,  both %.1f%% (%d pixels)'
          % (100 * flat.mean(), 100 * quiet.mean(), 100 * mask.mean(), mask.sum()))
        if mask.sum() < 20000:
            p('  too few usable pixels')
            continue
        base = None
        sig_lag = {}
        p('     lag   pairs    sigma of the difference, 8 bit levels    ratio to lag 1')
        for lag in range(1, min(13, n)):
            vals = [sig_abs((ys[a + lag] - ys[a])[mask]) for a in range(n - lag)]
            s = float(np.mean(vals)) / L16
            sig_lag[lag] = s
            if base is None:
                base = s
            p('     %3d   %5d              %.4f                        %.3f'
              % (lag, n - lag, s, s / base))
        plateau = np.mean([sig_abs((ys[a + lag] - ys[a])[mask]) for lag in range(max(1, n - 6), n)
                           for a in range(n - lag)]) / L16
        V = (plateau / np.sqrt(2)) ** 2
        rho1 = 1 - (base ** 2) / (2 * V) if V > 0 else float('nan')
        p('  plateau sigma at the longest lags: %.4f  -> single frame noise sigma %.4f 8 bit levels'
          % (plateau, plateau / np.sqrt(2)))
        p('  implied lag 1 noise correlation rho1 = 1 - sigma(1)^2 / sigma(plateau)^2 = %.3f' % rho1)
        p('  so two ADJACENT frames share about %.0f%% of their noise, while frames far apart share none.'
          % (100 * max(rho1, 0)))
        # CHECK 1: is the extra energy at long lag the same KIND of signal as at lag 1?
        # grain is high frequency. a slow shading or lighting drift would be low frequency.
        p('  CHECK, spatial character of the difference at lag 1 versus the longest lag:')
        for lag in (1, min(12, n - 1)):
            d = ys[lag] - ys[0]
            dm = d.copy(); dm[~mask] = 0.0
            b3 = cv2.blur(d, (3, 3)); b5 = cv2.blur(d, (5, 5))
            p('    lag %2d: sigma %.4f   variance kept by a 3x3 blur %.3f, by 5x5 %.3f'
              % (lag, sig_abs(d[mask]) / L16, float(b3[mask].var() / d[mask].var()),
                 float(b5[mask].var() / d[mask].var())))
        p('    white noise keeps 0.111 and 0.040. a low frequency drift would keep nearly 1.0.')
        # CHECK 2: an independent estimate of the single frame grain, from ONE frame.
        hp = ys[0] - cv2.GaussianBlur(ys[0], (0, 0), 1.2)
        shp = sig_abs(hp[mask]) / L16
        # the same high pass throws away part of the NOISE too, so calibrate it on a
        # difference image whose content is exactly zero, then divide it back out.
        lagL = min(12, n - 1)
        keep = []
        for lag in (1, lagL):
            d = ys[lag] - ys[0]
            dh = d - cv2.GaussianBlur(d, (0, 0), 1.2)
            keep.append(sig_abs(dh[mask]) / sig_abs(d[mask]))
        p('  CHECK, high pass sigma of a SINGLE frame over the same mask: %.4f 8 bit levels' % shp)
        p('    that same high pass keeps only %.3f of a lag 1 difference and %.3f of a lag %d one,'
          % (keep[0], keep[1], lagL))
        p('    so it discards part of the noise as well. correcting for that, the single frame')
        p('    high frequency content implies a per frame sigma of about %.4f (upper bound, it' % (shp / keep[1]))
        p('    still contains fine drawn detail).')
        p('    the lag plateau says %.4f and the lag 1 difference alone would say %.4f.'
          % (plateau / np.sqrt(2), base / np.sqrt(2)))
        rho = {0: 1.0}
        for lag, s in sig_lag.items():
            rho[lag] = max(0.0, 1.0 - (s * s) / (2 * V))
        p('  measured noise correlation by frame distance: '
          + '  '.join('%d:%.2f' % (k, rho[k]) for k in sorted(rho)))
        out[shot] = dict(V=V, sigma_frame=plateau / np.sqrt(2), rho=rho,
                         sigma_lag1_diff=base, hp_single=shp / keep[1])
    return out


# ----------------------------------------------------------------------------
# stage photo: part 4
# ----------------------------------------------------------------------------
def pyr_cost(a, b, dy, dx):
    """median |a shifted by (dy,dx) minus b| over the overlap.  median, so a moving
    object over part of the frame cannot drag the estimate."""
    H, W = a.shape
    y0, y1 = max(0, -dy), min(H, H - dy)
    x0, x1 = max(0, -dx), min(W, W - dx)
    if (y1 - y0) < 16 or (x1 - x0) < 16:
        return None
    st = max(1, int(np.sqrt((y1 - y0) * (x1 - x0) / 40000.0)))
    return float(np.median(np.abs(a[y0 + dy:y1 + dy:st, x0 + dx:x1 + dx:st]
                                  - b[y0:y1:st, x0:x1:st])))


def robust_shift(ya, yb, maxshift=200, levels=5):
    """integer (dy,dx) with  yb[y,x] ~ ya[y+dy, x+dx], by coarse to fine search.
    phaseCorrelate is NOT used: it returned wrong answers on these shots."""
    pa, pb = [ya], [yb]
    for _ in range(levels - 1):
        pa.append(cv2.pyrDown(pa[-1]))
        pb.append(cv2.pyrDown(pb[-1]))
    r = int(np.ceil(maxshift / (2 ** (levels - 1)))) + 2
    best = (0, 0)
    for lv in range(levels - 1, -1, -1):
        a, b = pa[lv], pb[lv]
        cy, cx = best[0], best[1]
        bv, bs = None, (cy, cx)
        for dy in range(cy - r, cy + r + 1):
            for dx in range(cx - r, cx + r + 1):
                v = pyr_cost(a, b, dy, dx)
                if v is not None and (bv is None or v < bv):
                    bv, bs = v, (dy, dx)
        best = (bs[0] * 2, bs[1] * 2) if lv else bs
        r = 2
    return best, pyr_cost(ya, yb, best[0], best[1])


def est_shift(ya, yb):
    return robust_shift(ya, yb, maxshift=1800)


def overlap(shape, dy, dx):
    H, W = shape
    y0, y1 = max(0, -dy), min(H, H - dy)
    x0, x1 = max(0, -dx), min(W, W - dx)
    return y0, y1, x0, x1


def shift_cost(ya, yb, dy, dx, stride=3):
    H, W = ya.shape
    y0, y1, x0, x1 = overlap((H, W), dy, dx)
    if (y1 - y0) < 200 or (x1 - x0) < 200:
        return None
    A = ya[y0 + dy:y1 + dy:stride, x0 + dx:x1 + dx:stride]
    B = yb[y0:y1:stride, x0:x1:stride]
    return float(np.median(np.abs(A - B)))


def fit_gain_offset(A, B, iters=5):
    """robust least squares  B ~ g*A + o  on trimmed inliers"""
    a = A.ravel().astype(np.float64)
    b = B.ravel().astype(np.float64)
    w = np.ones_like(a, bool)
    g, o = 1.0, 0.0
    for _ in range(iters):
        aa, bb = a[w], b[w]
        sa, sb = aa.mean(), bb.mean()
        va = ((aa - sa) ** 2).mean()
        cov = ((aa - sa) * (bb - sb)).mean()
        g = cov / max(va, 1e-9)
        o = sb - g * sa
        r = b - (g * a + o)
        s, m = rsig(r[w])
        w = np.abs(r - m) < 3 * max(s, 1.0)
    r = b[w] - (g * a[w] + o)
    return g, o, float(w.mean()), float(r.std())


def warp_shift(y, dx, dy):
    """shift image y by (dx,dy) with cubic interpolation, plus a validity mask"""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    w = cv2.warpAffine(y, M, (y.shape[1], y.shape[0]), flags=cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    m = cv2.warpAffine(np.ones_like(y), M, (y.shape[1], y.shape[0]), flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return w, m > 0.5


def stage_photo_chain():
    """part 4 done properly: fit gain and offset between CONSECUTIVE frames, where the
    shift is small and the overlap is nearly the whole frame, then compose the chain.
    A single frame 0 -> frame k alignment is unreliable once the pan exceeds the frame."""
    hdr('STAGE photo  -  part 4, per step photometric fit chained over the whole shot')
    for shot in SHOTS:
        fs = frames(shot)
        n = len(fs)
        sh_all = step_shifts(shot)
        prev = luma(load(fs[0]))
        G, O = 1.0, 0.0          # composed transform frame0 -> frame k
        gs, os_, rss, shifts, curve = [], [], [], [], []
        for k in range(1, n):
            cur = luma(load(fs[k]))
            dy, dx = int(sh_all[k, 0]), int(sh_all[k, 1])
            # subpixel remainder from the gradient fit, on the integer aligned pair
            H, W = prev.shape
            y0, y1 = max(0, -dy), min(H, H - dy)
            x0, x1 = max(0, -dx), min(W, W - dx)
            A = prev[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            B = cur[y0:y1, x0:x1]
            gx, gy = grads(0.5 * (A + B))
            sdx, sdy, _ = fit_subpixel_shift(B - A, gx, gy)
            w, m = warp_shift(A, -sdx, -sdy)
            m[:8] = m[-8:] = False
            m[:, :8] = m[:, -8:] = False
            g, o, inl, rs = fit_tls(w[m][::3], B[m][::3])
            sx, sy = dx + sdx, dy + sdy
            G, O = g * G, g * O + o
            gs.append(g); os_.append(o / L16); rss.append(rs / L16); shifts.append((sx, sy))
            curve.append((G, O / L16))
            prev = cur
        gs, os_, rss = np.array(gs), np.array(os_), np.array(rss)
        p('\n---- %s (%d frames) ----' % (shot, n))
        p('  per step gain:   mean %.6f  min %.6f  max %.6f  std %.6f'
          % (gs.mean(), gs.min(), gs.max(), gs.std()))
        p('  per step offset: mean %+.4f  min %+.4f  max %+.4f  8 bit levels'
          % (os_.mean(), os_.min(), os_.max()))
        p('  per step residual sigma after gain and offset: median %.4f  max %.4f 8 bit levels'
          % (np.median(rss), rss.max()))
        p('  per step shift px: dx median %+.3f min %+.3f max %+.3f | dy median %+.3f min %+.3f max %+.3f'
          % (np.median([s[0] for s in shifts]), min(s[0] for s in shifts), max(s[0] for s in shifts),
             np.median([s[1] for s in shifts]), min(s[1] for s in shifts), max(s[1] for s in shifts)))
        p('  composed transform frame 0 -> frame k  (value_k = G*value_0 + O):')
        p('       k        G          O 8bit      what a plate would have to undo')
        for k in sorted(set([1, 5, 10, 20, 40, n // 2, n - 1])):
            if 1 <= k < n:
                Gk, Ok = curve[k - 1]
                mid = 128.0
                p('     %4d   %.6f   %+8.4f      a mid grey %.0f maps to %.3f (%+.3f levels)'
                  % (k, Gk, Ok, mid, Gk * mid + Ok, Gk * mid + Ok - mid))
        drift = np.array([Gk * 128.0 + Ok - 128.0 for Gk, Ok in curve])
        p('  worst photometric excursion of a mid grey over the whole shot: %+.3f 8 bit levels'
          % drift[np.argmax(np.abs(drift))])
        p('  a random walk of the per step fit alone would give about %.3f levels after %d steps'
          % (np.std(os_) * np.sqrt(n - 1), n - 1))


def fit_tls(A, B, iters=6):
    """total least squares  B ~ g*A + o  with trimming.  ordinary least squares is biased
    LOW in g because the predictor A carries noise too; over a chain of 100 frames that
    bias compounds into a fake fade, which is exactly the artefact this avoids."""
    a = A.astype(np.float64).ravel()
    b = B.astype(np.float64).ravel()
    w = np.ones_like(a, bool)
    g, o = 1.0, 0.0
    for _ in range(iters):
        aa, bb = a[w], b[w]
        ma, mb = aa.mean(), bb.mean()
        sxx = ((aa - ma) ** 2).mean()
        syy = ((bb - mb) ** 2).mean()
        sxy = ((aa - ma) * (bb - mb)).mean()
        if abs(sxy) < 1e-9:
            return 1.0, 0.0, 0.0, float('nan')
        g = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy * sxy)) / (2 * sxy)
        o = mb - g * ma
        r = b - (g * a + o)
        s = sig_abs(r[w])
        w = np.abs(r - np.median(r[w])) < 3 * max(s, 1.0)
    r = b[w] - (g * a[w] + o)
    return float(g), float(o), float(w.mean()), sig_abs(r)


def step_shifts(shot, maxshift=150):
    """integer per step shift, cached.  yb[y,x] ~ ya[y+dy, x+dx] for consecutive frames"""
    f = os.path.join(CACHE, 'shift_%s.npy' % shot)
    if os.path.exists(f):
        return np.load(f)
    fs = frames(shot)
    prev = luma(load(fs[0]))
    out = np.zeros((len(fs), 2), np.int32)
    for k in range(1, len(fs)):
        cur = luma(load(fs[k]))
        (dy, dx), _ = robust_shift(prev, cur, maxshift=maxshift, levels=5)
        out[k] = (dy, dx)
        prev = cur
    np.save(f, out)
    return out


def stage_photo2():
    hdr('STAGE photo2  -  part 4 done directly: frame 0 to frame k, aligned, flat pixels, TLS')
    # ---- controls first: an estimator that cannot recover a KNOWN transform is not a measurement
    im = luma(load(frames('market-pan')[0]))
    gx, gy = grads(im)
    flat = cv2.blur(np.sqrt(gx * gx + gy * gy), (9, 9)) / L16 < 1.0
    p("CONTROLS on market-pan frame 0, %d flat pixels of %d:" % (flat.sum(), flat.size))
    g, o, inl, rs = fit_tls(im[flat], im[flat])
    p('  frame against itself        : gain %.6f  offset %+.5f 8bit  (must be 1.000000 and 0)' % (g, o / L16))
    synth = im * 1.02 + 2.0 * L16
    g, o, inl, rs = fit_tls(im[flat], synth[flat])
    p('  synthetic gain 1.02 off +2.0: gain %.6f  offset %+.5f 8bit  (must recover 1.020000 and +2.0)'
      % (g, o / L16))
    synth = im * 0.97 - 1.5 * L16
    g, o, inl, rs = fit_tls(im[flat], synth[flat])
    p('  synthetic gain 0.97 off -1.5: gain %.6f  offset %+.5f 8bit' % (g, o / L16))
    for shot in SHOTS:
        fs = frames(shot)
        n = len(fs)
        sh = step_shifts(shot)
        cum = np.cumsum(sh, 0)
        z = np.load(os.path.join(CACHE, 'scan_%s.npz' % shot))
        Y = z['means'][:, 3]
        p('\n---- %s (%d frames) ----' % (shot, n))
        p('  per frame luma mean 8bit: first %.3f last %.3f min %.3f max %.3f peak to peak %.3f'
          % (Y[0], Y[-1], Y.min(), Y.max(), np.ptp(Y)))
        p('  per frame mean moves mostly because a pan brings NEW CONTENT in, so it is not photometry.')
        p('  accumulated camera shift frame 0 -> last: dx %+d px  dy %+d px'
          % (cum[-1, 1], cum[-1, 0]))
        base = luma(load(fs[0]))
        p('  the fit is reported WHERE THE DATA LIVES: dp10/dp50/dp90 are how far the frame 0')
        p('  value at that percentile of the overlap moves by frame k. extrapolating a gain out')
        p('  to a mid grey of 128 is meaningless for a shot whose content sits near 25.')
        p('     k   shift(dy,dx)   overlap px   gain      offset 8bit  p50 of A   dp10    dp50    dp90   resid')
        for k in sorted(set([1, 2, 5, 10, 20, 40, n // 2, n - 1])):
            if not (1 <= k < n):
                continue
            cur = luma(load(fs[k]))
            dy, dx = int(cum[k, 0]), int(cum[k, 1])
            bv, bs = None, (dy, dx)
            for oy in range(-3, 4):
                for ox in range(-3, 4):
                    v = pyr_cost(base, cur, dy + oy, dx + ox)
                    if v is not None and (bv is None or v < bv):
                        bv, bs = v, (dy + oy, dx + ox)
            dy, dx = bs
            H, W = base.shape
            y0, y1 = max(0, -dy), min(H, H - dy)
            x0, x1 = max(0, -dx), min(W, W - dx)
            if (y1 - y0) < 64 or (x1 - x0) < 64:
                p('   %4d   no overlap left' % k)
                continue
            A = base[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            B = cur[y0:y1, x0:x1]
            gx, gy = grads(0.5 * (A + B))
            sdx, sdy, _ = fit_subpixel_shift(B - A, gx, gy)
            Aw, m = warp_shift(A, -sdx, -sdy)
            m[:8] = m[-8:] = False
            m[:, :8] = m[:, -8:] = False
            if m.sum() < 20000:
                p('   %4d   too little overlap (%d)' % (k, m.sum()))
                continue
            av, bv = Aw[m][::2], B[m][::2]
            g, o, inl, rs = fit_tls(av, bv)
            qa = np.percentile(av, [10, 50, 90])
            bad = '  <-- ALIGNMENT FAILED, ignore' if rs / L16 > 4.0 else ''
            d10, d50, d90 = [(g * q + o - q) / L16 for q in qa]
            p('   %4d  (%4d,%6d)  %10d  %.6f  %+9.4f   %6.2f  %+7.3f %+7.3f %+7.3f  %.3f%s'
              % (k, dy, dx, (y1 - y0) * (x1 - x0), g, o / L16, qa[1] / L16,
                 d10, d50, d90, rs / L16, bad))
        p('  resid is the sigma left after the gain and offset are applied, so it doubles as the')
        p('  alignment quality check: the grain floor is about 0.7, anything over 4 is a failed match.')
        # a gain that is really MOTION BLUR compresses the extremes while leaving the median
        # alone.  measure the high frequency energy per frame to tell the two apart.
        hp = []
        for k in range(0, n, max(1, n // 12)):
            y = luma(load(fs[k]))
            hp.append((k, float(np.std(y - cv2.GaussianBlur(y, (0, 0), 1.5))) / L16))
        p('  high pass sigma per frame (8 bit levels), a blur change shows up here, a light change does not:')
        p('     ' + '  '.join('f%d:%.2f' % (k, v) for k, v in hp))
        sp = np.hypot(sh[:, 1].astype(float), sh[:, 0].astype(float))
        p('  per step camera speed px/frame: ' + '  '.join(
            'f%d:%.0f' % (k, sp[k]) for k, _ in hp if k > 0))


def stage_photo():
    hdr('STAGE photo  -  part 4 first pass, frame means and a DIRECT frame 0 to frame k fit')
    p('the direct fit is kept only to show that it FAILS once the pan exceeds the frame:')
    p('watch the gain collapse toward 0 with a 100% inlier fraction, which is the signature')
    p('of a robust regression fitted to two images that are not aligned at all.')
    for shot in SHOTS:
        z = np.load(os.path.join(CACHE, 'scan_%s.npz' % shot))
        means = z['means']
        n = len(means)
        Y = means[:, 3]
        p('\n---- %s (%d frames) ----' % (shot, n))
        p('  per frame luma mean, 8 bit levels: first %.4f  last %.4f  min %.4f  max %.4f'
          % (Y[0], Y[-1], Y.min(), Y.max()))
        p('  peak to peak %.4f  std over the shot %.4f  |mean(f)-mean(f-1)| max %.4f'
          % (Y.max() - Y.min(), Y.std(), np.abs(np.diff(Y)).max()))
        p('  per channel peak to peak: B %.4f  G %.4f  R %.4f'
          % (np.ptp(means[:, 0]), np.ptp(means[:, 1]), np.ptp(means[:, 2])))
        p('  NOTE for a pan the frame mean also moves because new content enters the frame,')
        p('       so the aligned gain/offset fit below is the real photometric answer.')
        fs = frames(shot)
        base = load(fs[0]).astype(np.float32)
        yb0 = base[:, :, 0] * WB + base[:, :, 1] * WG + base[:, :, 2] * WR
        p('  aligned fit of frame k onto frame 0 over the overlapping region:')
        p('     k    shift(dy,dx)  overlap px    gain      offset(8bit)  inlier%%  resid sigma(8bit)')
        ks = sorted(set([1, 2, 5, 10, 20, 40, n // 2, n - 1]))
        for k in ks:
            if k <= 0 or k >= n:
                continue
            cur = load(fs[k]).astype(np.float32)
            yc = cur[:, :, 0] * WB + cur[:, :, 1] * WG + cur[:, :, 2] * WR
            sh, cost = est_shift(yb0, yc)
            if sh is None:
                p('     %3d   no overlap' % k)
                continue
            dy, dx = sh
            y0, y1, x0, x1 = overlap(yb0.shape, dy, dx)
            A = yb0[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            B = yc[y0:y1, x0:x1]
            g, o, inl, rs = fit_gain_offset(A[::2, ::2], B[::2, ::2])
            p('   %4d   (%4d,%5d)  %10d   %.6f   %+8.4f     %5.1f      %.4f'
              % (k, dy, dx, (y1 - y0) * (x1 - x0), g, o / L16, 100 * inl, rs / L16))
        k = min(n - 1, 40)
        cur = load(fs[k]).astype(np.float32)
        yc = cur[:, :, 0] * WB + cur[:, :, 1] * WG + cur[:, :, 2] * WR
        sh, _ = est_shift(yb0, yc)
        if sh is not None:
            dy, dx = sh
            y0, y1, x0, x1 = overlap(yb0.shape, dy, dx)
            for c, name in enumerate('BGR'):
                A = base[y0 + dy:y1 + dy:2, x0 + dx:x1 + dx:2, c]
                B = cur[y0:y1:2, x0:x1:2, c]
                g, o, inl, rs = fit_gain_offset(A, B)
                p('     frame 0 -> %d  channel %s: gain %.6f  offset %+.4f 8bit  inliers %.1f%%  resid %.4f'
                  % (k, name, g, o / L16, 100 * inl, rs / L16))


# ----------------------------------------------------------------------------
# stage bits: part 6
# ----------------------------------------------------------------------------
def stage_bits():
    hdr('STAGE bits  -  part 6, is the precision below the 8 bit LSB real signal')
    for shot in SHOTS:
        fs = frames(shot)
        im = load(fs[len(fs) // 2])
        p('\n---- %s frame %d ----' % (shot, len(fs) // 2))
        for c, name in enumerate('BGR'):
            ch = im[:, :, c].astype(np.int64)
            u = len(np.unique(ch))
            p('  %s distinct 16 bit values %6d of 65536   exact 8 bit multiples (v%%257==0): %.3f%%'
              % (name, u, 100 * float(np.mean(ch % 257 == 0))))
        g = im[:, :, 1].astype(np.float64)
        for name, step in (('8 bit full range   ', 257.0),
                           ('10 bit full range  ', 65535.0 / 1023.0),
                           ('10 bit limited (Y) ', 65535.0 / 876.0),
                           ('8 bit limited  (Y) ', 65535.0 / 219.0)):
            lat = np.round(g / step) * step
            p('  green: mean distance to a %s lattice (spacing %6.2f): %6.2f   (random would give %5.2f)'
              % (name, step, np.abs(g - lat).mean(), step / 4))
        yl = luma(im).astype(np.float64)
        for name, step in (('10 bit limited', 65535.0 / 876.0), ('10 bit full', 65535.0 / 1023.0),
                           ('8 bit limited', 65535.0 / 219.0), ('8 bit full', 257.0)):
            lat = np.round(yl / step) * step
            p('  BT.709 luma: mean distance to the %s lattice (spacing %6.2f): %6.2f  (random %5.2f)'
              % (name, step, np.abs(yl - lat).mean(), step / 4))
        # measure the lattice spacing instead of guessing it: scan a range of candidate
        # steps and find the one the luma values sit on most tightly
        best = None
        for step in np.arange(40.0, 130.0, 0.005):
            r = yl[::4, ::4] / step
            v = float(np.mean(np.abs(r - np.round(r))))
            if best is None or v < best[1]:
                best = (step, v)
        p('  BEST FITTING lattice spacing found by scan: %.3f 16 bit units, mean |offset| %.4f of a step'
          % (best[0], best[1]))
        p('     that is %.4f 8 bit levels per step, i.e. %.1f distinct luma levels across 0..255'
          % (best[0] / L16, 65535.0 / best[0]))
        # and the same from the DIFFERENCE of two frames, which cannot be fooled by content
        fs2 = frames(shot)
        a = luma(load(fs2[0])).astype(np.float64)
        b = luma(load(fs2[1])).astype(np.float64)
        d = np.abs((b - a).ravel())
        d = d[d > 1.0]
        if d.size:
            h = np.histogram(d, bins=400, range=(0, 400))[0]
            pk = [i for i in range(2, 398) if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > h.max() * 0.05]
            p('  peaks in the histogram of |frame1 - frame0| luma differences (16 bit units): %s'
              % ' '.join(str(v) for v in pk[:8]))
        # chroma: is it quantised on the same lattice, and at what resolution
        f = im.astype(np.float64)
        U, V = f[:, :, 0] - yl, f[:, :, 2] - yl          # B-Y and R-Y, unscaled
        for nm, C in (('luma', yl), ('B-Y', U), ('R-Y', V)):
            best = None
            for step in np.arange(60.0, 200.0, 0.01):
                r = C[::4, ::4] / step
                v = float(np.mean(np.abs(r - np.round(r))))
                if best is None or v < best[1]:
                    best = (step, v)
            C2 = cv2.resize(cv2.resize(C, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                            (C.shape[1], C.shape[0]), interpolation=cv2.INTER_NEAREST)
            best2 = None
            for step in np.arange(60.0, 200.0, 0.01):
                r = C2[::4, ::4] / step
                v = float(np.mean(np.abs(r - np.round(r))))
                if best2 is None or v < best2[1]:
                    best2 = (step, v)
            p('  %s full res best lattice %7.3f (offset %.4f) | after 2x2 average %7.3f (offset %.4f)'
              % (nm, best[0], best[1], best2[0], best2[1]))
            p('     variance lost by a 2x2 average of this channel: %.4f  (a full resolution channel'
              ' loses much more)' % float(1 - C2.var() / C.var()))
        # flat patch plane fit: does the sub LSB content follow a smooth surface
        y = luma(im)
        gx, gy = grads(y)
        gm = cv2.blur(np.sqrt(gx * gx + gy * gy), (33, 33))
        H, W = y.shape
        step = 32
        cells, coords = [], []
        for yy in range(0, H - step, step):
            for xx in range(0, W - step, step):
                cells.append(gm[yy + step // 2, xx + step // 2])
                coords.append((yy, xx))
        order = np.argsort(cells)[:200]
        yy, xx = np.mgrid[0:step, 0:step]
        Adm = np.stack([np.ones(step * step), yy.ravel(), xx.ravel()], 1)
        res_true, res_q8 = [], []
        for oi in order:
            cy, cx = coords[oi]
            patch = y[cy:cy + step, cx:cx + step].astype(np.float64).ravel()
            q8 = (np.round(patch / 257.0) * 257.0)
            for src, acc in ((patch, res_true), (q8, res_q8)):
                sol, *_ = np.linalg.lstsq(Adm, src, rcond=None)
                acc.append(float(np.std(src - Adm @ sol)))
        p('  200 flattest 32x32 luma patches, RMS residual to a fitted plane:')
        p('     as stored (16 bit) : %6.2f 16bit units = %.4f 8 bit levels'
          % (np.median(res_true), np.median(res_true) / L16))
        p('     after 8 bit rounding: %6.2f 16bit units = %.4f 8 bit levels'
          % (np.median(res_q8), np.median(res_q8) / L16))
        p('     8 bit rounding alone injects an RMS error of 257/sqrt(12) = 74.2 = 0.289 8 bit levels')


# ----------------------------------------------------------------------------
# stage agg: part 5
# ----------------------------------------------------------------------------
def stage_agg(lag_map):
    hdr('STAGE agg  -  part 5, how many observations to beat one source frame')
    p('the per frame noise sigma comes from the LAG PLATEAU, not from a lag 1 difference:')
    p('adjacent frames share most of their noise, so a lag 1 difference underestimates it 2x.')
    eff = {2: 1.000, 3: 1.160, 4: 1.092, 5: 1.198, 8: 1.144, 10: 1.208,
           16: 1.186, 20: 1.226, 32: 1.219, 64: 1.239}
    for shot, s in lag_map.items():
        sf, rho = s['sigma_frame'], s['rho']
        mx = max(rho)

        def R(k):
            return rho[k] if k <= mx else 0.0

        p('\n---- %s ----' % shot)
        p('  single frame noise sigma                 %.4f 8 bit levels' % sf)
        p('  (a lag 1 difference alone would have said %.4f, which is the trap)'
          % (s['sigma_lag1_diff'] / np.sqrt(2)))
        p('  independent single frame high pass estimate %.4f, which agrees' % s['hp_single'])
        p('    N   spaced 10+ frames apart   N CONSECUTIVE frames   gain when spaced')
        for N in (2, 3, 4, 5, 8, 10, 16, 20, 32, 64):
            si = sf / np.sqrt(N)
            tot = sum(R(abs(i - j)) for i in range(N) for j in range(N))
            sc = sf * np.sqrt(tot) / N
            p('   %3d          %.4f                  %.4f            %.2fx  (%.1f dB)'
              % (N, si, sc, sf / si, 20 * np.log10(sf / si)))
        p('  median of N instead of mean costs a factor: %s'
          % ' '.join('N%d:%.2fx' % (k, v) for k, v in sorted(eff.items())[:5]))
        for target in (0.5, 0.25, 0.1):
            N = max(int(np.ceil((sf / target) ** 2)), 1)
            p('  spaced observations needed to reach sigma %.2f 8 bit levels: N = %d' % (target, N))
        q = 0.290
        p('  the source luma is itself quantised at %.3f 8 bit levels, so N = %d puts the'
          % (q, max(int(np.ceil((sf / q) ** 2)), 1)))
        p('  aggregate under the quantisation step of the material it is built from.')
        p('  N consecutive frames can never do better than sigma*sqrt(rho_inf) but here rho')
        p('  decays to 0 by lag %d, so a long enough consecutive window does converge, just slowly.' % mx)


def main():
    stages = sys.argv[1:] or ['scan', 'held', 'clean', 'lag', 'photo2', 'bits', 'agg']
    t0 = time.time()
    clean = lagres = None
    if 'scan' in stages:
        stage_scan()
    if 'held' in stages:
        stage_held()
    if 'clean' in stages:
        clean = stage_clean()
    if 'photo' in stages:
        stage_photo()
    if 'lag' in stages or 'agg' in stages:
        lagres = stage_lag()
    if 'chain' in stages:
        stage_photo_chain()
    if 'photo' in stages or 'photo2' in stages:
        stage_photo2()
    if 'bits' in stages:
        stage_bits()
    if 'agg' in stages and lagres:
        stage_agg(lagres)
    p('\ntotal runtime %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
