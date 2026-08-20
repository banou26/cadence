#!/usr/bin/env python
"""
probe_grain.py  -  characterise NOISE and PHOTOMETRY of the cadence shots.

Run:  /home/banou/dev/cadence/py probes/probe_grain.py [stage ...]
      stages: scan held photo agg bits  (default: all)

Units convention used everywhere:
  files are uint16 RGB, full range 0..65535.  65535 = 255 * 257, so
  "8 bit grey levels" = value16 / 257.0   (exact mapping of the endpoints)
Nothing is loaded with PIL: PIL truncates these to 8 bit.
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
    """robust sigma from the median absolute deviation about the median"""
    x = x.ravel()
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m))), float(m)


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
    out = {}
    for shot in SHOTS:
        fs = frames(shot)
        t0 = time.time()
        means = np.zeros((len(fs), 4), np.float64)   # B G R Y, in 8 bit levels
        mad = np.zeros(len(fs), np.float64)          # mean |diff| to previous, 8 bit levels
        maxd = np.zeros(len(fs), np.float64)
        ident = np.zeros(len(fs), np.float64)        # fraction of exactly equal pixels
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
        out[shot] = (means, mad, ident)
        p('%-14s %3d frames  %5.1fs   luma mean %.3f..%.3f (8bit levels)'
          % (shot, len(fs), dt, means[:, 3].min(), means[:, 3].max()))
        m = mad[1:]
        p('   consecutive mean|diff| 8bit levels: min %.4f  p10 %.4f  median %.3f  max %.3f'
          % (m.min(), np.percentile(m, 10), np.median(m), m.max()))
        p('   frames whose diff to previous is < 1/20 of the median: %d'
          % int(np.sum(m < np.median(m) / 20)))
    return out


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
    resid_store = {}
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
        results[shot], resid_store[shot] = analyse_held(shot, runs)
    cross_shot(resid_store)
    return results


def cross_shot(store):
    ks = [k for k in store if store[k] is not None]
    if len(ks) < 2:
        return
    p('\n---- [3b] is there a FIXED pattern shared by different shots ----')
    p('correlating the per frame noise residual of one shot against another, same pixel coordinates.')
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = store[ks[i]].ravel(), store[ks[j]].ravel()
            m = min(a.size, b.size)
            p('   %-14s vs %-14s  r = %+.4f' % (ks[i], ks[j], np.corrcoef(a[:m], b[:m])[0, 1]))


def analyse_held(shot, runs, maxpairs=12):
    fs = frames(shot)
    longest = max(runs, key=len)
    # ---- sigma as a function of lag inside one held run -------------------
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
        # residual noise field of one frame against the run mean
        stk = np.stack(ys)
        clean = stk.mean(0)
        resid = stk[0] - clean
        p('       run mean over %d frames, residual of frame %d against it: sigma %.4f 8bit'
          % (len(ys), longest[0], resid.std() / L16))
    else:
        resid = None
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
      % ' '.join('%.3f' % (rsig(d[::2, ::2])[0] / L16) for d in diffs))
    # ---- part 1 -----------------------------------------------------------
    s_all = float(d0.std())
    s_rob, med = rsig(d0)
    frac_nonzero = float(np.mean(np.abs(percha[0]) > 0))
    p('  [1] pair (%d,%d) luma difference:  std %.1f 16bit = %.4f 8bit levels' % (use[0] - 1, use[0], s_all, s_all / L16))
    p('      robust sigma (1.4826*MAD)  %.1f 16bit = %.4f 8bit levels, median %.2f' % (s_rob, s_rob / L16, med))
    p('      exactly identical RGB samples: %.2f%%   |diff|>0 : %.2f%%'
      % (100 * (1 - frac_nonzero), 100 * frac_nonzero))
    q = np.percentile(np.abs(d0), [50, 90, 99, 99.9, 100])
    p('      |diff| percentiles 8bit levels: p50 %.4f p90 %.4f p99 %.4f p99.9 %.3f max %.3f'
      % tuple(q / L16))
    # per channel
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
    # how much of the energy survives a 3x3 box blur, a compact "is it white" number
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
    gx = cv2.Sobel(cv2.GaussianBlur(y, (0, 0), 1.0), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(cv2.GaussianBlur(y, (0, 0), 1.0), cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.blur(np.sqrt(gx * gx + gy * gy) / 8.0, (9, 9))  # 16 bit units per pixel
    p('  [2] sigma binned by local luma (9x9 mean), 8 bit levels:')
    p('        luma bin      pixels    robust sigma    plain std')
    lb = np.clip((ybox / L16 / 16).astype(np.int32), 0, 15)
    prof_lum = []
    for k in range(16):
        m = lb == k
        n = int(m.sum())
        if n < 5000:
            continue
        rs, _ = rsig(d0[m])
        prof_lum.append((k * 16, n, rs / L16, float(d0[m].std()) / L16))
        p('        %3d-%3d   %9d      %.4f        %.4f' % (k * 16, k * 16 + 15, n, rs / L16, d0[m].std() / L16))
    p('  [2] sigma binned by local gradient magnitude (8 bit levels per pixel):')
    p('        grad bin          pixels    robust sigma    plain std')
    edges = np.array([0, .05, .1, .2, .4, .8, 1.6, 3.2, 6.4, 12.8, 1e9])
    g8 = gmag / L16
    prof_grad = []
    for k in range(len(edges) - 1):
        m = (g8 >= edges[k]) & (g8 < edges[k + 1])
        n = int(m.sum())
        if n < 5000:
            continue
        rs, _ = rsig(d0[m])
        prof_grad.append((edges[k], n, rs / L16, float(d0[m].std()) / L16))
        p('        %6.2f-%6.2f   %9d      %.4f        %.4f'
          % (edges[k], min(edges[k + 1], 99.9), n, rs / L16, d0[m].std() / L16))
    # ---- part 3 -----------------------------------------------------------
    p('  [3] correlation between the difference images of held pairs:')
    n = len(diffs)
    cors, shared = [], []
    sub = [d[::3, ::3].ravel() for d in diffs]
    for i in range(n):
        for j in range(i + 1, n):
            c = float(np.corrcoef(sub[i], sub[j])[0, 1])
            if use[i] + 1 == use[j] or use[j] + 1 == use[i]:
                shared.append(c)
            else:
                cors.append(c)
    if shared:
        p('      CONTROL, pairs that share one frame (d=f1-f0 vs f2-f1): mean r %+.4f over %d'
          % (np.mean(shared), len(shared)))
        p('      independent per frame noise predicts exactly -0.5 here, so this also proves the correlation code works')
    if cors:
        p('      pairs with NO frame in common: mean r %+.4f  min %+.4f  max %+.4f  over %d combinations'
          % (np.mean(cors), np.min(cors), np.max(cors), len(cors)))
        p('      a repeating grain pattern would show a large positive r here')
    else:
        p('      not enough disjoint held pairs')
    # averaging many diffs: if the noise is independent the mean shrinks as 1/sqrt(N)
    if n >= 4:
        st = np.stack(diffs)
        mn = st.mean(0)
        pred = np.mean([d.std() for d in diffs]) / np.sqrt(n)
        p('      mean of %d difference images: std %.4f 8bit  (independent noise predicts %.4f)'
          % (n, mn.std() / L16, pred / L16))
        acm = autocorr(mn, 2)
        p('      autocorrelation of that mean at (0,1) %.3f (1,0) %.3f  -> fixed pattern would stay near 1'
          % (acm[0, 1], acm[1, 0]))
    return (dict(sigma8=s_all / L16, sigma8_rob=s_rob / L16, prof_lum=prof_lum,
                 prof_grad=prof_grad, cross_r=float(np.mean(cors)) if cors else None,
                 pairs=use, ac=ac.tolist()),
            resid[::2, ::2].copy() if resid is not None else None)


# ----------------------------------------------------------------------------
# stage photo: part 4
# ----------------------------------------------------------------------------
def est_shift(ya, yb):
    """integer (dy,dx) with  yb[y,x] ~ ya[y+dy, x+dx].  phase correlation then a
    small exhaustive refinement that also settles the sign convention."""
    H, W = ya.shape
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(ya.astype(np.float32), yb.astype(np.float32), win)
    cands = set()
    for s in (1, -1):
        for oy in (-1, 0, 1):
            for ox in (-2, -1, 0, 1, 2):
                cands.add((int(round(s * sy)) + oy, int(round(s * sx)) + ox))
    best, bestv = None, None
    for (dy, dx) in cands:
        v = shift_cost(ya, yb, dy, dx)
        if v is None:
            continue
        if bestv is None or v < bestv:
            bestv, best = v, (dy, dx)
    # local walk to escape the candidate grid
    improved = True
    while improved and best is not None:
        improved = False
        for (oy, ox) in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            c = (best[0] + oy, best[1] + ox)
            v = shift_cost(ya, yb, c[0], c[1])
            if v is not None and v < bestv:
                bestv, best, improved = v, c, True
    return best, bestv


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
    """robust least squares  B ~ g*A + o  on trimmed inliers.  returns g, o, inlier frac, resid sigma"""
    a = A.ravel().astype(np.float64)
    b = B.ravel().astype(np.float64)
    w = np.ones_like(a, bool)
    g, o = 1.0, 0.0
    for _ in range(iters):
        aa, bb = a[w], b[w]
        n = aa.size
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


def stage_photo():
    hdr('STAGE photo  -  part 4, brightness drift and the global gain/offset between frames')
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
          % (means[:, 0].ptp(), means[:, 1].ptp(), means[:, 2].ptp()))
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
        # per channel on the largest useful separation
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
            p('  %s distinct 16 bit values %6d of 65536   values that are an exact 8 bit multiple (v%%257==0): %.3f%%'
              % (name, u, 100 * float(np.mean(ch % 257 == 0))))
        g = im[:, :, 1].astype(np.float64)
        lat10 = np.round(g * 1023.0 / 65535.0) * 65535.0 / 1023.0
        lat8 = np.round(g / 257.0) * 257.0
        p('  distance to the nearest 10 bit lattice point: mean |d| %.2f 16bit units (a random value would give 16.0)'
          % np.abs(g - lat10).mean())
        p('  distance to the nearest 8 bit lattice point : mean |d| %.2f 16bit units (a random value would give 64.2)'
          % np.abs(g - lat8).mean())
        # flat patch plane fit: does the sub LSB content follow a smooth surface
        y = luma(im)
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
        gm = cv2.blur(np.sqrt(gx * gx + gy * gy) / 8.0, (33, 33))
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
        p('     as stored (16 bit) : %.2f 16bit units = %.4f 8 bit levels' % (np.median(res_true), np.median(res_true) / L16))
        p('     after 8 bit rounding: %.2f 16bit units = %.4f 8 bit levels' % (np.median(res_q8), np.median(res_q8) / L16))
        p('     8 bit rounding alone injects an RMS error of 257/sqrt(12) = 74.2 16bit units = 0.289 8 bit levels')


# ----------------------------------------------------------------------------
# stage agg: part 5
# ----------------------------------------------------------------------------
def stage_agg(sig_map):
    hdr('STAGE agg  -  part 5, how many observations to beat one source frame')
    p('difference of two frames has variance 2*sigma_frame^2, so sigma_frame = sigma_diff / sqrt(2).')
    for shot, s in sig_map.items():
        if s is None:
            continue
        sd = s['sigma8_rob']
        sf = sd / np.sqrt(2)
        r = s['cross_r'] if s['cross_r'] is not None else 0.0
        p('\n---- %s ----' % shot)
        p('  measured held pair difference robust sigma  %.4f 8 bit levels' % sd)
        p('  implied single frame noise sigma            %.4f 8 bit levels' % sf)
        p('  measured correlation between independent difference images  r = %.4f' % r)
        floor = sf * np.sqrt(max(r, 0.0))
        p('  common (non averaging) component sqrt(r)*sigma = %.4f 8 bit levels' % floor)
        p('    N    mean of N sigma    median of N sigma    dB gain vs one frame')
        for N in (2, 3, 4, 5, 8, 10, 16, 20, 32, 64):
            sm = sf / np.sqrt(N)
            # median of N gaussian samples, large N efficiency pi/2, small N exact factors
            eff = {2: 1.0, 3: 1.16, 4: 1.09, 5: 1.20, 8: 1.14, 10: 1.21, 16: 1.19, 20: 1.23, 32: 1.22, 64: 1.24}
            smed = sm * eff[N]
            p('   %3d      %.4f            %.4f             %.1f dB' % (N, sm, smed, 20 * np.log10(sf / sm)))
        for target in (0.5, 0.25, 0.1):
            N = int(np.ceil((sf / target) ** 2))
            p('  observations needed for the aggregate sigma to fall under %.2f 8 bit levels: N = %d'
              % (target, max(N, 1)))


def main():
    stages = sys.argv[1:] or ['scan', 'held', 'photo', 'bits', 'agg']
    t0 = time.time()
    sig = None
    if 'scan' in stages:
        stage_scan()
    if 'held' in stages or 'agg' in stages:
        sig = stage_held()
    if 'photo' in stages:
        stage_photo()
    if 'bits' in stages:
        stage_bits()
    if 'agg' in stages and sig:
        stage_agg(sig)
    p('\ntotal runtime %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
