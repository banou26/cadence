import cv2, numpy as np, sys, time
cv2.setNumThreads(16)
R = "/home/banou/dev/cadence/work/shots/%s/f%05d.png"

def luma(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
    b, g, r = im[..., 0], im[..., 1], im[..., 2]
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 257.0  # 8-bit scale

def hp(y):
    return y - cv2.GaussianBlur(y, (0, 0), 2.0)

def ncc_shift(a, b, rng):
    """best integer (dx) for band a vs b over +-rng, on high pass, plus peak/2nd ratio"""
    best = []
    for dx in range(-rng, rng + 1):
        if dx >= 0:
            x = a[:, dx:]; y = b[:, :a.shape[1] - dx]
        else:
            x = a[:, :a.shape[1] + dx]; y = b[:, -dx:]
        if x.size < 1000: continue
        xa = x - x.mean(); ya = y - y.mean()
        d = (np.sqrt((xa * xa).sum()) * np.sqrt((ya * ya).sum()))
        best.append((float((xa * ya).sum() / (d + 1e-9)), dx))
    best.sort(reverse=True)
    return best[0], best[1] if len(best) > 1 else (0, 0)

print("=== A. cart-parallax: is there a dolly/scale, or is it static? ===")
# tile-wise integer dx over long baselines. A dolly makes dx vary monotonically with tile x.
for k in (32, 64, 104):
    A = luma(R % ("cart-parallax", 0)); B = luma(R % ("cart-parallax", k))
    ha, hb = hp(A), hp(B)
    row = []
    for tx in range(6):
        x0, x1 = tx * 320, (tx + 1) * 320
        # use a mid vertical band to avoid letterbox
        (c, dx), _ = ncc_shift(ha[300:800, x0:x1], hb[300:800, x0:x1], 24)
        row.append("%+d(%.2f)" % (dx, c))
    print("  0->%3d  dx by tile x: %s" % (k, "  ".join(row)))
    col = []
    for ty in range(4):
        y0, y1 = ty * 270, (ty + 1) * 270
        a = ha[y0:y1].T.copy(); b = hb[y0:y1].T.copy()  # transpose -> sweep dy
        (c, dy), _ = ncc_shift(a, b, 24)
        col.append("%+d(%.2f)" % (dy, c))
    print("           dy by tile y: %s" % ("  ".join(col)))

print()
print("=== B. street-busy: static sky? and how textured is it? ===")
for f0 in (10, 50):
    A = luma(R % ("street-busy", f0)); B = luma(R % ("street-busy", f0 + 8))
    ha, hb = hp(A), hp(B)
    gx = cv2.Sobel(A, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(A, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    for name, y0, y1 in (("sky y0-120", 0, 120), ("sky y0-240", 0, 240), ("mid y400-700", 400, 700)):
        (c, dx), (c2, dx2) = ncc_shift(ha[y0:y1], hb[y0:y1], 110)
        tex = float((gm[y0:y1] > 6).mean())
        print("  f%d..%d %-13s best dx=%+4d r=%.3f | 2nd dx=%+4d r=%.3f | frac|grad|>6 = %.4f  hp_sigma=%.3f"
              % (f0, f0 + 8, name, dx, c, dx2, c2, tex, float(ha[y0:y1].std())))

print()
print("=== C. long-pan: do the 4 planes survive a whole-pixel (not textured-only) census? ===")
A = luma(R % ("long-pan", 60)); B = luma(R % ("long-pan", 68))
ha, hb = hp(A), hp(B)
for tx in range(8):
    x0, x1 = tx * 240, (tx + 1) * 240
    (c, dx), (c2, dx2) = ncc_shift(ha[100:980, x0:x1], hb[100:980, x0:x1], 200)
    print("  x %4d-%4d  best dx=%+5d (%.2f px/f) r=%.3f | 2nd %+5d r=%.3f" % (x0, x1, dx, dx / 8.0, c, dx2, c2))
