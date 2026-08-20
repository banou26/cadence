import cv2, numpy as np, sys
S = '/home/banou/dev/cadence/work/shots/cart-parallax/f%05d.png'

def luma(p):
    b = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32) / 257.0
    return 0.0722*b[:,:,0] + 0.7152*b[:,:,1] + 0.2126*b[:,:,2]

sift = cv2.SIFT_create(nfeatures=8000)
a = luma(S % 0)
for k in (26, 52, 104):
    b = luma(S % k)
    ga = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gb = cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    bf = cv2.BFMatcher()
    m = bf.knnMatch(da, db, k=2)
    good = [x for x, y in m if x.distance < 0.75*y.distance]
    pa = np.float32([ka[x.queryIdx].pt for x in good])
    pb = np.float32([kb[x.trainIdx].pt for x in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=5000)
    s = np.sqrt(M[0,0]**2 + M[1,0]**2)
    rot = np.degrees(np.arctan2(M[1,0], M[0,0]))
    # corner displacement due to scale alone, from image centre
    corner = np.hypot(960, 540) * abs(s - 1.0)
    print('k=%3d matches=%4d inliers=%4d (%.2f)  scale=%.5f rot=%.4fdeg tx=%.2f ty=%.2f corner_from_scale=%.2fpx'
          % (k, len(good), int(inl.sum()), inl.mean(), s, rot, M[0,2], M[1,2], corner))

    # independent photometric scale sweep about the centre, translation refit per scale
    h, w = a.shape
    hi = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    mask = np.abs(hi) > 6.0
    best = []
    for sc in np.arange(0.97, 1.0301, 0.005):
        Ms = np.float32([[sc, 0, (1-sc)*w/2], [0, sc, (1-sc)*h/2]])
        bw = cv2.warpAffine(b, Ms, (w, h), flags=cv2.INTER_CUBIC)
        # small integer translation search
        bestv = 1e9; bestd = None
        for dy in range(-6, 7, 2):
            for dx in range(-6, 7, 2):
                sh = np.roll(np.roll(bw, dy, 0), dx, 1)
                r = np.abs(a - sh)[100:-100, 100:-100]
                mm = mask[100:-100, 100:-100]
                v = float(np.median(r[mm]))
                if v < bestv: bestv, bestd = v, (dx, dy)
        best.append((bestv, sc, bestd))
    best.sort()
    print('    sweep best: median|diff|=%.3f at scale=%.3f shift=%s ; at scale=1.000: %.3f'
          % (best[0][0], best[0][1], best[0][2], [x[0] for x in best if abs(x[1]-1.0) < 1e-6][0]))
