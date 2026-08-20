import os, sys, time, json
import numpy as np, cv2
cv2.setNumThreads(16)

SH = "/home/banou/dev/cadence/work/shots"

def luma(p):
    b = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    b = b.astype(np.float32) / 257.0  # 8-bit scale, float
    return 0.0722*b[:,:,0] + 0.7152*b[:,:,1] + 0.2126*b[:,:,2]

def stack(name, step=2):
    fs = sorted(os.listdir(f"{SH}/{name}"))
    out = []
    for f in fs:
        y = luma(f"{SH}/{name}/{f}")
        out.append(y[::step, ::step])
    return np.stack(out)  # T,H,W

t0 = time.time()
S = stack("cart-parallax")
T, H, W = S.shape
print("stack", S.shape, "%.1fs" % (time.time()-t0), flush=True)

# ---- Q: does the camera move / scale on cart-parallax? f0 vs f104, scale sweep
a, b = S[0], S[-1]
def ncc(x, y):
    x = x - x.mean(); y = y - y.mean()
    return float((x*y).sum() / np.sqrt((x*x).sum()*(y*y).sum()))
cy, cx = H/2.0, W/2.0
best = []
for s in np.arange(0.90, 1.101, 0.005):
    M = np.array([[s,0,cx-s*cx],[0,s,cy-s*cy]], np.float32)
    aw = cv2.warpAffine(a, M, (W,H), flags=cv2.INTER_CUBIC)
    m = np.zeros((H,W), bool); m[40:-40, 40:-40] = True
    best.append((ncc(aw[m], b[m]), float(s)))
best.sort(reverse=True)
print("scale sweep f0->f104 top3:", [(round(v,4), s) for v,s in best[:3]], flush=True)

# ---- run structure
# adjacent-frame change indicator per pixel
D = np.abs(np.diff(S, axis=0))          # T-1,H,W
for TH in (3.0, 5.0):
    ch = D > TH                          # change events
    # longest contiguous run of "no change"
    run = np.zeros((H,W), np.int32); cur = np.ones((H,W), np.int32)
    # value accumulation for best run
    bstart = np.zeros((H,W), np.int32); cstart = np.zeros((H,W), np.int32)
    for t in range(T-1):
        c = ch[t]
        cur = np.where(c, 1, cur+1)
        cstart = np.where(c, t+1, cstart)
        upd = cur > run
        bstart = np.where(upd, cstart, bstart)
        run = np.where(upd, cur, run)
    frac = run.astype(np.float32)/T
    print(f"TH={TH} longest-run frames: p5 {np.percentile(run,5):.0f} p25 {np.percentile(run,25):.0f} "
          f"p50 {np.percentile(run,50):.0f} p90 {np.percentile(run,90):.0f}", flush=True)
    for lim in (0.5, 0.34, 0.25):
        print(f"   share of pixels whose longest stable run < {lim:.2f}*T : {float((frac<lim).mean()):.4f}", flush=True)
    # number of distinct runs (segments) per pixel
    nseg = ch.sum(axis=0) + 1
    print(f"   segments/pixel: p50 {np.percentile(nseg,50):.0f} p90 {np.percentile(nseg,90):.0f} max {nseg.max()}", flush=True)

    # median vs longest-run mean, on pixels where median must be contaminated
    med = np.median(S, axis=0)
    idx = np.arange(T)[:,None,None]
    inrun = (idx >= bstart[None]) & (idx < (bstart+run)[None])
    rmean = (S*inrun).sum(0) / np.maximum(inrun.sum(0), 1)
    bad = frac < 0.5
    d = np.abs(med - rmean)
    print(f"   |median - longest-run mean| over ALL px: p50 {np.percentile(d,50):.3f} p90 {np.percentile(d,90):.3f} p99 {np.percentile(d,99):.3f}", flush=True)
    if bad.any():
        db = d[bad]
        print(f"   same, over the {bad.mean()*100:.2f}% of px with run<0.5T: p50 {np.percentile(db,50):.3f} "
              f"p90 {np.percentile(db,90):.3f} p99 {np.percentile(db,99):.3f} max {db.max():.2f}", flush=True)
print("total %.1fs" % (time.time()-t0))
