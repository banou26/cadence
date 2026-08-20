import os, numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
def luma(sh,i):
    b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]

def tile_sweep(A,B,tx,ty,ts,rng,ycen=None):
    """for one tile of A, find the integer dx in [-rng,rng] minimising mean|diff| against B.
       returns (best_cost, best_dx, second_best_cost_outside_+-3, cost_at_best) """
    a=A[ty:ty+ts,tx:tx+ts]
    costs={}
    for dx in range(-rng,rng+1):
        x0=tx+dx
        if x0<0 or x0+ts>B.shape[1]: continue
        b=B[ty:ty+ts,x0:x0+ts]
        costs[dx]=float(np.mean(np.abs(a-b)))
    if not costs: return None
    bd=min(costs,key=costs.get); bc=costs[bd]
    far={d:c for d,c in costs.items() if abs(d-bd)>3}
    sd=min(far,key=far.get) if far else None
    sc=far[sd] if far else np.nan
    return bc,bd,sc,sd

print("=== long-pan: per-tile plane discriminability, 8-frame baseline ===")
print("    tile 120px, sweep dx -200..+40, cost = mean|diff| (no resampling)")
for f0 in (20,60,100):
    A=luma("long-pan",f0); B=luma("long-pan",f0+8)
    ts=120; rows=[]
    for ty in range(60,1080-ts-60,ts):
        for tx in range(200,1920-ts-60,ts):
            r=tile_sweep(A,B,tx,ty,ts,rng=200)
            if r: rows.append((tx,ty)+r)
    bcs=np.array([r[2] for r in rows]); dxs=np.array([r[3] for r in rows]); scs=np.array([r[4] for r in rows])
    marg=(scs-bcs)/np.maximum(bcs,1e-6)
    print(f"  f{f0}: {len(rows)} tiles. best-dx histogram (px per 8 frames):")
    u,c=np.unique(dxs,return_counts=True)
    top=sorted(zip(c,u),reverse=True)[:8]
    print("      "+"  ".join(f"dx={int(d):+4d}:{int(n):2d}" for n,d in top))
    print(f"      margin (2nd-best minus best)/best:  frac<0.05: {np.mean(marg<0.05):.3f}   frac<0.15: {np.mean(marg<0.15):.3f}   median {np.median(marg):.3f}")
    print(f"      best cost (mean|diff| luma): p10 {np.percentile(bcs,10):.2f} p50 {np.percentile(bcs,50):.2f} p90 {np.percentile(bcs,90):.2f}")

print()
print("=== street-busy: is the sky a separate static plane? 8-frame baseline, band sweep ===")
for f0 in (20,50,80):
    A=luma("street-busy",f0); B=luma("street-busy",f0+8)
    for name,(y0,y1) in [("sky y0-120",(0,120)),("sky y120-260",(120,260)),("trees y300-480",(300,480)),("ground y700-900",(700,900))]:
        a=A[y0:y1,300:1500]
        costs={}
        for dx in range(-140,20):
            b=B[y0:y1,300+dx:1500+dx]
            costs[dx]=float(np.mean(np.abs(a-b)))
        bd=min(costs,key=costs.get)
        print(f"  f{f0} {name:16s} best dx {bd:+5d} cost {costs[bd]:6.3f} | cost@0 {costs[0]:6.3f} | cost@-92 {costs[-92]:6.3f} | ratio 0/best {costs[0]/costs[bd]:.3f}")
