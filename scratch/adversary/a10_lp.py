import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots/long-pan"
def luma(i):
    b=cv2.imread(f"{R}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
f0=60; A=luma(f0);B=luma(f0+8)
ts=120; rows=[]
for ty in range(60,1080-ts-60,ts):
    for tx in range(200,1920-ts-60,ts):
        a=A[ty:ty+ts,tx:tx+ts]
        c={}
        for dx in range(-200,41):
            x0=tx+dx
            if x0<0 or x0+ts>1920: continue
            c[dx]=float(np.mean(np.abs(a-B[ty:ty+ts,x0:x0+ts])))
        bd=min(c,key=c.get)
        far={d:v for d,v in c.items() if abs(d-bd)>3}
        sd=min(far,key=far.get)
        h=a-cv2.GaussianBlur(a,(0,0),2.0)
        rows.append((tx,ty,bd,c[bd],far[sd],float(a.mean()),float(h.std())))
import collections
g=collections.defaultdict(list)
for r in rows:
    lab=min([-18,-43,-73,-183],key=lambda p:abs(r[2]-p)) if min(abs(r[2]-p) for p in [-18,-43,-73,-183])<=6 else None
    g[lab].append(r)
print("long-pan f60->f68: per-tile plane assignment (120px tiles)")
for lab in [-18,-43,-73,-183,None]:
    rs=g.get(lab,[])
    if not rs: continue
    nm=f"{lab/8.0:+.2f} px/frame" if lab else "unassigned"
    lu=np.mean([r[5] for r in rs]); hp=np.mean([r[6] for r in rs])
    marg=np.mean([(r[4]-r[3])/max(r[3],1e-6) for r in rs])
    xs=sorted(set(r[0] for r in rs))
    print(f"  {nm:16s} n={len(rs):2d}  mean luma {lu:5.1f}  mean local hp sigma {hp:5.2f}  mean margin {marg:.3f}  x range {min(xs)}..{max(xs)}")
print()
print("long-pan: share of frame area darker than luma 16 by column band, f60")
for x0 in range(0,1920,240):
    print(f"   x {x0:4d}-{x0+240:4d}: dark share {np.mean(A[:,x0:x0+240]<16):.3f}   hp sigma {float((A[:,x0:x0+240]-cv2.GaussianBlur(A[:,x0:x0+240],(0,0),2.0)).std()):.2f}")
