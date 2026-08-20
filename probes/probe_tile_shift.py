#!/usr/bin/env python3
"""Per tile best x shift. Shows how many motion layers a pair really has and how much
area each covers. Pure photometry, no fitting."""
import sys, cv2, numpy as np
sys.path.insert(0,'/home/banou/dev/cadence/probes')
import probe_motion as P
shot=sys.argv[1]; pairs=eval(sys.argv[2])
TS=120
for (i,j) in pairs:
    a=P.load_grey(shot,i); b=P.load_grey(shot,j); h,w=a.shape
    xs=np.arange(-4,40.01,0.5)
    stack=np.empty((len(xs),h,w),np.float32)
    for n,dx in enumerate(xs):
        M=np.float32([[1,0,dx],[0,1,0]])
        stack[n]=cv2.blur(np.abs(a-cv2.warpAffine(b,M,(w,h),flags=cv2.INTER_CUBIC)),(15,15))
    ny,nx=h//TS,w//TS
    best=np.zeros((ny,nx)); qual=np.zeros((ny,nx)); tex=np.zeros((ny,nx))
    for ty in range(ny):
        for tx in range(nx):
            sl=stack[:, ty*TS:(ty+1)*TS, 40:w-40][:, :, max(0,tx*TS-40):max(0,(tx+1)*TS-40)]
            if sl.shape[2]<20: best[ty,tx]=np.nan; continue
            c=sl.mean(axis=(1,2))
            k=int(np.argmin(c)); best[ty,tx]=xs[k]
            qual[ty,tx]=float(c.max()-c.min())
            tex[ty,tx]=float(a[ty*TS:(ty+1)*TS, tx*TS:(tx+1)*TS].std())
    print('%s pair (%d,%d)  per tile best dx (rows top to bottom):'%(shot,i,j))
    for ty in range(ny):
        print('   '+' '.join('%6s'%('flat' if qual[ty,tx]<1.0 else '%.1f'%best[ty,tx]) for tx in range(nx)))
    v=best[qual>=1.0]
    if v.size:
        u,c=np.unique(np.round(v*2)/2,return_counts=True)
        o=np.argsort(-c)[:5]
        print('   textured tiles %d/%d, modes: %s'%(v.size,best.size,
              ', '.join('dx=%.1f x%d'%(u[k],c[k]) for k in o)))
