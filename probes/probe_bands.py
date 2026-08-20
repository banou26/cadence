#!/usr/bin/env python3
"""Band wise shift sweep plus high pass correlation, to separate 'a second moving layer'
from 'a screen static grain overlay'."""
import sys, cv2, numpy as np
sys.path.insert(0,'/home/banou/dev/cadence/probes')
import probe_motion as P
def hp(g): return g-cv2.GaussianBlur(g,(0,0),1.2)
def ncc(x,y):
    x=x-x.mean(); y=y-y.mean(); d=float(np.sqrt((x*x).sum()*(y*y).sum()))
    return float((x*y).sum()/d) if d>0 else float('nan')
shot=sys.argv[1]; pairs=eval(sys.argv[2]); cand=eval(sys.argv[3])
bands=[(0,120,'sky/top'),(120,360,'upper'),(360,600,'middle'),(600,840,'lower'),(840,1080,'bottom')]
for (i,j) in pairs:
    a=P.load_grey(shot,i); b=P.load_grey(shot,j); h,w=a.shape
    ha=hp(a)
    print('%s pair (%d,%d)'%(shot,i,j))
    for (y0,y1,nm) in bands:
        xs=np.arange(-2,30.01,0.5); cost=[]
        for dx in xs:
            M=np.float32([[1,0,dx*(j-i)/max(1,(j-i))],[0,1,0]])
            M=np.float32([[1,0,dx],[0,1,0]])
            wb=cv2.warpAffine(b,M,(w,h),flags=cv2.INTER_CUBIC)
            cost.append(float(np.abs(a-wb)[y0:y1,60:w-60].mean()))
        cost=np.array(xs*0+cost)
        k=int(np.argmin(cost))
        cc=[]
        for dx in cand:
            M=np.float32([[1,0,dx],[0,1,0]])
            hbw=cv2.warpAffine(hp(b),M,(w,h),flags=cv2.INTER_CUBIC)
            cc.append(ncc(ha[y0:y1,60:w-60],hbw[y0:y1,60:w-60]))
        print('   %-9s best dx %6.2f  mae %6.3f  contrast %6.3f | hp corr %s | band std %.2f'
              %(nm,xs[k],cost[k],cost.max()-cost.min(),
                ' '.join('dx=%.1f:%5.2f'%(d,c) for d,c in zip(cand,cc)),
                float(a[y0:y1,60:w-60].std())))
