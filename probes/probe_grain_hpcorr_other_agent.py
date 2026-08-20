#!/usr/bin/env python3
"""Is the film grain independent per frame, or a static screen space overlay?
Correlate the high pass of two frames at zero shift and at the true background shift."""
import sys, cv2, numpy as np
sys.path.insert(0,'/home/banou/dev/cadence/probes')
import probe_motion as P

def hp(g):  return g - cv2.GaussianBlur(g,(0,0),1.2)

def corr(x,y):
    x=x-x.mean(); y=y-y.mean()
    d=float(np.sqrt((x*x).sum()*(y*y).sum()))
    return float((x*y).sum()/d) if d>0 else float('nan')

for shot,i,j,shift in [('market-pan',0,1,None),('street-busy',0,1,None),('street-busy',1,2,None),
                       ('long-pan',0,1,None),('cart-parallax',7,8,None)]:
    a=P.load_grey(shot,i); b=P.load_grey(shot,j); h,w=a.shape
    f=P.robust_pair(P.as8(a),P.as8(b)); t=f['models']['translation'][:2,2]
    ha,hb=hp(a),hp(b)
    lo=cv2.GaussianBlur(a,(0,0),3.0)
    loc_std=cv2.GaussianBlur(lo*lo,(0,0),6.0)-cv2.GaussianBlur(lo,(0,0),6.0)**2
    loc_std=np.sqrt(np.maximum(loc_std,0))
    flat=(loc_std<0.6)
    flat[:60]=False; flat[-60:]=False; flat[:,:60]=False; flat[:,-60:]=False
    M=np.float32([[1,0,t[0]],[0,1,t[1]]])
    hb_al=cv2.warpAffine(hb,M,(w,h),flags=cv2.INTER_CUBIC)
    ok=flat&(cv2.warpAffine(np.ones_like(b),M,(w,h),flags=cv2.INTER_NEAREST)>0.5)
    print('%-14s pair(%d,%d) fitted t=(%.2f,%.2f) flat area %.3f'%(shot,i,j,t[0],t[1],flat.mean()))
    print('     high pass corr  at zero shift %.3f | aligned to fitted t %.3f'
          %(corr(ha[flat],hb[flat]), corr(ha[ok],hb_al[ok])))
    print('     high pass std   a %.3f b %.3f | MAE flat zero %.3f aligned %.3f'
          %(ha[flat].std(),hb[flat].std(),
            float(np.abs(ha-hb)[flat].mean()), float(np.abs(ha-hb_al)[ok].mean())))
