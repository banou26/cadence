#!/usr/bin/env python3
"""Decisive check for street-busy: sweep a pure x shift and see which shift explains
which part of the frame. No fitting, no RANSAC, just photometry."""
import sys, cv2, numpy as np
sys.path.insert(0, '/home/banou/dev/cadence/probes')
import probe_motion as P

shot = sys.argv[1] if len(sys.argv) > 1 else 'street-busy'
pairs = [(0,1),(1,2),(2,3),(3,4),(0,2),(0,3)]
OUT='/home/banou/dev/cadence/work/probe_motion'
for (i,j) in pairs:
    a=P.load_grey(shot,i); b=P.load_grey(shot,j)
    h,w=a.shape
    xs=np.arange(-1.0,40.01,0.25)
    mae=[];frac=[]
    for dx in xs:
        M=np.float32([[1,0,dx],[0,1,0]])
        wb=cv2.warpAffine(b,M,(w,h),flags=cv2.INTER_CUBIC)
        x0=int(max(0,np.ceil(dx)))+8; x1=w-8
        d=np.abs(a[8:h-8,x0:x1]-wb[8:h-8,x0:x1])
        mae.append(float(d.mean())); frac.append(float((d<2.0).mean()))
    mae=np.array(mae);frac=np.array(frac)
    # local minima of mae
    loc=[k for k in range(1,len(xs)-1) if mae[k]<=mae[k-1] and mae[k]<mae[k+1]]
    loc.sort(key=lambda k:mae[k])
    print('%s pair (%d,%d)'%(shot,i,j))
    print('   best shifts by MAE: '+', '.join('dx=%.2f mae=%.2f explained=%.3f'%(xs[k],mae[k],frac[k]) for k in loc[:4]))
    print('   by explained area:  '+', '.join('dx=%.2f explained=%.3f'%(xs[k],frac[k]) for k in np.argsort(-frac)[:3]))
    if (i,j)==(1,2):
        # where does each candidate win
        best=[]
        for dx in [0.0, xs[loc[0]] if abs(xs[loc[0]])>1 else 11.5]:
            M=np.float32([[1,0,dx],[0,1,0]])
            wb=cv2.warpAffine(b,M,(w,h),flags=cv2.INTER_CUBIC)
            best.append(cv2.blur(np.abs(a-wb),(9,9)))
        win=(best[0]<best[1])
        vis=np.zeros((h,w,3),np.uint8)
        vis[...,2]=np.where(win,200,0)      # red  = shift 0 wins
        vis[...,1]=np.where(~win,200,0)     # green= the other shift wins
        g=np.clip(a,0,255).astype(np.uint8)
        vis=cv2.addWeighted(vis,0.55,cv2.cvtColor(g,cv2.COLOR_GRAY2BGR),0.45,0)
        cv2.imwrite(OUT+'/%s_who_wins_1_2.png'%shot,vis)
        print('   area where shift 0 wins: %.3f   where the other wins: %.3f'%(win.mean(),(~win).mean()))
        # column profile of the winner
        colf=win.mean(axis=0)
        print('   shift-0 win fraction by column, 16 bands: %s'%np.round([colf[k*120:(k+1)*120].mean() for k in range(16)],2).tolist())
