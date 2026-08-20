import cv2, numpy as np, time
cv2.setNumThreads(16)
exec(open('/home/banou/dev/cadence/scratch/lens-truepixels/b_loo_blind.py').read().split("SIG=0.32")[0])
SIG=0.32
stack_clean=warp_into_mosaic(Y); stack_dirty=warp_into_mosaic(Ydirty)
nobs=(~np.isnan(stack_clean)).sum(0)
plate_clean=np.nanmedian(stack_clean,axis=0)
print("rig ready %.1fs"%(time.time()-t0))

# sanity: my rig's plate agreement vs probe C's 0.76 luma
mm=(nobs>=20)
d=np.abs(stack_clean[:, mm]-plate_clean[mm][None,:])
d=d[~np.isnan(d)]
print("RIG SANITY: clean plate agreement MAD p50=%.2f p90=%.2f luma (probe C measured 0.76/1.62 full res)"%(np.median(d),np.percentile(d,90)))
del d

def predict_frame(plate,f):
    M=np.float32([[1,0,off[f,0]+MX0],[0,1,off[f,1]+MY0]])
    return cv2.warpAffine(plate,M,(960,540),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=np.nan)

TAU=max(4*SIG,3.0)
TS=[10,25,40,55,70,85,100]
print()
print("=== LEAVE-ONE-OUT REPROJECTION (designs 1 T1, 2 T2, 3 'load-bearing', 4 #2) ===")
print("  frame |            CLEAN run            |            DIRTY run (occluder baked in)")
print("        |  n_bg    MAE   p99  | MAE inside blob 'always' | n_bg    MAE   p99  | MAE inside blob | blob px counted as BG")
for t in TS:
    row=[]
    for tag,stack in (("clean",stack_clean),("dirty",stack_dirty)):
        s=np.delete(stack,t,axis=0)
        pl=np.nanmedian(s,axis=0)
        pred=predict_frame(pl,t)
        frame=(Y if tag=="clean" else Ydirty)[t]
        r=np.abs(frame-pred)
        ok=np.isfinite(r)
        bg=ok&(r<TAU)
        # blob footprint in frame t coords
        mcx,mcy=blob_boxes["always"]
        fx=mcx+off[t,0]; fy=mcy+off[t,1]
        x0=int(round(fx-30)); y0=int(round(fy-30))
        bm=np.zeros((540,960),bool)
        if 0<=x0 and 0<=y0 and x0+60<=960 and y0+60<=540: bm[y0:y0+60,x0:x0+60]=True
        inb = bg&bm
        row.append((bg.sum(), np.mean(r[bg]), np.percentile(r[bg],99),
                    np.mean(r[inb]) if inb.sum()>0 else float('nan'),
                    inb.sum()/max(bm.sum(),1)))
    c,dd=row
    print("   f%03d | %6d %6.3f %5.2f |          %6.3f          | %6d %6.3f %5.2f |     %6.3f      |  %5.1f%%"
          %(t,c[0],c[1],c[2],c[3],dd[0],dd[1],dd[2],dd[3],100*dd[4]))

print()
print("=== IS THE AGGREGATE A VALUE THAT WAS EVER OBSERVED? (clean plate, market-pan) ===")
sel=np.where(nobs>=20)
ss=(sel[0][::11],sel[1][::11])
obs=stack_clean[:,ss[0],ss[1]]
val=plate_clean[ss]
# huber-style trimmed mean over inliers within 2.5 sigma of the median
dev=np.abs(obs-val[None,:])
w=(dev<2.5*max(SIG,1.0)).astype(np.float32); w[~np.isfinite(obs)]=0
mean=np.nansum(np.where(w>0,obs,0),axis=0)/np.maximum(w.sum(0),1)
near=np.nanmin(np.abs(obs-mean[None,:]),axis=0)
g=cv2.Sobel(plate_clean,cv2.CV_32F,1,0,ksize=3); gm=np.abs(g)[ss]
hi=gm>np.percentile(gm,90)
print("  |trimmed mean - NEAREST real observation| luma: p50 %.3f p90 %.3f p99 %.3f max %.2f"%(
    np.median(near),np.percentile(near,90),np.percentile(near,99),near.max()))
print("  same, restricted to top-decile gradient pixels:    p50 %.3f p90 %.3f p99 %.3f"%(
    np.median(near[hi]),np.percentile(near[hi],90),np.percentile(near[hi],99)))
print("  share of plate pixels whose aggregate is >1 grain sigma (%.2f) from every observation: %.4f"%(SIG,(near>SIG).mean()))
print("  share >1.0 luma from every observation: %.4f    >2.0 luma: %.4f"%((near>1.0).mean(),(near>2.0).mean()))
print("total %.1fs"%(time.time()-t0))
