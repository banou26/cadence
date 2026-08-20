import cv2, numpy as np
cv2.setNumThreads(16)
exec(open('/home/banou/dev/cadence/scratch/lens-truepixels/b_loo_blind.py').read().split("SIG=0.32")[0])
stack=warp_into_mosaic(Y)
nobs=(~np.isnan(stack)).sum(0)
plate=np.nanmedian(stack,axis=0)
# region of the two standing armoured figures (fraction of mosaic from the viewed crop)
x0,x1,y0,y1 = 1022,1105,335,510
sub=stack[:,y0:y1,x0:x1]
n=nobs[y0:y1,x0:x1]; p=plate[y0:y1,x0:x1]
dev=np.abs(sub-p[None]); dev=np.where(np.isfinite(dev),dev,np.nan)
mad=np.nanmedian(dev,axis=0)
print("CHARACTER REGION x[%d:%d] y[%d:%d] of a %dx%d mosaic"%(x0,x1,y0,y1,MW,MH))
print("  observations per pixel: p50 %.0f  min %d"%(np.median(n),n.min()))
print("  sample MAD from the plate: p50 %.2f  p90 %.2f luma   (whole-mosaic baseline below)"%(np.nanmedian(mad),np.nanpercentile(mad,90)))
mm=nobs>=20
devA=np.abs(stack[:,mm]-plate[mm][None,:])
madA=np.nanmedian(np.where(np.isfinite(devA),devA,np.nan),axis=0)
print("  whole-mosaic sample MAD: p50 %.2f p90 %.2f luma"%(np.nanmedian(madA),np.nanpercentile(madA,90)))
tau=max(4*0.32,3.0)
print("  share of this region's samples flagged as outliers at tau=%.1f: %.4f  (mosaic baseline %.4f)"%(
    tau, np.nansum(dev>tau)/np.isfinite(dev).sum(), np.nansum(devA>tau)/np.isfinite(devA).sum()))
mont=[cv2.normalize(np.nan_to_num(p),None,0,255,cv2.NORM_MINMAX)]
for f in (12,45,78,110):
    if np.isfinite(stack[f,y0:y1,x0:x1]).mean()>0.9:
        mont.append(cv2.normalize(np.nan_to_num(stack[f,y0:y1,x0:x1]),None,0,255,cv2.NORM_MINMAX))
        print("  frame %3d covers this region: yes"%f)
m=np.hstack(mont).astype(np.uint8)
m=cv2.resize(m,(m.shape[1]*2,m.shape[0]*2),interpolation=cv2.INTER_NEAREST)
cv2.imwrite('/home/banou/dev/cadence/scratch/lens-truepixels/char_montage.png',m)
print("  montage: plate | individual warped frames")

print()
print("=== DOES A PER-PIXEL QUALITY GATE SAVE THE BAKED-IN CHARACTER? ===")
madf=mad[np.isfinite(mad)]
for th in (2.0,4.0,6.0,10.0):
    print("  share of character-region pixels with sample MAD < %4.1f luma (would read as CLEAN background): %.3f"%(th,(madf<th).mean()))
print("  same thresholds on the unmodified mosaic: " + " ".join("<%.0f:%.3f"%(t,(madA[np.isfinite(madA)]<t).mean()) for t in (2.0,4.0,6.0,10.0)))
# the torso: interior pixels away from the animating head
sub2=mad[60:160, 10:70]; s2=sub2[np.isfinite(sub2)]
print("  torso/legs sub-box only: MAD p50 %.2f p90 %.2f | share <4 luma %.3f"%(np.median(s2),np.percentile(s2,90),(s2<4).mean()))
