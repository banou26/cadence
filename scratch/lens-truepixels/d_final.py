import cv2, numpy as np, time
cv2.setNumThreads(16)
exec(open('/home/banou/dev/cadence/scratch/lens-truepixels/b_loo_blind.py').read().split("SIG=0.32")[0])
SIG=0.32
stack_clean=warp_into_mosaic(Y); stack_dirty=warp_into_mosaic(Ydirty)
nobs=(~np.isnan(stack_clean)).sum(0)
plate_clean=np.nanmedian(stack_clean,axis=0)
mm=(nobs>=20)
d=np.abs(stack_clean[:,mm]-plate_clean[mm][None,:]); d=d[np.isfinite(d)]
print("RIG SANITY: clean plate agreement MAD p50=%.2f p90=%.2f luma (probe C: 0.76/1.62 at full res)"%(np.median(d),np.percentile(d,90)))
del d

print()
print("=== DESIGN 1's OWN PROPOSED EXPOSURE: even-frame plate vs odd-frame plate ===")
pe=np.nanmedian(stack_dirty[0::2],axis=0); po=np.nanmedian(stack_dirty[1::2],axis=0)
diff=np.abs(pe-po)
for name,_,cov in BLOBS:
    m=blob_mask(name)&(nobs>=8)
    print("  blob %-8s (cover %.2f): |even-odd| p50 %.2f p90 %.2f | share >3sigma(%.2f): %.3f | TRUE plate error p50 %.2f"%(
        name,cov,np.nanmedian(diff[m]),np.nanpercentile(diff[m],90),3*SIG,
        np.nanmean(diff[m]>3*SIG), np.nanmedian(np.abs(np.nanmedian(stack_dirty,axis=0)[m]-plate_clean[m]))))
bgm=(nobs>=8)&~blob_mask("always")&~blob_mask("occ60")&~blob_mask("occ45")
print("  unmodified mosaic baseline:      |even-odd| p50 %.2f p90 %.2f | share >3sigma: %.3f"%(
    np.nanmedian(diff[bgm]),np.nanpercentile(diff[bgm],90),np.nanmean(diff[bgm]>3*SIG)))

print()
print("=== FABRICATED VALUE AUDIT: aggregate vs nearest real observation ===")
sel=np.where(nobs>=20); ss=(sel[0][::11],sel[1][::11])
obs=stack_clean[:,ss[0],ss[1]]; med=plate_clean[ss]
w=(np.abs(obs-med[None,:])<2.5).astype(np.float32); w[~np.isfinite(obs)]=0
nin=w.sum(0)
mean=np.nansum(np.where(w>0,obs,0),axis=0)/np.maximum(nin,1)
print("  pixels where the 2.5-luma inlier set is EMPTY (aggregator emits a default): %d of %d (%.4f)"%(
    (nin==0).sum(),len(nin),(nin==0).mean()))
ok=nin>0
near=np.nanmin(np.abs(obs[:,ok]-mean[ok][None,:]),axis=0)
gm=np.nan_to_num(np.abs(cv2.Sobel(np.nan_to_num(plate_clean),cv2.CV_32F,1,0,ksize=3)))[ss][ok]
hi=gm>np.percentile(gm,90)
print("  |trimmed mean - nearest observation| luma: p50 %.3f p90 %.3f p99 %.3f max %.2f"%(
    np.median(near),np.percentile(near,90),np.percentile(near,99),near.max()))
print("  top-decile gradient pixels:                p50 %.3f p90 %.3f p99 %.3f"%(
    np.median(near[hi]),np.percentile(near[hi],90),np.percentile(near[hi],99)))
print("  share farther than 1 grain sigma (%.2f) from EVERY observation: %.4f  | >1.0 luma: %.4f"%(
    SIG,(near>SIG).mean(),(near>1.0).mean()))
