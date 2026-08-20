import cv2, numpy as np
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots/%s/f%05d.png"
def luma(sh,i):
    im=cv2.imread(R%(sh,i),cv2.IMREAD_UNCHANGED).astype(np.float32)
    return (0.2126*im[...,2]+0.7152*im[...,1]+0.0722*im[...,0])/257.0
def hp(y): return y-cv2.GaussianBlur(y,(0,0),2.0)

print("=== HOW VISIBLE IS A WRONG DONOR? long-pan, 4 measured planes at 8-frame baseline ===")
GRAIN=1.41
SHIFTS=[18,43,73,183]   # px per 8 frames = 2.25/5.38/9.12/22.88 px/frame
for a in (60,90,120):
    b=a+8
    A=luma("long-pan",a); B=luma("long-pan",b)
    snr=np.sqrt(np.maximum(cv2.GaussianBlur(hp(A)**2,(0,0),8.0),0))/GRAIN
    res=[]
    for s in SHIFTS:
        r=np.full_like(A,np.nan)
        r[:,s:]=np.abs(A[:,s:]-B[:,:1920-s])
        res.append(cv2.GaussianBlur(np.nan_to_num(r),(0,0),3.0))
    res=np.stack(res)
    ok=np.isfinite(res).all(0); ok[:, :190]=False
    lo=ok&(snr<1.0); mid=ok&(snr>=1.0)&(snr<2.0); hi=ok&(snr>=3.0)
    best=res.min(0); worst=res.max(0); second=np.sort(res,axis=0)[1]
    for tag,m in (("SNR<1  (below grain)",lo),("1<=SNR<2",mid),("SNR>=3 (textured)",hi)):
        if m.sum()<5000: print("   f%03d %-20s n too small"%(a,tag)); continue
        pen=(second[m]-best[m]); penw=(worst[m]-best[m])
        print("   f%03d %-20s area %5.1f%% | best-plane residual %5.2f | penalty for 2nd-best plane %5.2f | for worst plane %5.2f luma"
              %(a,tag,100*m.mean(),np.median(best[m]),np.median(pen),np.median(penw)))
    print("   f%03d area with local hp sigma below 1x grain: %.3f  below 2x: %.3f"%(a,(snr<1).mean(),(snr<2).mean()))
