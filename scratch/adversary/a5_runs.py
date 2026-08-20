import os, numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
def luma(sh,i):
    b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]

# cart-parallax: static camera, so mosaic == 1 frame. Per pixel temporal structure, half res.
n=105
S=np.empty((n,540,960),np.float32)
for i in range(n):
    S[i]=cv2.resize(luma("cart-parallax",i),(960,540),interpolation=cv2.INTER_AREA)
print("stack",S.shape)

srt=np.sort(S,axis=0)
# largest temporal cluster: widest window of h samples whose range <= tol, найдем max h with range<=tol
tol=4.0
best_h=np.zeros((540,960),np.int32)
for h in range(4,n+1,3):
    rng=srt[h-1:,:,:]-srt[:n-h+1,:,:]
    ok=(rng.min(axis=0)<=tol)
    best_h[ok]=h
frac=best_h/float(n)
print(f"cart-parallax: per-pixel largest temporal cluster within {tol} luma, as a share of the 105 frames")
for q in (5,10,25,50,75,90):
    print(f"   p{q:2d}: {np.percentile(frac,q):.3f}")
print(f"   share of pixels whose largest cluster is under 50% of frames: {np.mean(frac<0.50):.3f}")
print(f"   share under 25%: {np.mean(frac<0.25):.3f}      share under 10%: {np.mean(frac<0.10):.3f}")
print(f"   share of pixels with NO cluster of 10+ frames within {tol} luma: {np.mean(best_h<10):.3f}")
print(f"   share with no cluster of 19+ (probe_grain's N for sub-quantum noise): {np.mean(best_h<19):.3f}")

med=np.median(S,axis=0)
big=np.abs(S-med[None])>12.0
occ=big.mean(axis=0)
print(f"   median-referenced 'occluded in >50% of frames': {np.mean(occ>0.5):.3f}  (this metric is the broken one)")

# how much of frame 0 is recoverable later: per pixel, does any later frame differ from f0 by >12 then return?
d0=np.abs(S-S[0][None]).mean(axis=(1,2))
print("   mean |f_i - f_0| over the shot:", " ".join(f"{d0[i]:.1f}" for i in range(0,n,10)))
np.save("/home/banou/dev/cadence/scratch/adversary/cart_besth.npy",best_h)
cv2.imwrite("/home/banou/dev/cadence/scratch/adversary/cart_cluster.png",(np.clip(frac,0,1)*255).astype(np.uint8))
cv2.imwrite("/home/banou/dev/cadence/scratch/adversary/cart_median.png",np.clip(med,0,255).astype(np.uint8))
