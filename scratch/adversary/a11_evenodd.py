import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots/cart-parallax"
def luma(i):
    b=cv2.imread(f"{R}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
n=105
S=np.empty((n,540,960),np.float32)
for i in range(n): S[i]=cv2.resize(luma(i),(960,540),interpolation=cv2.INTER_AREA)
ev=np.median(S[0::2],axis=0); od=np.median(S[1::2],axis=0)
d=np.abs(ev-od)
print("Design 1's named exposure for its own worst failure mode: even/odd split-half plates.")
print(f"  cart-parallax, |even-plate - odd-plate| over the whole frame:")
print(f"     mean {d.mean():.3f}  p50 {np.median(d):.3f}  p90 {np.percentile(d,90):.3f}  p99 {np.percentile(d,99):.3f} luma")
print(f"     share of area above 3*sigma_frame (3*1.24 = 3.72 luma): {np.mean(d>3.72):.4f}")
# restrict to the region where the median demonstrably baked a character in:
# use the region of the standing/held characters, right third and centre
box=(slice(60,470),slice(480,940))
print(f"  restricted to the character region y60-470 x480-940 (the baked-in cloaked figure and armoured man):")
print(f"     mean {d[box].mean():.3f}  p90 {np.percentile(d[box],90):.3f}  share above 3.72 luma: {np.mean(d[box]>3.72):.4f}")
cv2.imwrite("/home/banou/dev/cadence/scratch/adversary/cart_evenodd_diff.png",np.clip(d*12,0,255).astype(np.uint8))

print()
print("Design 2's S5 initialization, verbatim: per-pixel median over samples spaced >=10 frames.")
idx=list(range(0,n,10))
init=np.median(S[idx],axis=0)
print(f"  spacing-10 init vs full median: mean |diff| {np.abs(init-np.median(S,axis=0)).mean():.3f} luma  (same plate)")
r=np.abs(S[idx]-init[None]).mean(axis=0)
print(f"  one E step against that init: mean residual over the frame {r.mean():.3f} luma")
print(f"     residual inside the character region: {r[box].mean():.3f} luma; share of that region under 4 luma: {np.mean(r[box]<4.0):.3f}")
print("     (a residual at the grain floor over a baked-in character is the stable wrong fixed point)")
