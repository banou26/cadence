import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
def luma(sh,i):
    b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]

print("=== cart-parallax: does an 8-frame-baseline plane sweep find the static (dx=0) background? ===")
for f0 in (10,40,75,95):
    A=luma("cart-parallax",f0); B=luma("cart-parallax",f0+8)
    gx=np.abs(cv2.Sobel(A,cv2.CV_32F,1,0,3)); tex=gx>6.0
    tot=int(tex[100:-100,220:-220].sum())
    claimed={}
    for dx in range(-60,61):
        d=np.abs(A[100:-100,220:-220]-B[100:-100,220+dx:-220+dx])
        d=cv2.blur(d,(5,5))
        ok=(d<8.0)&tex[100:-100,220:-220]
        claimed[dx]=int(ok.sum())
    top=sorted(claimed.items(),key=lambda kv:-kv[1])[:5]
    print(f"  f{f0}->f{f0+8}: textured px {tot}.  top shifts: "+
          "  ".join(f"dx={d:+3d}:{c/tot:.3f}" for d,c in top))
print()
print("=== cart-parallax: how much background does the cart actually reveal? ===")
print("  per-pixel: is the value at f95 also present at some frame before f40 (within 5 luma)?")
n=105
S=np.empty((n,540,960),np.float32)
for i in range(n): S[i]=cv2.resize(luma("cart-parallax",i),(960,540),interpolation=cv2.INTER_AREA)
late=S[95]; early=S[:40]
match_early=(np.abs(early-late[None])<5.0).any(axis=0)
print(f"   share of f95 pixels whose value appears in some frame < f40: {match_early.mean():.3f}")
first=S[5]; latem=S[65:]
match_late=(np.abs(latem-first[None])<5.0).any(axis=0)
print(f"   share of f5  pixels whose value appears in some frame > f65: {match_late.mean():.3f}")
d=np.abs(S-S[95][None]).mean(axis=(1,2))
print("   mean |f_i - f95|:", " ".join(f"f{i}:{d[i]:.0f}" for i in range(0,n,15)))
