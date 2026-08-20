import os, numpy as np, cv2
cv2.setNumThreads(16)
SH="/home/banou/dev/cadence/work/shots/cart-parallax"
def luma(i):
    b=cv2.imread(f"{SH}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]

def hp(a):
    return a-cv2.GaussianBlur(a,(0,0),2.0)

def ncc_sweep(A,B,rng=60,step=1,border=140):
    """integer shift NCC of the high pass over textured pixels, no resampling"""
    ha,hb=hp(A),hp(B)
    g=cv2.GaussianBlur(np.abs(cv2.Sobel(A,cv2.CV_32F,1,0,3))+np.abs(cv2.Sobel(A,cv2.CV_32F,0,1,3)),(0,0),3)
    m=g>np.percentile(g,70)
    best=[]
    H,W=A.shape
    for dy in range(-rng,rng+1,step):
        for dx in range(-rng,rng+1,step):
            a=ha[border:H-border,border:W-border]
            mm=m[border:H-border,border:W-border]
            b=hb[border+dy:H-border+dy,border+dx:W-border+dx]
            av=a[mm]; bv=b[mm]
            av=av-av.mean(); bv=bv-bv.mean()
            d=np.sqrt((av*av).sum()*(bv*bv).sum())
            r=float((av*bv).sum()/d) if d>0 else 0.0
            best.append((r,dx,dy))
    best.sort(reverse=True)
    return best

print("=== cart-parallax: does the camera reframe by ~49 px around pairs 40-50? ===")
for (i,j) in [(39,51),(35,55),(0,104),(0,39),(51,104),(30,60)]:
    A,B=luma(i),luma(j)
    b=ncc_sweep(A,B,rng=60,step=2)
    print(f"  f{i:03d} vs f{j:03d}: peak r={b[0][0]:.4f} at (dx,dy)=({b[0][1]},{b[0][2]})   r at (0,0)={[x[0] for x in b if x[1]==0 and x[2]==0][0]:.4f}")

print()
print("=== per-pair phase correlation response vs the dx it reports (cart-parallax) ===")
P=[luma(i) for i in range(105)]
H,W=P[0].shape; win=cv2.createHanningWindow((W,H),cv2.CV_32F)
cum=np.zeros(2); rows=[]
for i in range(104):
    (dx,dy),resp=cv2.phaseCorrelate(P[i],P[i+1],win)
    cum+=(dx,dy); rows.append((i,dx,dy,resp))
big=[r for r in rows if abs(r[1])>1.0 or abs(r[2])>1.0]
print(f"  pairs with |dx|>1 or |dy|>1: {len(big)}")
for r in big: print(f"    pair {r[0]:3d} dx {r[1]:+8.3f} dy {r[2]:+8.3f} resp {r[3]:.4f}")
small=[r for r in rows if abs(r[1])<=1.0 and abs(r[2])<=1.0]
print(f"  mean resp on the {len(small)} quiet pairs: {np.mean([r[3] for r in small]):.4f}")
print(f"  mean resp on the {len(big)} loud pairs:  {np.mean([r[3] for r in big]):.4f}")
print(f"  naive cumulative sum: dx {sum(r[1] for r in rows):+.2f}  dy {sum(r[2] for r in rows):+.2f}")
print(f"  sum over quiet pairs only: dx {sum(r[1] for r in small):+.2f}  dy {sum(r[2] for r in small):+.2f}")
