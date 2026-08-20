import cv2, numpy as np
cv2.setNumThreads(16)
R = "/home/banou/dev/cadence/work/shots/%s/f%05d.png"
def luma(sh,i):
    im = cv2.imread(R%(sh,i), cv2.IMREAD_UNCHANGED)
    im = im.astype(np.float32)
    return (0.2126*im[...,2] + 0.7152*im[...,1] + 0.0722*im[...,0]) / 257.0
def hp(y): return y - cv2.GaussianBlur(y,(0,0),2.0)

print("=== A1. cart-parallax adjacent phase correlation, all pairs (design 3's claim) ===")
prev = luma("cart-parallax",0); win = cv2.createHanningWindow((1920,1080), cv2.CV_64F)
tot=np.zeros(2); rows=[]
for i in range(1,105):
    cur = luma("cart-parallax",i)
    (dx,dy),resp = cv2.phaseCorrelate(prev.astype(np.float64), cur.astype(np.float64), win)
    tot += (dx,dy); rows.append((i,dx,dy,resp)); prev=cur
print("  net chained: dx=%.2f dy=%.2f" % (tot[0],tot[1]))
big=[r for r in rows if abs(r[1])>1 or abs(r[2])>1]
print("  pairs with |d|>1px: %d" % len(big))
for r in big[:20]: print("    pair %3d dx=%8.3f dy=%8.3f resp=%.4f" % r)
lo=[r for r in rows if r[3]<0.2]
print("  pairs with response<0.2: %d  (their summed dx=%.2f dy=%.2f)"%(len(lo),sum(r[1] for r in lo),sum(r[2] for r in lo)))

print()
print("=== A2. GROUND TRUTH: integer high-pass NCC shift sweep, no fitting, f35 vs f55 ===")
def sweep(sh,a,b,rng=70,step=1,mask_grad=True):
    A=hp(luma(sh,a)); B=hp(luma(sh,b))
    g=cv2.Sobel(luma(sh,a),cv2.CV_32F,1,0,ksize=3)
    gm=np.abs(g)+np.abs(cv2.Sobel(luma(sh,a),cv2.CV_32F,0,1,ksize=3))
    m=(gm>6) if mask_grad else np.ones_like(gm,bool)
    best=[]
    P=rng
    for dy in range(-40,41,step*4):
        for dx in range(-P,P+1,step):
            ax0,ax1 = max(0,-dx), min(1920,1920-dx)
            ay0,ay1 = max(0,-dy), min(1080,1080-dy)
            a_=A[ay0:ay1, ax0:ax1]; b_=B[ay0+dy:ay1+dy, ax0+dx:ax1+dx]
            mm=m[ay0:ay1, ax0:ax1]
            if mm.sum()<10000: continue
            av=a_[mm]; bv=b_[mm]
            av=av-av.mean(); bv=bv-bv.mean()
            r=float((av*bv).sum()/(np.sqrt((av*av).sum()*(bv*bv).sum())+1e-9))
            best.append((r,dx,dy))
    best.sort(reverse=True)
    return best
for (a,b) in [(35,55),(30,60),(0,26),(0,52),(20,40),(45,65)]:
    bst=sweep("cart-parallax",a,b)
    print("  f%03d->f%03d  best r=%.3f at (dx=%d,dy=%d) | r at (0,0)=%.3f | 2nd distinct %.3f at (%d,%d)"
          %(a,b,bst[0][0],bst[0][1],bst[0][2],
            [r for r,dx,dy in bst if dx==0 and dy==0][0],
            bst[1][0],bst[1][1],bst[1][2]))
