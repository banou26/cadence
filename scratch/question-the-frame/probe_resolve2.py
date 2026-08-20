import cv2, numpy as np
cv2.setNumThreads(16)
R = "/home/banou/dev/cadence/work/shots/%s/f%05d.png"
def luma(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)
    return (0.2126*im[...,2] + 0.7152*im[...,1] + 0.0722*im[...,0]) / 257.0
def hp(y): return y - cv2.GaussianBlur(y,(0,0),2.0)
def ncc(a,b):
    a=a-a.mean(); b=b-b.mean()
    return float((a*b).sum()/(np.sqrt((a*a).sum())*np.sqrt((b*b).sum())+1e-9))

print("=== A2. cart-parallax scale sweep (dolly test), central 1200x700 window ===")
A=luma(R%("cart-parallax",0)); ha=hp(A)
for k in (16,32,48,64,104):
    B=luma(R%("cart-parallax",k)); hb=hp(B)
    cy,cx=540,960; H,W=350,600
    ref=ha[cy-H:cy+H, cx-W:cx+W]
    best=[]
    for s in np.arange(0.94,1.061,0.01):
        M=cv2.getRotationMatrix2D((cx,cy),0.0,float(s))
        warped=cv2.warpAffine(hb,M,(1920,1080),flags=cv2.INTER_CUBIC)
        best.append((ncc(ref,warped[cy-H:cy+H, cx-W:cx+W]),round(float(s),3)))
    best.sort(reverse=True)
    print("  0->%3d best scale %.3f r=%.3f | s=1.000 r=%.3f | worst %.3f r=%.3f"
          %(k,best[0][1],best[0][0],[r for r,s in best if s==1.0][0],best[-1][1],best[-1][0]))

print()
print("=== B2. how much frame area carries structure above grain? ===")
grain={"market-pan":0.32,"street-busy":0.90,"long-pan":1.41,"cart-parallax":0.55}
for sh,n in (("market-pan",117),("street-busy",100),("long-pan",169),("cart-parallax",105)):
    fr=[10,n//2,n-10]; acc=[]
    for f in fr:
        h=hp(luma(R%(sh,f)))
        loc=cv2.GaussianBlur(h*h,(0,0),8.0)
        sig=np.sqrt(np.maximum(loc,0))
        g=grain[sh]
        acc.append([float((sig<g).mean()),float((sig<2*g).mean()),float((sig<3*g).mean()),float(np.median(sig))])
    a=np.mean(acc,axis=0)
    print("  %-14s grain=%.2f  area with local hp sigma < 1x grain %.3f | <2x %.3f | <3x %.3f | median hp sigma %.2f"
          %(sh,grain[sh],a[0],a[1],a[2],a[3]))
