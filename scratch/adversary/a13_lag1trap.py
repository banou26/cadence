import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
def luma(sh,i):
    b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
def hp(a): return a-cv2.GaussianBlur(a,(0,0),2.0)
print("Does a lag-1 zero-shift high-pass correlation report 'static' for ANY textureless region?")
print("If yes, every per-pair static-layer vote in this footage is contaminated by the rho1=0.71-0.79 grain.")
tests=[("street-busy","sky y0-120",20,(0,120)),("street-busy","sky y0-120",50,(0,120)),
       ("long-pan","darkest band y0-200",60,(0,200)),("long-pan","darkest band y0-200",100,(0,200)),
       ("market-pan","textured y400-600",50,(400,600))]
for sh,nm,f0,(y0,y1) in tests:
    lsig=float(hp(luma(sh,f0))[y0:y1,300:1500].std())
    row=[]
    for k in (1,2,4,8,12):
        A=hp(luma(sh,f0)); B=hp(luma(sh,f0+k))
        a=A[y0:y1,300:1500]; a=a-a.mean()
        b=B[y0:y1,300:1500]; b=b-b.mean()
        d=np.sqrt((a*a).sum()*(b*b).sum())
        row.append(float((a*b).sum()/d) if d>0 else 0.0)
    print(f"  {sh:13s} {nm:20s} f{f0:3d}  hp sigma {lsig:5.2f}  r at ZERO SHIFT by lag: "
          + "  ".join(f"k={k}:{v:6.3f}" for k,v in zip((1,2,4,8,12),row)))
