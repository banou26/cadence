import os, numpy as np, cv2
cv2.setNumThreads(16)
SH="/home/banou/dev/cadence/work/shots"
def luma(p):
    b=cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return (0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2])[::4,::4]
def ncc(x,y):
    x=x-x.mean(); y=y-y.mean()
    return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-9))
for sh in ("market-pan","street-busy","long-pan","cart-parallax"):
    fs=sorted(os.listdir(f"{SH}/{sh}")); P=[luma(f"{SH}/{sh}/{f}") for f in fs]
    # normalized histogram distance is cut-sensitive and motion-tolerant
    hs=[cv2.calcHist([np.clip(p,0,255).astype(np.uint8)],[0],None,[64],[0,256]).ravel() for p in P]
    hs=[h/h.sum() for h in hs]
    d=[0.5*np.abs(hs[i+1]-hs[i]).sum() for i in range(len(P)-1)]
    d=np.array(d)
    top=np.argsort(d)[::-1][:5]
    print(f"{sh}: n={len(P)} hist-dist p50 {np.median(d):.4f} p90 {np.percentile(d,90):.4f} max {d.max():.4f}")
    print("   top5 pairs:", [(int(t), round(float(d[t]),4)) for t in sorted(top)])
    # ncc against frame 0 sampled
    print("   ncc(0,k):", [(k, round(ncc(P[0],P[k]),3)) for k in range(0,len(P),max(1,len(P)//8))])
