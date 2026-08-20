import cv2, numpy as np
cv2.setNumThreads(16)
def luma(p):
    b=cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)
    return (0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2])/257.0
def hp(a): return a-cv2.blur(a,(21,21))
def ncc_shift(A,B,dx,dy):
    H,W=A.shape
    x0,x1=max(0,dx),min(W,W+dx); y0,y1=max(0,dy),min(H,H+dy)
    a=A[y0:y1,x0:x1]; b=B[y0-dy:y1-dy,x0-dx:x1-dx]
    if a.size<50000: return 0.0
    return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9))
shots={'market-pan':117,'street-busy':100,'long-pan':169,'cart-parallax':105}
for s,n in shots.items():
    R='/home/banou/dev/cadence/work/shots/%s/f%%05d.png'%s
    A=hp(luma(R%0)); H,W=A.shape
    win=cv2.createHanningWindow((W,H),cv2.CV_32F).astype(np.float64)
    out=[]
    for k in (2,4,8,16,32,64,96):
        if k>=n: break
        B=hp(luma(R%k))
        (dx,dy),_=cv2.phaseCorrelate(A.astype(np.float64)*win,B.astype(np.float64)*win)
        best=(-9,0,0)
        for sgn in (1,-1):
            for ddx in range(-3,4):
                for ddy in range(-3,4):
                    X=sgn*int(round(dx))+ddx; Y=sgn*int(round(dy))+ddy
                    c=ncc_shift(A,B,X,Y)
                    if c>best[0]: best=(c,X,Y)
        out.append('k=%3d ncc=%.3f @(%d,%d)'%(k,best[0],best[1],best[2]))
    print(s,' | '.join(out))
