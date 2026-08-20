import cv2, numpy as np, sys
cv2.setNumThreads(16)
R='/home/banou/dev/cadence/work/shots/cart-parallax/f%05d.png'
def luma(p):
    b=cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)
    return (0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2])/257.0
def hp(a):
    return a-cv2.blur(a,(21,21))
a=hp(luma(R%0)); H,W=a.shape
win=cv2.createHanningWindow((W,H),cv2.CV_32F)
for k in (52,104):
    b0=luma(R%k)
    best=None
    for s in np.arange(0.90,1.1001,0.005):
        M=cv2.getRotationMatrix2D((W/2,H/2),0.0,float(s))
        bs=hp(cv2.warpAffine(b0,M,(W,H),flags=cv2.INTER_CUBIC))
        (dx,dy),resp=cv2.phaseCorrelate(a.astype(np.float64)*win,bs.astype(np.float64)*win)
        if best is None or resp>best[0]: best=(resp,s,dx,dy)
    print('k=%d best resp=%.4f scale=%.3f dx=%.2f dy=%.2f'%(k,best[0],best[1],best[2],best[3]))
    M=cv2.getRotationMatrix2D((W/2,H/2),0.0,1.0)
    bs=hp(cv2.warpAffine(b0,M,(W,H),flags=cv2.INTER_CUBIC))
    (dx,dy),resp=cv2.phaseCorrelate(a.astype(np.float64)*win,bs.astype(np.float64)*win)
    print('   scale=1.000 resp=%.4f dx=%.2f dy=%.2f'%(resp,dx,dy))
# corner-block integer shift check: 4 corner blocks 300x300, sweep +-6 px
def blk(img,y,x): return img[y:y+300,x:x+300]
b=hp(luma(R%104))
for (y,x) in ((30,30),(30,1590),(750,30),(750,1590)):
    A=blk(a,y,x); bb=0; bs=None
    for dy in range(-8,9):
        for dx in range(-8,9):
            B=blk(b,y+dy,x+dx)
            c=float((A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum()+1e-9))
            if bs is None or c>bs: bs=c; bb=(dx,dy)
    print('corner y=%d x=%d best shift %s ncc=%.3f  ncc@0=%.3f'%(y,x,bb,bs,float((A*blk(b,y,x)).sum()/np.sqrt((A*A).sum()*(blk(b,y,x)**2).sum()+1e-9))))
