import cv2, numpy as np
cv2.setNumThreads(16)
R='/home/banou/dev/cadence/work/shots/cart-parallax/f%05d.png'
def luma(p):
    b=cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)
    return (0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2])/257.0
def hp(a): return a-cv2.blur(a,(21,21))
a=hp(luma(R%0)); H,W=a.shape
win=cv2.createHanningWindow((W,H),cv2.CV_32F)
print('grad-energy f0 hp std %.3f'%a.std())
for k in (4,8,16,32,64,104):
    b=hp(luma(R%k))
    (dx,dy),resp=cv2.phaseCorrelate(a.astype(np.float64)*win,b.astype(np.float64)*win)
    ncc=float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
    print('k=%3d  pc dx=%7.2f dy=%7.2f resp=%.4f   ncc@0=%.3f  hp_std=%.3f'%(k,dx,dy,resp,ncc,b.std()))
# best scale at k=104 evaluated by NCC (not phase corr) on textured pixels only
b0=luma(R%104)
mask=(cv2.blur(np.abs(cv2.Sobel(luma(R%0),cv2.CV_32F,1,0,ksize=3))+np.abs(cv2.Sobel(luma(R%0),cv2.CV_32F,0,1,ksize=3)),(9,9))>6.0)
print('textured px share f0: %.3f'%mask.mean())
for s in (0.90,0.95,0.98,1.00,1.02,1.05,1.10):
    M=cv2.getRotationMatrix2D((W/2,H/2),0.0,float(s))
    bs=hp(cv2.warpAffine(b0,M,(W,H),flags=cv2.INTER_CUBIC))
    A=a[mask]; B=bs[mask]
    print('  scale %.2f ncc_textured@0 = %.3f'%(s,float((A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum()))))
