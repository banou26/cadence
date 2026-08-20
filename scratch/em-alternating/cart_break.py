import cv2, numpy as np
cv2.setNumThreads(16)
R='/home/banou/dev/cadence/work/shots/cart-parallax/f%05d.png'
def luma(p):
    b=cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)
    return (0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2])/257.0
def hp(a): return a-cv2.blur(a,(21,21))
L=[luma(R%i) for i in range(105)]
Hp=[hp(x) for x in L]
def ncc(a,b): return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
print('ncc(f0,fk) at zero shift:')
for k in range(0,105,4):
    print('  k=%3d %.3f   mean|d| vs prev %.2f'%(k,ncc(Hp[0],Hp[k]), np.abs(L[k]-L[k-1]).mean() if k>0 else 0))
print('ncc(fk,fk+8) sliding:')
for k in range(0,97,8):
    print('  k=%3d %.3f'%(k,ncc(Hp[k],Hp[k+8])))
d=[np.abs(L[i]-L[i-1]).mean() for i in range(1,105)]
d=np.array(d)
print('adjacent mean|d| p50=%.2f p90=%.2f max=%.2f  argmax=%d'%(np.median(d),np.percentile(d,90),d.max(),int(d.argmax())+1))
big=np.argsort(d)[-6:]
print('largest adjacent transitions (index -> value):', [(int(i)+1, round(float(d[i]),1)) for i in sorted(big)])
