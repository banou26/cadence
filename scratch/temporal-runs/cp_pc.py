import os, numpy as np, cv2
cv2.setNumThreads(16)
SH="/home/banou/dev/cadence/work/shots/cart-parallax"
fs=sorted(os.listdir(SH))
def luma(p):
    b=cv2.imread(f"{SH}/{p}",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
P=[luma(f) for f in fs]
H,W=P[0].shape; win=cv2.createHanningWindow((W,H),cv2.CV_32F)
cum=np.zeros(2); rows=[]
for i in range(len(P)-1):
    (dx,dy),resp=cv2.phaseCorrelate(P[i],P[i+1],win)
    cum+=(dx,dy); rows.append((i,dx,dy,resp,cum[0],cum[1]))
for r in rows[::7]:
    print("pair %3d  dx %+7.3f dy %+7.3f resp %.3f  cum %+8.2f %+8.2f"%r)
a=np.array([r[1] for r in rows]); b=np.array([r[2] for r in rows])
print("net cum %.2f %.2f ; max|dx| %.2f max|dy| %.2f ; mean resp %.3f"%(a.sum(),b.sum(),np.abs(a).max(),np.abs(b).max(),np.mean([r[3] for r in rows])))
