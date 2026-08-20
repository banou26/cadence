import os, numpy as np, cv2
cv2.setNumThreads(16)
SH="/home/banou/dev/cadence/work/shots/cart-parallax"
fs=sorted(os.listdir(SH))
def luma(p):
    b=cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
F={k:luma(f"{SH}/{fs[k]}") for k in (0,1,10,26,52,78,104)}
def ncc(x,y):
    x=x-x.mean(); y=y-y.mean()
    return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()))
a=F[0]
for k in (1,10,26,52,78,104):
    b=F[k]
    print(f"0 vs {k:3d}: ncc {ncc(a,b):.4f}  mean|d| {np.abs(a-b).mean():6.2f}  mean0 {a.mean():.2f} mean{k} {b.mean():.2f}")
# scale sweep 0 vs 26 and 0 vs 52 with translation search
H,W=a.shape; cy,cx=H/2.,W/2.
for k in (26,52,104):
    b=F[k]; best=[]
    for s in np.arange(0.85,1.16,0.01):
        M=np.array([[s,0,cx-s*cx],[0,s,cy-s*cy]],np.float32)
        aw=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_CUBIC)
        r=cv2.matchTemplate(b[200:-200,300:-300],aw[260:-260,360:-360],cv2.TM_CCOEFF_NORMED)
        mv,_,ml,_=cv2.minMaxLoc(r)[1],None,None,None
        _,mv,_,ml=cv2.minMaxLoc(r)
        best.append((mv,round(float(s),3),(ml[0]-60,ml[1]-60)))
    best.sort(reverse=True); print(f"0->{k} best scale/shift:",[(round(v,3),s,d) for v,s,d in best[:3]])
