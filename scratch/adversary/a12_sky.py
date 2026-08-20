import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots/street-busy"
def luma(i):
    b=cv2.imread(f"{R}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
def hp(a): return a-cv2.GaussianBlur(a,(0,0),2.0)
print("street-busy sky band y0-120, high-pass NCC (the same statistic probe_bands used), two baselines")
for k,step in [(1,-11.5),(8,-92)]:
    for f0 in (20,50,80):
        A=hp(luma(f0)); B=hp(luma(f0+k))
        a=A[0:120,300:1500]; a=a-a.mean()
        best=[]
        for dx in range(-120,21):
            b=B[0:120,300+dx:1500+dx]; b=b-b.mean()
            d=np.sqrt((a*a).sum()*(b*b).sum())
            best.append((float((a*b).sum()/d) if d>0 else 0.0,dx))
        best.sort(reverse=True)
        r0=[r for r,d in best if d==0][0]
        rs=[r for r,d in best if d==int(round(step))][0]
        print(f"  k={k} f{f0}: peak r {best[0][0]:.3f} at dx {best[0][1]:+4d} | r@dx=0 {r0:.3f} | r@dx={int(round(step)):+4d} {rs:.3f}")
