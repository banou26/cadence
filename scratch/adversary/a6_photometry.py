import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
def luma(sh,i):
    b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]

for sh,n in [("street-busy",100),("long-pan",169),("market-pan",117),("cart-parallax",105)]:
    ms=[];p50=[];p99=[];hp=[]
    for i in range(n):
        f=luma(sh,i)
        ms.append(float(f.mean())); p50.append(float(np.median(f))); p99.append(float(np.percentile(f,99)))
        h=f-cv2.GaussianBlur(f,(0,0),2.0); hp.append(float(h.std()))
    ms=np.array(ms);p50=np.array(p50);p99=np.array(p99);hp=np.array(hp)
    print(f"{sh:15s} mean luma {ms.min():6.2f}..{ms.max():6.2f} (swing {ms.max()-ms.min():5.2f})   "
          f"median luma {p50.min():6.2f}..{p50.max():6.2f} (swing {p50.max()-p50.min():5.2f})   "
          f"p99 {p99.min():6.1f}..{p99.max():6.1f}   hp sigma {hp.min():.2f}..{hp.max():.2f}")
    # localise the swing: which frames, and is it the top of the histogram
    k=int(np.argmax(ms)); j=int(np.argmin(ms))
    print(f"                brightest f{k} (mean {ms[k]:.2f}, p99 {p99[k]:.1f}), darkest f{j} (mean {ms[j]:.2f}, p99 {p99[j]:.1f})")
    if sh=="street-busy":
        a,b=luma(sh,j),luma(sh,k)
        d=b-a
        print(f"                f{j}->f{k}: share of px changing >30 luma: {np.mean(np.abs(d)>30):.3f};"
              f" median of the change {np.median(d):+.2f}; p99 of the change {np.percentile(d,99):+.1f}")
