import os, numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
def luma(sh,i):
    b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]

def immerkaer(a):
    K=np.array([[1,-2,1],[-2,4,-2],[1,-2,1]],np.float32)
    r=cv2.filter2D(a,cv2.CV_32F,K)[3:-3,3:-3]
    return float(np.sqrt(np.pi/2)*np.mean(np.abs(r))/6.0)

SHOTS={"market-pan":117,"street-busy":100,"long-pan":169,"cart-parallax":105}
print("shot            immerkaer_sig   frac area with local hp sigma below:")
print("                                1.20luma  0.60luma  0.30luma   |  median local hp sigma")
for sh,n in SHOTS.items():
    f=luma(sh,n//2)
    s_im=immerkaer(f)
    h=f-cv2.GaussianBlur(f,(0,0),2.0)
    # local sigma over 16px pooling
    m=cv2.blur(h,(16,16)); v=cv2.blur(h*h,(16,16))-m*m
    ls=np.sqrt(np.maximum(v,0))[50:-50,50:-50]
    print(f"{sh:15s} {s_im:8.3f}       {np.mean(ls<1.20):8.3f}  {np.mean(ls<0.60):8.3f}  {np.mean(ls<0.30):8.3f}   |  {np.median(ls):8.3f}")

print()
print("=== per-frame mean luma and dark-area share (does long-pan even carry signal?) ===")
for sh,n in SHOTS.items():
    ms=[];dk=[]
    for i in range(0,n,max(1,n//8)):
        f=luma(sh,i); ms.append(f.mean()); dk.append(float(np.mean(f<16)))
    print(f"{sh:15s} mean luma {np.mean(ms):6.2f}  (min {min(ms):6.2f} max {max(ms):6.2f})  share of px under 16 luma: {np.mean(dk):.3f}")
