import numpy as np, cv2
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots/cart-parallax"
def luma(i):
    b=cv2.imread(f"{R}/f{i:05d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
print("region sweep, 8-frame baseline, cost = mean|diff|, dx in -40..40")
regs={"upper-left cart canvas":(60,400,60,700),"brick wall upper-right":(20,220,1250,1880),
      "ground lower-right":(880,1050,1250,1880),"lower-left cart/wheel":(650,1040,60,700)}
for f0 in (10,30,70,90):
    A=luma(f0);B=luma(f0+8)
    out=[]
    for nm,(y0,y1,x0,x1) in regs.items():
        c={}
        for dx in range(-40,41):
            c[dx]=float(np.mean(np.abs(A[y0:y1,x0:x1]-B[y0:y1,x0+dx:x1+dx])))
        bd=min(c,key=c.get)
        out.append(f"{nm}: dx {bd:+3d} cost {c[bd]:5.2f} (cost@0 {c[0]:5.2f}, ratio {c[0]/max(c[bd],1e-6):.2f})")
    print(f" f{f0}->f{f0+8}: "+" | ".join(out))
