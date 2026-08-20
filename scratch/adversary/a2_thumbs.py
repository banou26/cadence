import cv2, numpy as np, os
cv2.setNumThreads(16)
R="/home/banou/dev/cadence/work/shots"
for sh,idxs in [("cart-parallax",[0,20,40,52,70,90,104]),("long-pan",[0,10,40,80,120,168]),
                ("street-busy",[0,25,50,75,99]),("market-pan",[0,30,60,90,116])]:
    ims=[]
    for i in idxs:
        b=cv2.imread(f"{R}/{sh}/f{i:05d}.png",cv2.IMREAD_UNCHANGED)
        b=(b/257.0).astype(np.uint8)
        ims.append(cv2.resize(b,(480,270)))
    cv2.imwrite(f"/home/banou/dev/cadence/scratch/adversary/{sh}_strip.png",np.hstack(ims))
    print(sh,idxs)
