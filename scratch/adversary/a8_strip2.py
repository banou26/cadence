import cv2, numpy as np
R="/home/banou/dev/cadence/work/shots/cart-parallax"
ims=[]
for i in [38,42,46,50,54,58,62,66]:
    b=cv2.imread(f"{R}/f{i:05d}.png",cv2.IMREAD_UNCHANGED); b=(b/257.0).astype(np.uint8)
    im=cv2.resize(b,(400,225)); cv2.putText(im,str(i),(6,20),0,0.6,(0,0,255),2); ims.append(im)
cv2.imwrite("/home/banou/dev/cadence/scratch/adversary/cart_mid.png",np.vstack([np.hstack(ims[:4]),np.hstack(ims[4:])]))
print("ok")
