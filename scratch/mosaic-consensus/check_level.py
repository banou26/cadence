import cv2, numpy as np
S = '/home/banou/dev/cadence/work/shots/cart-parallax/f%05d.png'
def luma(p):
    b = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
rows=[]
for i in range(0, 105, 6):
    y = luma(S % i)
    rows.append((i, float(np.percentile(y,10)), float(np.median(y)), float(np.percentile(y,90))))
for r in rows: print('f%03d  p10=%6.2f p50=%6.2f p90=%6.2f' % r)
