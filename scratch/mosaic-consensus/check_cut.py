import cv2, numpy as np
S = '/home/banou/dev/cadence/work/shots/cart-parallax/f%05d.png'
def luma(p):
    b = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32)/257.0
    return 0.0722*b[:,:,0]+0.7152*b[:,:,1]+0.2126*b[:,:,2]
prev = luma(S % 0); f0 = prev.copy()
adj = []
for i in range(1, 105):
    cur = luma(S % i)
    adj.append(float(np.mean(np.abs(cur-prev))))
    prev = cur
a = np.array(adj)
print('adjacent mean|diff| max=%.2f at pair %d; top5:' % (a.max(), int(a.argmax()+1)),
      [(int(j+1), round(float(a[j]),2)) for j in np.argsort(a)[-5:][::-1]])
print('mean of the rest=%.2f' % np.mean(np.sort(a)[:-3]))
for k in (0, 10, 20, 26, 30, 40, 52, 70, 104):
    print('k=%3d  mean|f0-fk|=%.2f' % (k, float(np.mean(np.abs(luma(S % k)-f0)))))
