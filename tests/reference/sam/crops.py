# World crops around everything that ever changes: ever.bin's points grouped within GROUP px (20), groups of at least
# 3000 points, boxes padded by PAD px (60) and merged where they overlap, to crops.json; each crop written as a
# stabilized world video, crop<c>/frames/<t>.jpg (quality 95), with valid.npy (where the frame reaches).
import json, os, numpy as np
from PIL import Image
from scipy import ndimage
from common import OUT, T, AW, AH, world_crop
group, pad = int(os.environ.get('GROUP', 20)), int(os.environ.get('PAD', 60))
ever = np.fromfile(f'{OUT}/ever.bin', np.uint8).reshape(AH, AW).astype(bool)
near = ndimage.distance_transform_edt(~ever) <= group / 2
labels, n = ndimage.label(near, np.ones((3, 3)))
counts = ndimage.sum(ever, labels, range(1, n + 1))
boxes = []
for i, sl in enumerate(ndimage.find_objects(labels)):
    if counts[i] < 3000: continue
    boxes.append([max(0, sl[1].start - pad), max(0, sl[0].start - pad), min(AW, sl[1].stop + pad), min(AH, sl[0].stop + pad)])
merged = True
while merged:
    merged = False
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]; boxes.pop(j); merged = True; break
        if merged: break
crops = [{'x': b[0], 'y': b[1], 'width': b[2] - b[0], 'height': b[3] - b[1]} for b in boxes]
json.dump({'group': group, 'pad': pad, 'crops': crops}, open(f'{OUT}/crops.json', 'w'), indent=1)
# FILL=1 writes crop<c>/filled/ instead: where frame t does not reach, the world is taken from the nearest frame in time
# that sees it (the world holds still, so this completes what lies past the frame's edge rather than a grey band).
fill = os.environ.get('FILL') == '1'
for c, crop in enumerate(crops):
    d = f'{OUT}/crop{c}/{"filled" if fill else "frames"}'; os.makedirs(d, exist_ok=True)
    for f in os.listdir(d): os.remove(f'{d}/{f}')
    images, valid = [], []
    for t in range(T):
        img, ok = world_crop(t, crop['x'], crop['y'], crop['width'], crop['height'])
        images.append(np.clip(img + 0.5, 0, 255).astype(np.uint8)); valid.append(ok)
    valid = np.stack(valid)
    if fill:
        seen = np.where(valid.any(0))
        for t in range(T):
            missing = ~valid[t] & valid.any(0)
            if not missing.any(): continue
            # Nearest frame that sees each missing pixel: search outward in time.
            for dt in range(1, T):
                for q in (t - dt, t + dt):
                    if 0 <= q < T:
                        take = missing & valid[q]
                        images[t][take] = images[q][take]; missing &= ~take
                if not missing.any(): break
    for t in range(T): Image.fromarray(images[t]).save(f'{d}/{t:05d}.jpg', quality=95)
    if not fill: np.save(f'{OUT}/crop{c}/valid.npy', valid)
    print('crop', c, crop)
