# Pictures only (reads the reference labels to outline them; no method reads this file's output).
# Usage: py pic.py <out.png> <t> <x0> <y0> <x1> <y1> <zoom> <panel>[,<panel>...]
# panels: frame, v20 (mask tint), cand:<dir> (a candidate's masks), seg (isnet mean), map:<file.f32 or .u8 in frame coords>,
# owner (the owner's woman outline plus her framed region), diff:<dir> (pixels v20 has and <dir> removed, in cyan)
import sys
import os
import numpy as np
from PIL import Image
from scipy import ndimage
import common as c

out, t, x0, y0, x1, y1, zoom, panels = sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:7]), int(sys.argv[7]), sys.argv[8].split(',')
f = c.frame(t).astype(np.float32)
sl = (slice(y0, y1), slice(x0, x1))


def framed_owner():
  p = os.path.join(c.REF, f'owner-2026-09-27/frames/f{t}.labels.bin')
  if not os.path.exists(p):
    return None, None
  lab = np.fromfile(p, np.uint8).reshape(c.H, c.W) == 2
  if not lab.any():
    return lab, np.zeros_like(lab)
  ys, xs = np.where(lab)
  bx0, bx1, by0, by1 = max(0, xs.min() - 1), min(c.W - 1, xs.max() + 1), max(0, ys.min() - 1), min(c.H - 1, ys.max() + 1)
  sub = ~lab[by0:by1 + 1, bx0:bx1 + 1]
  l, n = ndimage.label(sub)
  border = set(np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])))
  enc = np.isin(l, [k for k in range(1, n + 1) if k not in border])
  full = np.zeros_like(lab)
  full[by0:by1 + 1, bx0:bx1 + 1] = enc
  return lab, full


imgs = []
for p in panels:
  base = f[sl].copy()
  if p == 'frame':
    img = base
  elif p in ('v20',) or p.startswith('cand:'):
    m = c.mask(t, c.V20 if p == 'v20' else p[5:])[sl] > 0
    img = base.copy()
    img[m] = img[m] * 0.55 + np.array([255, 0, 160]) * 0.45
  elif p.startswith('diff:'):
    a = c.mask(t)[sl] > 0
    b = c.mask(t, p[5:])[sl] > 0
    img = base.copy()
    img[a & b] = img[a & b] * 0.6 + np.array([255, 0, 160]) * 0.4
    img[a & ~b] = np.array([0, 255, 255])
    img[~a & b] = np.array([255, 255, 0])
  elif p == 'seg':
    m, s = c.seg(t)
    img = np.repeat((m[sl] * 255)[:, :, None], 3, 2)
  elif p.startswith('map:'):
    path = p[4:]
    if path.endswith('.f32'):
      m = np.fromfile(path, np.float32).reshape(c.H, c.W)
    else:
      m = np.fromfile(path, np.uint8).reshape(c.H, c.W).astype(np.float32) / 255
    v = np.nan_to_num(m[sl], nan=0.5)
    img = np.repeat((np.clip(v, 0, 1) * 255)[:, :, None], 3, 2)
  elif p == 'owner':
    lab, enc = framed_owner()
    img = base.copy()
    if lab is not None:
      edge = lab[sl] & ~ndimage.binary_erosion(lab[sl])
      img[edge] = [255, 255, 0]
      img[enc[sl]] = img[enc[sl]] * 0.4 + np.array([0, 255, 0]) * 0.6
  elif p == 'agent':
    ap = os.path.join(c.REF, f'frames/f{t}.labels.bin')
    a = np.fromfile(ap, np.uint8).reshape(c.H, c.W)[sl]
    img = base.copy()
    for v in np.unique(a):
      if v < 2:
        continue
      m = a == v
      edge = m & ~ndimage.binary_erosion(m)
      img[edge] = [255, 255, 0]
  elif p.startswith('fr:'):
    # framed by all figures (agent labels plus her label): red where the candidate keeps it animated, green where freed
    ap = os.path.join(c.REF, f'frames/f{t}.labels.bin')
    a = np.fromfile(ap, np.uint8).reshape(c.H, c.W)
    lab, _ = framed_owner()
    fig = (a > 1) | (lab if lab is not None else False)
    ys, xs = np.where(fig)
    enc = np.zeros_like(fig)
    sub = ~fig[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    l, n = ndimage.label(sub)
    border = set(np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])))
    enc[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = np.isin(l, [k for k in range(1, n + 1) if k not in border])
    cm = c.mask(t, p[3:]) > 0
    img = base.copy()
    e, cc = enc[sl], cm[sl]
    img[e & cc] = [255, 0, 0]
    img[e & ~cc] = [0, 255, 0]
    edge = fig[sl] & ~ndimage.binary_erosion(fig[sl])
    img[edge] = [255, 255, 0]
  imgs.append(np.clip(img, 0, 255).astype(np.uint8))
row = np.concatenate([np.pad(i, ((0, 0), (0, 4), (0, 0)), constant_values=40) for i in imgs], 1)
Image.fromarray(row).resize((row.shape[1] * zoom, row.shape[0] * zoom), Image.NEAREST).save(out)
print(out, row.shape)
