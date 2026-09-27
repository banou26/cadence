# Diagnostic on the tuning frames only (reads the reference labels): how each piece of evidence splits the pixels a
# rule must free (background framed by her or by all figures, still in v20) from those it must keep (her pixels over
# 5 px inside her label, other figures' pixels 3 px inside theirs). Usage: py diag.py <matte dir> [frames]
import sys
import os
import numpy as np
from scipy import ndimage
import common as c

src = sys.argv[1]
frames = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '24,48,72,96').split(',')]
sq = lambda r: np.ones((2 * r + 1, 2 * r + 1), bool)


def enclosed(fig):
  ys, xs = np.where(fig)
  out = np.zeros_like(fig)
  y0, y1, x0, x1 = max(0, ys.min() - 1), ys.max() + 2, max(0, xs.min() - 1), xs.max() + 2
  sub = ~fig[y0:y1, x0:x1]
  l, n = ndimage.label(sub)
  border = set(np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])))
  out[y0:y1, x0:x1] = np.isin(l, [k for k in range(1, n + 1) if k not in border])
  return out


rows = {}
for t in frames:
  m = c.mask(t) > 0
  o = np.fromfile(os.path.join(c.REF, f'owner-2026-09-27/frames/f{t}.labels.bin'), np.uint8).reshape(c.H, c.W) == 2
  a = np.fromfile(os.path.join(c.REF, f'frames/f{t}.labels.bin'), np.uint8).reshape(c.H, c.W)
  fig = (a > 1) | o
  her_fr = enclosed(o) & ~ndimage.binary_dilation(o, sq(2))
  all_fr = enclosed(fig)
  deep_her = o & ~ndimage.binary_dilation(~o, sq(5))
  others = (a > 2) & ~ndimage.binary_dilation(~fig, sq(3))
  al = np.fromfile(os.path.join(src, f'f{t}.alpha.u8'), np.uint8).reshape(c.H, c.W) / 255
  ev = np.fromfile(os.path.join(src, f'f{t}.evidence.u8'), np.uint8).reshape(c.H, c.W)
  toon = np.fromfile(os.path.join(c.OUT, f'toon384/f{t}.toon.u8'), np.uint8).reshape(c.H, c.W) / 255
  seg, _ = c.seg(t)
  feats = {'alpha<.3': al < .3, 'alpha<.1': al < .1, 'toon<.5': toon < .5, 'toon<.2': toon < .2, 'seg<.5': seg < .5, 'seg<.3': seg < .3,
           'col': (ev & 1) > 0, 'plate': (ev & 8) > 0, 'a.3&toon.5': (al < .3) & (toon < .5), 'a.3&(t.5|s.5)': (al < .3) & ((toon < .5) | (seg < .5)),
           'a.3&t.5&s.5': (al < .3) & (toon < .5) & (seg < .5), 'col&t.5': ((ev & 1) > 0) & (toon < .5), 't.5&s.5': (toon < .5) & (seg < .5)}
  for cname, cl in (('her framed deep', her_fr & m), ('all framed', all_fr & m), ('her deep 5px', deep_her & m), ('others inner', others & m)):
    r = rows.setdefault(cname, {'n': 0})
    r['n'] += int(cl.sum())
    for k, f in feats.items():
      r[k] = r.get(k, 0) + int((cl & f).sum())
keys = list(next(iter(rows.values())).keys())
print('class'.ljust(18) + ''.join(k.rjust(14) for k in keys))
for cname, r in rows.items():
  print(cname.ljust(18) + ''.join(str(r[k]).rjust(14) for k in keys))
