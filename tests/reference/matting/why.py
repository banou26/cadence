# Diagnostic on tuning frames (reads labels): why framed background a candidate still keeps was not freed.
# Usage: py why.py <matte dir> <candidate dir> [frames]
import sys
import os
import numpy as np
from scipy import ndimage
import common as c


def enclosed(fig):
  ys, xs = np.where(fig)
  out = np.zeros_like(fig)
  y0, y1, x0, x1 = max(0, ys.min() - 1), ys.max() + 2, max(0, xs.min() - 1), xs.max() + 2
  l, n = ndimage.label(~fig[y0:y1, x0:x1])
  border = set(np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])))
  out[y0:y1, x0:x1] = np.isin(l, [k for k in range(1, n + 1) if k not in border])
  return out


src, d = sys.argv[1], sys.argv[2]
frames = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '24,48,72,96').split(',')]
sq = lambda r: np.ones((2 * r + 1, 2 * r + 1), bool)
for t in frames:
  m = c.mask(t) > 0
  n = c.mask(t, d) > 0
  o = np.fromfile(os.path.join(c.REF, f'owner-2026-09-27/frames/f{t}.labels.bin'), np.uint8).reshape(c.H, c.W) == 2
  a = np.fromfile(os.path.join(c.REF, f'frames/f{t}.labels.bin'), np.uint8).reshape(c.H, c.W)
  fig = (a > 1) | o
  fr = (enclosed(fig) | enclosed(o)) & n
  tri = np.fromfile(os.path.join(src, f'f{t}.trimap.u8'), np.uint8).reshape(c.H, c.W)
  al = np.fromfile(os.path.join(src, f'f{t}.alpha.u8'), np.uint8).reshape(c.H, c.W) / 255
  filled = ndimage.binary_fill_holes(m)
  core = filled & ~ndimage.binary_erosion(filled, sq(3))
  print(t, 'kept framed', int(fr.sum()), 'fg in trimap', int((fr & (tri == 255)).sum()), 'unknown', int((fr & (tri == 128)).sum()),
        'unknown alpha<.2', int((fr & (tri == 128) & (al < .2)).sum()), 'alpha .2-.5', int((fr & (tri == 128) & (al >= .2) & (al < .5)).sum()),
        'alpha>=.5', int((fr & (tri == 128) & (al >= .5)).sum()), 'in outer core band', int((fr & core).sum()))
