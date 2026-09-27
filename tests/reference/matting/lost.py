# Diagnostic (reads the reference labels; tuning frames or, after the rule is fixed, held out ones): where a candidate
# frees other figures' inner pixels or her pixels over 5 px in, and where it still keeps framed background.
# Usage: py lost.py <candidate dir> <frames> [min piece]
import sys
import os
import numpy as np
from scipy import ndimage
import common as c

d = sys.argv[1]
frames = [int(x) for x in sys.argv[2].split(',')]
minp = int(sys.argv[3]) if len(sys.argv) > 3 else 20
sq = lambda r: np.ones((2 * r + 1, 2 * r + 1), bool)
for t in frames:
  m = c.mask(t) > 0
  n = c.mask(t, d) > 0
  o = np.fromfile(os.path.join(c.REF, f'owner-2026-09-27/frames/f{t}.labels.bin'), np.uint8).reshape(c.H, c.W) == 2
  a = np.fromfile(os.path.join(c.REF, f'frames/f{t}.labels.bin'), np.uint8).reshape(c.H, c.W)
  fig = (a > 1) | o
  others = (a > 2) & ~ndimage.binary_dilation(~fig, sq(3))
  deep_her = o & ~ndimage.binary_dilation(~o, sq(5))
  for name, cl in (('others', others), ('her', deep_her)):
    lost = cl & m & ~n
    lab, k = ndimage.label(lost, np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(lab)):
      area = int((lab[sl] == i + 1).sum())
      if area >= minp:
        vals = a[sl][lab[sl] == i + 1]
        print(f'{t} {name} lost {area} px box {sl[1].start},{sl[0].start} to {sl[1].stop},{sl[0].stop} label {np.bincount(vals).argmax()}')
    print(f'{t} {name} lost total {int(lost.sum())}')
