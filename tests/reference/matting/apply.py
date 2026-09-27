# A candidate from the v20 masks and a matting run: mask pixels leave the mask where the matted alpha says background.
# Usage: py apply.py <matte dir> <out dir> <frames> [alpha=0.1] [ev=cstp] [grow=2] [rim=0] [core=3] [minpiece=0]
#   gap pixels (the chosen evidence grown by `grow`, inside the mask, deeper than `core` px from the mask's edge) leave
#   under `alpha`; rim pixels (within `core` px of the edge) leave only under `rim`. Pieces of freed gap pixels smaller
#   than `minpiece` stay.
import sys
import os
import numpy as np
from scipy import ndimage
import common as c

src, dst, spec = sys.argv[1:4]
k = dict(a.split('=') for a in sys.argv[4:])
enclose = int(k.get('enclose', 0))
neck = int(k.get('neck', 0))
between = int(k.get('between', 0))
draw = float(k.get('draw', 0.5))


def near_both(d, reach):
  """Where a pixel has a pixel of `d` within `reach` px on both sides along a row (a gap between two parts)."""
  h, w = d.shape
  idx = np.arange(w)[None, :].repeat(h, 0)
  left = np.maximum.accumulate(np.where(d, idx, -10 ** 6), 1)
  right = np.flip(np.minimum.accumulate(np.flip(np.where(d, idx, 10 ** 6), 1), 1), 1)
  return (idx - left <= reach) & (right - idx <= reach) & ~d


def framed_between(d, reach):
  """Pixels lying between two parts of drawing `d` along a row or a column, each within `reach` px
  (src/pixel-matting.ts betweenParts)."""
  return near_both(d, reach) | near_both(d.T, reach).T
thr, evs, grow, rim, core, minpiece = float(k.get('alpha', 0.1)), k.get('ev', 'cstp'), int(k.get('grow', 2)), float(k.get('rim', 0)), int(k.get('core', 3)), int(k.get('minpiece', 0))
frames = sorted({int(x) for part in spec.split(',') for x in (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [part])})
os.makedirs(dst, exist_ok=True)
bit = {'c': 1, 's': 2, 't': 4, 'p': 8}
sel = sum(bit[l] for l in evs)
sq = lambda r: np.ones((2 * r + 1, 2 * r + 1), bool)
for t in frames:
  m = c.mask(t) > 0
  if k.get('src') == 'toon':
    # hole votes alone: ToonOut's map stands in for the alpha (the evidence file still comes from the matte run)
    a = np.fromfile(os.path.join(c.OUT, f'toon384/f{t}.toon.u8'), np.uint8).reshape(c.H, c.W).astype(np.float32) / 255
    a[~m] = 0
  else:
    a = np.fromfile(os.path.join(src, f'f{t}.alpha.u8'), np.uint8).reshape(c.H, c.W).astype(np.float32) / 255
  e = np.fromfile(os.path.join(src, f'f{t}.evidence.u8'), np.uint8).reshape(c.H, c.W)
  gap = (e & sel) > 0
  if grow:
    gap = ndimage.binary_dilation(gap, sq(grow))
  # The mask with its holes filled: its outside is the scenery beside the silhouettes, while a hole is background the
  # figures frame that an earlier step already freed, whose rim may still hold framed background.
  filled = ndimage.binary_fill_holes(m)
  inner = ndimage.binary_erosion(filled, sq(core)) if core else filled
  free = m & inner & gap & (a < thr)
  if enclose:
    # A freed piece must be framed: its region of low alpha (4-connected, rims included) never reaches a pixel outside
    # the mask, so it is background the drawing encloses, not the scenery beside a silhouette.
    # With `neck`, the low alpha region is eroded by that many px before the test, so a gap that reaches the outside only
    # through a neck up to 2 * neck px wide (two boots nearly touching) still counts as framed.
    low = a < thr
    core_low = ndimage.binary_erosion(low, sq(neck)) if neck else low
    lab, n = ndimage.label(core_low)
    if n:
      touches = np.zeros(n + 1, bool)
      touches[np.unique(lab[core_low & ~filled])] = True
      framed_core = core_low & ~touches[lab]
      reach = ndimage.binary_dilation(framed_core, sq(neck)) if neck else framed_core
      # pixels of the low region nearer a framed core than the outside: the neck itself stays unless within reach
      free &= reach
  if between:
    # A freed pixel must lie between two parts of the drawing (alpha at least `draw`) within `between` px along a row
    # or a column: the gap between boots or between a leg and a sword, not scenery beside a silhouette.
    ys, xs = np.where(free)
    if len(ys):
      y0, y1, x0, x1 = max(0, ys.min() - between), min(c.H, ys.max() + between + 1), max(0, xs.min() - between), min(c.W, xs.max() + between + 1)
      d = (a[y0:y1, x0:x1] >= draw) & m[y0:y1, x0:x1]
      ok = np.zeros_like(free)
      ok[y0:y1, x0:x1] = framed_between(d, between)
      free &= ok
  if minpiece:
    lab, n = ndimage.label(free, np.ones((3, 3)))
    if n:
      area = ndimage.sum(free, lab, range(n + 1))
      free &= area[lab] >= minpiece
  if rim > 0:
    free |= m & ~inner & (a < rim)
  (m & ~free).astype(np.uint8).tofile(os.path.join(dst, f'f{t}.mask.bin'))
