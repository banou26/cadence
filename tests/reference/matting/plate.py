# The scenery each world point shows where the v20 masks leave it out: per atlas point in the segmenter's world boxes,
# the median colour over the frames where the point lies over `clear` px outside the frame's mask, and how many frames.
# Writes work/reference/market-pan/matting/plate.u8 (AH x AW x 3) and plate-count.u8 (AH x AW, 0 where unknown).
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import common as c

clear = 3
AW, AH = c.ATLAS['width'], c.ATLAS['height']
roi = json.load(open(os.path.join(c.REF, 'novel/seg/roi.json')))['boxes']
plate = np.zeros((AH, AW, 3), np.uint8)
count = np.zeros((AH, AW), np.uint8)
for b in roi:
  bx, by, bw, bh = b['x'], b['y'], b['width'], b['height']
  stack = torch.full((c.T, bh, bw, 3), -1, dtype=torch.int16, device='cuda')
  for t in range(c.T):
    ox, oy = c.offset(t)
    f = torch.from_numpy(c.frame(t).astype(np.int16)).cuda()
    m = torch.from_numpy(c.mask(t) > 0).cuda()
    near = F.max_pool2d(m[None, None].float(), 2 * clear + 1, 1, clear)[0, 0] > 0
    # world (u, v) = (x + ox, y + oy); the box's part inside this frame
    x0, y0 = max(0, bx - ox), max(0, by - oy)
    x1, y1 = min(c.W, bx + bw - ox), min(c.H, by + bh - oy)
    if x1 <= x0 or y1 <= y0:
      continue
    sub = f[y0:y1, x0:x1].clone()
    sub[near[y0:y1, x0:x1]] = -1
    stack[t, y0 + oy - by:y1 + oy - by, x0 + ox - bx:x1 + ox - bx] = sub
  valid = stack[..., 0] >= 0
  n = valid.sum(0)
  big = stack.float()
  big[~valid] = float('nan')
  med = torch.nanmedian(big, dim=0).values
  plate[by:by + bh, bx:bx + bw] = torch.nan_to_num(med, 0).clamp(0, 255).round().byte().cpu().numpy()
  count[by:by + bh, bx:bx + bw] = n.clamp(0, 255).byte().cpu().numpy()
  del stack, big
plate.tofile(os.path.join(c.OUT, 'plate.u8'))
count.tofile(os.path.join(c.OUT, 'plate-count.u8'))
print('known', int((count > 0).sum()), 'of', sum(b['width'] * b['height'] for b in roi))
