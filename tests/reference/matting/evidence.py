# Evidence that a pixel inside an animated mask could be framed background, for the trimap's unknown region.
# Reads frames, the masks being refined and the segmenter maps only; never a reference label.
import numpy as np
import torch
import torch.nn.functional as F


def dilate(m, r):
  """Square dilation of a boolean torch map by r px."""
  if r <= 0:
    return m
  return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def erode(m, r):
  return ~dilate(~m, r)


def scenery_count(rgb, mask, radius=30, step=2, tol=12, clear=2):
  """For every pixel, how many scenery pixels (outside the mask grown by `clear`) within `radius` (sampled on a grid of
  `step`) lie within `tol` codes of its colour, greatest channel. rgb is HxWx3 float on the GPU, mask a boolean map."""
  h, w, _ = rgb.shape
  scen = ~dilate(mask, clear)
  pad = radius
  img = F.pad(rgb.permute(2, 0, 1)[None], (pad, pad, pad, pad), mode='replicate')[0]
  sc = F.pad(scen[None, None].float(), (pad, pad, pad, pad))[0, 0] > 0
  count = torch.zeros((h, w), device=rgb.device)
  base = rgb.permute(2, 0, 1)
  for dy in range(-radius, radius + 1, step):
    for dx in range(-radius, radius + 1, step):
      if dx * dx + dy * dy > radius * radius:
        continue
      sh = img[:, pad + dy:pad + dy + h, pad + dx:pad + dx + w]
      ok = sc[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
      d = (sh - base).abs().amax(0)
      count += (ok & (d <= tol)).float()
  return count
