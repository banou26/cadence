# Shared loaders for the matting track (market-pan): frames, the v20 masks, the segmenter maps and the camera.
# Methods read only what is listed here; the reference labels are read by the picture tool and the diagnostics alone
# (pic.py, diag.py, why.py, lost.py), never by a method (common, evidence, matte, plate, apply, boxes, toonout, free).
import json
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
REF = os.path.join(ROOT, 'work/reference/market-pan')
OUT = os.path.join(REF, 'matting')
W, H = 1920, 1080
V20 = os.path.join(REF, 'framed/v/v20')
CAMERA = json.load(open(os.path.join(REF, 'camera/camera.json')))
ATLAS = json.load(open(os.path.join(REF, 'camera/atlas.json')))
T = len(CAMERA['positions'])


def offset(t):
  """Integer atlas offset of frame t: atlas column = x + ox, row = y + oy (frameOffset in src/pixel-drawings.ts)."""
  p = CAMERA['positions'][t]
  return -int(round(p['dx'])) - ATLAS['x'], -int(round(p['dy'])) - ATLAS['y']


def frame(t):
  return np.fromfile(os.path.join(REF, f'labeler-cache/f{t}.rgba'), np.uint8).reshape(H, W, 4)[:, :, :3]


def mask(t, folder=V20):
  return np.fromfile(os.path.join(folder, f'f{t}.mask.bin'), np.uint8).reshape(H, W)


def seg(t, name='isnet540f'):
  """The anime segmenter's mean map on frame t (0..1) and where a tile saw it."""
  d = os.path.join(REF, 'novel/seg', name)
  m = np.fromfile(os.path.join(d, f'f{t}.mean.bin'), np.uint8).reshape(H, W).astype(np.float32) / 255
  s = np.fromfile(os.path.join(d, f'f{t}.seen.bin'), np.uint8).reshape(H, W) > 0
  return m, s


def boxes(t, grow=48):
  """Frame boxes round each connected group of the v20 mask on frame t, grown by `grow` px and merged when they touch."""
  from scipy import ndimage
  m = mask(t) > 0
  lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=8))
  out = []
  for sl in ndimage.find_objects(lab):
    if sl is None:
      continue
    y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
    if (y1 - y0) * (x1 - x0) < 400:
      continue
    out.append([max(0, x0 - grow), max(0, y0 - grow), min(W, x1 + grow), min(H, y1 + grow)])
  merged = True
  while merged:
    merged = False
    for i in range(len(out)):
      for j in range(i + 1, len(out)):
        a, b = out[i], out[j]
        if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
          out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
          out.pop(j)
          merged = True
          break
      if merged:
        break
  return out
