# ViTMatte (hustvl/vitmatte-base-composition-1k, Apache-2.0) on crops round the animated figures of market-pan, with a
# trimap built from a mask folder and the evidence maps. Writes alpha, one byte a pixel in frame coordinates (255 where
# no crop reached), and the trimap, into work/reference/market-pan/matting/<name>/.
# Usage: py matte.py <name> <frames: 24,48 or 0-116> [knobs as KEY=VALUE]
import os
import sys
import json
import time
import numpy as np
import torch
from transformers import VitMatteForImageMatting
import common as c
import evidence as ev

name, spec = sys.argv[1], sys.argv[2]
knobs = dict(a.split('=') for a in sys.argv[3:])
frames = sorted({int(x) for part in spec.split(',') for x in (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [part])})
K = {
  'core': 6,       # mask pixels deeper than this (px) from the mask's edge are definite drawing unless evidence says gap
  'outer': 3,      # pixels over this far outside the mask are definite background
  'tol': 12,       # scenery colour tolerance (codes, greatest channel)
  'rank': 20,      # scenery pixels of that colour needed nearby
  'radius': 30,
  'seg': 0.5,      # the segmenter's own frame map under this inside the mask is evidence of a gap
  'grow': 2,       # evidence regions grown by this into the unknown
  'toon': 0.5,     # ToonOut under this inside the mask is evidence of a gap
  'ptol': 10,      # within this of the world point's plate colour (plate.py, seen on 3 frames or more) is evidence
  'ev': 'cstp',    # which evidence opens the trimap: c colour, s segmenter, t ToonOut, p plate
  'toondir': os.path.join(c.OUT, 'toon384'),
  'mask': c.V20,
  'flip': 0,       # 1 averages each crop with its mirror image
}
for k, v in knobs.items():
  K[k] = v if k in ('mask', 'ev', 'toondir') else float(v)
AW, AH = c.ATLAS['width'], c.ATLAS['height']
plate = np.fromfile(os.path.join(c.OUT, 'plate.u8'), np.uint8).reshape(AH, AW, 3)
pcount = np.fromfile(os.path.join(c.OUT, 'plate-count.u8'), np.uint8).reshape(AH, AW)
out = os.path.join(c.OUT, name)
os.makedirs(out, exist_ok=True)
json.dump({'frames': spec, **{k: v for k, v in K.items()}}, open(os.path.join(out, 'knobs.json'), 'w'), indent=1)
dev = 'cuda'
model = VitMatteForImageMatting.from_pretrained('hustvl/vitmatte-base-composition-1k').to(dev).eval().half()


def run(rgb, tri):
  """alpha for an HxWx3 uint8 crop and its HxW trimap (0, 128, 255), padded to a multiple of 32 as the processor does."""
  h, w = tri.shape
  ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
  x = torch.from_numpy(rgb).to(dev).float().permute(2, 0, 1) / 255
  x = (x - 0.5) / 0.5
  tr = torch.from_numpy(tri).to(dev).float()[None] / 255
  inp = torch.cat([x, tr], 0)[None]
  inp = torch.nn.functional.pad(inp, (0, pw, 0, ph))
  with torch.no_grad():
    a = model(pixel_values=inp.half()).alphas[0, 0, :h, :w].float()
    if K['flip']:
      b = model(pixel_values=inp.flip(3).half()).alphas[0, 0].flip(1)[:h, :w]
      a = (a + b.float()) / 2
  return a


began = time.time()
for t in frames:
  rgb = c.frame(t)
  m = c.mask(t, K['mask']) > 0
  segm, seen = c.seg(t)
  alpha = np.full((c.H, c.W), 255, np.uint8)
  trimap = np.zeros((c.H, c.W), np.uint8)
  evid = np.zeros((c.H, c.W), np.uint8)
  toon = np.fromfile(os.path.join(K['toondir'], f'f{t}.toon.u8'), np.uint8).reshape(c.H, c.W).astype(np.float32) / 255
  tseen = np.fromfile(os.path.join(K['toondir'], f'f{t}.seen.u8'), np.uint8).reshape(c.H, c.W) > 0
  ox, oy = c.offset(t)
  # this frame's view of the world plate: frame (x, y) shows atlas (x + ox, y + oy)
  pv = np.zeros((c.H, c.W, 3), np.uint8)
  pn = np.zeros((c.H, c.W), np.uint8)
  u0, v0 = max(0, ox), max(0, oy)
  u1, v1 = min(AW, ox + c.W), min(AH, oy + c.H)
  pv[v0 - oy:v1 - oy, u0 - ox:u1 - ox] = plate[v0:v1, u0:u1]
  pn[v0 - oy:v1 - oy, u0 - ox:u1 - ox] = pcount[v0:v1, u0:u1]
  for x0, y0, x1, y1 in c.boxes(t):
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    mt = torch.from_numpy(m[y0:y1, x0:x1]).to(dev)
    g = torch.from_numpy(crop).to(dev).float()
    count = ev.scenery_count(g, mt, int(K['radius']), 2, K['tol'])
    scen_col = mt & (count >= K['rank'])
    s = torch.from_numpy(segm[y0:y1, x0:x1]).to(dev)
    sv = torch.from_numpy(seen[y0:y1, x0:x1]).to(dev)
    seg_hole = mt & sv & (s < K['seg'])
    tt = torch.from_numpy(toon[y0:y1, x0:x1]).to(dev)
    toon_hole = mt & torch.from_numpy(tseen[y0:y1, x0:x1]).to(dev) & (tt < K['toon'])
    pvt = torch.from_numpy(pv[y0:y1, x0:x1].astype(np.float32)).to(dev)
    own = mt & torch.from_numpy(pn[y0:y1, x0:x1] >= 3).to(dev) & ((pvt - g).abs().amax(2) <= K['ptol'])
    bits = scen_col.byte() | (seg_hole.byte() << 1) | (toon_hole.byte() << 2) | (own.byte() << 3)
    evid[y0:y1, x0:x1] = bits.cpu().numpy()
    use = torch.zeros_like(mt)
    for letter, e in (('c', scen_col), ('s', seg_hole), ('t', toon_hole), ('p', own)):
      if letter in K['ev']:
        use |= e
    gap = ev.dilate(use, int(K['grow'])) & mt
    fg = ev.erode(mt, int(K['core'])) & ~gap
    bg = ~ev.dilate(mt, int(K['outer']))
    tri = torch.full(mt.shape, 128, dtype=torch.uint8, device=dev)
    tri[fg] = 255
    tri[bg] = 0
    tri_np = tri.cpu().numpy()
    a = run(crop, tri_np).clamp(0, 1)
    a[fg] = 1
    a[bg] = 0
    alpha[y0:y1, x0:x1] = (a * 255).round().byte().cpu().numpy()
    trimap[y0:y1, x0:x1] = tri_np
  alpha.tofile(os.path.join(out, f'f{t}.alpha.u8'))
  trimap.tofile(os.path.join(out, f'f{t}.trimap.u8'))
  evid.tofile(os.path.join(out, f'f{t}.evidence.u8'))
  print(f'{t} {time.time() - began:.1f}s gpu {torch.cuda.max_memory_allocated() / 1e9:.2f} GB', flush=True)
