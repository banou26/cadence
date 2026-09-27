# Shared helpers for the wildcard approach: frames, camera, world crops.
import json, os, numpy as np
# The approach's folder is this file's parent's parent, and the shot's folder two above it, so a copy of the tools in a
# fresh tree (tests/reference/market-pan-masks.ts) reads and writes that tree, never this one.
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.dirname(os.path.dirname(OUT))
W, H = 1920, 1080
atlas = json.load(open(f'{REF}/camera/atlas.json'))
camera = json.load(open(f'{REF}/camera/camera.json'))
AW, AH = atlas['width'], atlas['height']
T = len(camera['positions'])
# Frame t's pixel (x, y) shows world point (x - ox[t], y - oy[t]).
ox = [p['dx'] + atlas['x'] for p in camera['positions']]
oy = [p['dy'] + atlas['y'] for p in camera['positions']]

def frame(t):
    return np.fromfile(f'{REF}/labeler-cache/f{t}.rgba', dtype=np.uint8).reshape(H, W, 4)[:, :, :3]

def world_crop(t, x0, y0, w, h, fill=128.0, img=None):
    """World box (x0, y0, w, h) sampled bilinearly from frame t; `fill` where the frame does not reach. Returns float32 HxWx3 and a validity mask."""
    img = frame(t).astype(np.float32) if img is None else img
    fx0 = x0 + ox[t]; fy0 = y0 + oy[t]
    ix, iy = int(np.floor(fx0)), int(np.floor(fy0))
    ax, ay = fx0 - ix, fy0 - iy
    out = np.full((h, w, 3), fill, np.float32)
    valid = np.zeros((h, w), bool)
    # Output column j reads frame columns ix + j and ix + j + 1.
    j0 = max(0, -ix); j1 = min(w, W - 1 - ix)
    i0 = max(0, -iy); i1 = min(h, H - 1 - iy)
    if j1 <= j0 or i1 <= i0:
        return out, valid
    a = img[iy + i0:iy + i1, ix + j0:ix + j1]
    b = img[iy + i0:iy + i1, ix + j0 + 1:ix + j1 + 1]
    c = img[iy + i0 + 1:iy + i1 + 1, ix + j0:ix + j1]
    d = img[iy + i0 + 1:iy + i1 + 1, ix + j0 + 1:ix + j1 + 1]
    out[i0:i1, j0:j1] = (1 - ay) * ((1 - ax) * a + ax * b) + ay * ((1 - ax) * c + ax * d)
    valid[i0:i1, j0:j1] = True
    return out, valid
