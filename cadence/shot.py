"""A shot: its frames, its luma cache, and its drawing cadence.

Luma is kept at full resolution because that is where the evidence is. Everything downstream
measures in LUMA LEVELS on the 8 bit scale (0 to 255) computed from the 16 bit data, so a
threshold reads the same as the numbers the probes reported: grain sits at about 1.2 levels, and
a level is 257 units of the underlying uint16.

The cache is a memmap because a 169 frame shot is 700 MB of luma and every stage wants random
access to it. Building it is the only pass that touches PNG.
"""
import json
import os

import cv2
import numpy as np

from .io import frame_names, load16

# BT.709, applied to the BGR order cv2 gives us.
BGR2Y = np.array([0.0722, 0.7152, 0.2126], np.float32)
LEVEL = 257.0          # uint16 units per 8 bit luma level


class Shot:
    def __init__(self, path, cache_root='work/cache'):
        self.path = path.rstrip('/')
        self.tag = os.path.basename(self.path)
        self.names = frame_names(self.path)
        if not self.names:
            raise IOError('no frames in %s' % self.path)
        self.n = len(self.names)
        self.cache_dir = os.path.join(cache_root, self.tag)
        self._y = None
        self._bgr = None
        self._build_cache()

    def _build_cache(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        meta_p = os.path.join(self.cache_dir, 'meta.json')
        y_p = os.path.join(self.cache_dir, 'luma.f32')
        want = dict(frames=self.n, names=self.names)
        if os.path.exists(meta_p) and os.path.exists(y_p):
            got = json.load(open(meta_p))
            if got.get('frames') == self.n and got.get('names') == self.names:
                self.h, self.w = got['h'], got['w']
                self._y = np.memmap(y_p, np.float32, 'r', shape=(self.n, self.h, self.w))
                return
        first = load16(os.path.join(self.path, self.names[0]))
        self.h, self.w = first.shape[:2]
        mm = np.memmap(y_p, np.float32, 'w+', shape=(self.n, self.h, self.w))
        for i, nm in enumerate(self.names):
            img = load16(os.path.join(self.path, nm)).astype(np.float32)
            mm[i] = (img @ BGR2Y) / LEVEL
        mm.flush()
        del mm
        json.dump(dict(frames=self.n, names=self.names, h=self.h, w=self.w), open(meta_p, 'w'))
        self._y = np.memmap(y_p, np.float32, 'r', shape=(self.n, self.h, self.w))

    def y(self, i):
        """Luma of frame i in 8 bit levels, float32, full resolution."""
        return np.asarray(self._y[i])

    def bgr(self, i):
        """Full colour frame i, uint16 BGR.

        Backed by a memmap built on first use. Decoding a 16 bit 1080p PNG costs a few hundred
        milliseconds, and the plate renderer asks for whichever frames its pixels chose as donors,
        which is tens of different frames for every output frame: decoding on demand made a 105
        frame shot take half an hour, essentially all of it in libpng.
        """
        if self._bgr is None:
            self._build_bgr_cache()
        return np.asarray(self._bgr[i])

    def _build_bgr_cache(self):
        p = os.path.join(self.cache_dir, 'bgr.u16')
        shape = (self.n, self.h, self.w, 3)
        if not os.path.exists(p) or os.path.getsize(p) != int(np.prod(shape)) * 2:
            mm = np.memmap(p, np.uint16, 'w+', shape=shape)
            for i, nm in enumerate(self.names):
                mm[i] = load16(os.path.join(self.path, nm))
            mm.flush()
            del mm
        self._bgr = np.memmap(p, np.uint16, 'r', shape=shape)

    def cadence(self):
        """Which frames are redraws.

        Anime is composited on ones, twos or threes. When the whole comp steps, consecutive
        frames differ only by grain, so the gap between held pairs and redraw pairs is a factor,
        not a threshold. The split is accepted only when the two groups separate by 2.5x or more;
        measured, cart-parallax separates by 14.7x and splits, while street-busy at 1.19x and
        long-pan at 1.03x do not and are correctly reported as being on ones.
        """
        d = np.array([float(np.abs(self.y(i + 1) - self.y(i)).mean()) for i in range(self.n - 1)])
        lo, hi = np.percentile(d, 20), np.percentile(d, 80)
        ratio = float(hi / max(lo, 1e-6))
        if ratio < 2.5:
            return np.ones(self.n, bool), ratio
        thr = np.sqrt(lo * hi)
        redraw = np.ones(self.n, bool)
        redraw[1:] = d > thr
        return redraw, ratio


def shift_int(img, dx, dy):
    """Integer translation with replicated edges. No resampling, so no interpolation loss."""
    return np.roll(np.roll(img, int(dy), axis=0), int(dx), axis=1)


def warp(img, dx, dy, interp=cv2.INTER_CUBIC):
    """Subpixel translation of a float32 image."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=interp,
                          borderMode=cv2.BORDER_REPLICATE)


def highpass(y, sigma=2.0):
    """Remove the painted low frequencies so matching keys on structure, not on brightness."""
    return y - cv2.GaussianBlur(y, (0, 0), sigma)
