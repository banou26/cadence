"""Frame IO. One rule, and it is not optional.

Source frames are 16 bit RGB PNG. PIL SILENTLY TRUNCATES those to 8 bit on load: it returns a
uint8 array, with no warning and no error, so code that uses PIL looks like it works and quietly
throws away half the precision the extraction went to the trouble of preserving. Verified on
work/shots/market-pan/f00000.png, which has PNG bitdepth 16 and 61192 distinct green levels while
PIL reports mode RGB, dtype uint8, range 0 to 255.

So: every read of frame data in this project goes through load16 here, which uses cv2 with
IMREAD_UNCHANGED. Arrays are uint16 BGR, 0 to 65535, shape (H, W, 3).
"""
import os

import cv2
import numpy as np


def frame_names(shot_dir):
    return sorted(f for f in os.listdir(shot_dir) if f.endswith('.png'))


def frame_paths(shot_dir):
    return [os.path.join(shot_dir, f) for f in frame_names(shot_dir)]


def load16(path):
    """uint16 BGR, (H, W, 3). Raises rather than returning a truncated or missing image."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError('cannot read %s' % path)
    if img.dtype != np.uint16:
        raise ValueError('%s is %s, expected uint16: frames must stay 16 bit' % (path, img.dtype))
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError('%s has shape %s, expected (H, W, 3)' % (path, img.shape))
    return img


def save16(path, img):
    if img.dtype != np.uint16:
        raise ValueError('refusing to save %s as 16 bit: array is %s' % (path, img.dtype))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if not cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise IOError('cannot write %s' % path)


def load_gray32(path):
    """Luma as float32 in [0,1], from the full 16 bit data."""
    return cv2.cvtColor(load16(path).astype(np.float32) / 65535.0, cv2.COLOR_BGR2GRAY)


def to8(img16):
    """For preview only. Never feed the result back into measurement."""
    return (img16 >> 8).astype(np.uint8)
