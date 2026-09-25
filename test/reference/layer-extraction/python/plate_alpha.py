"""Observed-data alpha for native plates; never fill missing background artwork."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

def read_plate(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype not in (np.uint8, np.uint16) or image.ndim != 3 \
            or image.shape[2] not in (3, 4):
        raise ValueError(f'expected 8/16-bit BGR or BGRA plate: {path}')
    maximum = np.iinfo(image.dtype).max
    color = image[..., :3].astype(np.float32) / np.float32(maximum / 255)
    alpha = (image[..., 3].astype(np.float32) / np.float32(maximum)
             if image.shape[2] == 4 else np.ones(image.shape[:2], np.float32))
    return color * alpha[..., None], alpha


def sample_plate(color, alpha, x, y, height, width):
    """Resample premultiplied color and data coverage together, without hidden-RGB fringes."""
    yy, xx = np.indices((height, width), dtype=np.float32)
    mx, my = xx + np.float32(x), yy + np.float32(y)
    def sample(array):
        return cv2.remap(array, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return sample(color), sample(alpha)


def over_state(color, opacity, state, x, y):
    if state.dtype not in (np.uint8, np.uint16) or state.ndim != 3 or state.shape[2] != 4:
        raise ValueError('8/16-bit BGRA state required')
    height, width = opacity.shape
    sh, sw = state.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + sw), min(height, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    crop = state[y0-y:y1-y, x0-x:x1-x]
    maximum = np.iinfo(state.dtype).max
    alpha = crop[..., 3].astype(np.float32) / np.float32(maximum)
    rgb = crop[..., :3].astype(np.float32) / np.float32(maximum / 255)
    region = np.s_[y0:y1, x0:x1]
    color[region] = rgb * alpha[..., None] + color[region] * (1 - alpha[..., None])
    opacity[region] = alpha + opacity[region] * (1 - alpha)


def checkerboard(color, opacity):
    yy, xx = np.indices(opacity.shape)
    gray = np.where((xx // 12 + yy // 12) % 2, 208, 160).astype(np.float32)
    return color + gray[..., None] * (1 - opacity[..., None])


def transparent_plate(plate, contested, clear_seen):
    if plate.dtype != np.uint16 or plate.ndim != 3 or plate.shape[2] not in (3, 4):
        raise ValueError('16-bit BGR/BGRA plate required')
    if contested.dtype != np.bool_ or contested.shape != plate.shape[:2] \
            or clear_seen.dtype != np.int32 or clear_seen.shape != contested.shape \
            or np.any(clear_seen < -1):
        raise ValueError('plate-sized contested bool and clear_seen int32 evidence required')
    # Unmeasured contested pixels cannot be advertised as observed background either.
    unknown = contested & (clear_seen <= 0)
    result = np.empty((*plate.shape[:2], 4), np.uint16)
    result[..., :3] = plate[..., :3]
    result[..., 3] = plate[..., 3] if plate.shape[2] == 4 else 65535
    result[unknown] = 0
    return result, unknown


def mark_missing(directory):
    """Publish data-coverage alpha in place; artwork states and placements are never rewritten."""
    directory = Path(directory).resolve()
    scene_path = directory / 'layers.json'
    scene_bytes = scene_path.read_bytes()
    scene = json.loads(scene_bytes)
    plate_path = (directory / scene['plate']['file']).resolve()
    if plate_path.parent != directory:
        raise ValueError('plate must be inside extraction directory')
    evidence_path = directory / 'plate-evidence.npz'
    with np.load(evidence_path, allow_pickle=False) as evidence:
        contested, counts, spots = evidence['contested'], evidence['clear_seen'], evidence['spots']
    poses = np.asarray(scene['plate']['at'])
    if spots.shape != (scene['frames'], 2) or poses.shape != spots.shape \
            or not np.isfinite(spots).all() or not np.allclose(poses, spots, atol=.005001, rtol=0):
        raise ValueError('plate evidence and manifest camera poses differ')
    plate = cv2.imread(str(plate_path), cv2.IMREAD_UNCHANGED)
    if plate is None:
        raise ValueError('cannot read plate')
    rgba, unknown = transparent_plate(plate, contested, counts)
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.plate-', suffix='.png', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if not cv2.imwrite(str(temporary), rgba) or not np.array_equal(
                cv2.imread(str(temporary), cv2.IMREAD_UNCHANGED), rgba):
            raise ValueError('transparent plate did not round trip exactly')
        if scene_path.read_bytes() != scene_bytes:
            raise ValueError('manifest changed during alpha export')
        os.replace(temporary, plate_path)
    finally:
        temporary.unlink(missing_ok=True)
    report = dict(status='observed_background_alpha', plate=str(plate_path),
        transparent_pixels=int((rgba[..., 3] == 0).sum()),
        zero_clear_pixels=int((contested & (counts == 0)).sum()),
        unmeasured_contested_pixels=int((contested & (counts == -1)).sum()),
        one_to_nine_clear_pixels=int((contested & (counts >= 1) & (counts < 10)).sum()),
        rule='transparent where contested and clear_seen<=0; -1 is unmeasured, not zero observations',
        limitation='Coverage follows inferred layer masks, not ground truth. Nonzero alpha does not '
            'guarantee correct background separation; 1-9 clear views remain low confidence.',
        synthesized_pixels=0, foreground_and_manifest_unchanged=True,
        evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        plate_sha256=hashlib.sha256(plate_path.read_bytes()).hexdigest())
    (directory / 'plate-support.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layers', type=Path)
    args = parser.parse_args()
    report = mark_missing(args.layers)
    print(f"{report['transparent_pixels']} plate pixels marked transparent; no fill applied")
