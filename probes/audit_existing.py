"""Measure what the archived holdout gate excludes without rebuilding its outputs."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.shot import Shot, warp


def inspect(tag, frames):
    """Report independent full-frame errors and the archived gate's scoring area."""
    shot = Shot(f"work/shots/{tag}")
    root = Path(f"work/eval/holdout/{tag}")
    pos = np.asarray(json.loads(Path(f"work/motion/{tag}/motion.json").read_text())["positions"][0])
    report = json.loads((root / "report.json").read_text())
    z = np.load(root / "mosaic/mosaic.npz")
    hz = np.load(root / "mosaic/hold.npz")
    masks = np.unpackbits(z["masks"], axis=-1)[..., :shot.w].astype(bool)
    paste = np.unpackbits(hz["paste"], axis=-1)[..., :shot.w].astype(bool)
    inside = np.zeros((shot.h, shot.w), bool)
    inside[48:-48, 48:-48] = True
    for k in frames:
        recon16 = cv2.imread(str(root / "recon" / f"o{k:05d}.png"), cv2.IMREAD_UNCHANGED)
        recon = recon16.astype(np.float32) @ np.array([.0722, .7152, .2126], np.float32) / 257
        truth = shot.y(k)
        i0 = k // 2
        cam = (pos[2 * i0] + pos[2 * i0 + 2]) / 2 if k % 2 else pos[k]
        aligned = warp(recon, *(pos[k] - cam))
        thr = report["thr"]
        judged = np.zeros_like(inside)
        for j in ((k - 1, k + 1) if k % 2 else (k,)):
            judged |= np.abs(truth - warp(shot.y(j), *(pos[k] - pos[j]))) <= thr
        judged = cv2.erode(judged.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
        step = np.linalg.norm(pos[min(k + 1, shot.n - 1)] - pos[max(k - 1, 0)]) / 2 + 2
        rad = 2 * (int(np.ceil(step)) + 8) + 1
        own = paste[i0].copy()
        for j in (i0 - 1, i0, i0 + 1):
            if 0 <= j < len(masks):
                d = cam - pos[j * 2]
                own |= np.roll(np.roll(masks[j], round(d[1]), axis=0), round(d[0]), axis=1)
        own = cv2.dilate(own.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad, rad))).astype(bool)
        diff = np.abs(truth - aligned)
        smoothed_diff = np.abs(cv2.GaussianBlur(truth, (0, 0), 1) - cv2.GaussianBlur(aligned, (0, 0), 1))
        keep = judged & ~own & inside
        bad = (diff > thr) & inside
        row = next(r for r in report["rows"] if r["k"] == k)
        print(json.dumps(dict(tag=tag, k=k, score_area_fraction=float(keep.sum() / inside.sum()),
                              mask_excluded_fraction=float((own & inside).sum() / inside.sum()),
                              bad_pixels_full=int(bad.sum()), bad_pixels_excluded=int((bad & ~keep).sum()),
                              full_mae=float(diff[inside].mean()), full_denoised_mae=float(smoothed_diff[inside].mean()),
                              gate_mae=row["mae"], gate_artifact_pixels=row["art"],
                              strict_seen_frame=k % 2 == 0)))


if __name__ == "__main__":
    inspect("street-busy", (0, 1, 30, 31, 70, 71))
    inspect("market-pan", (0, 1, 80, 81, 110, 111))
