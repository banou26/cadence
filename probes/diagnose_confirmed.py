#!/usr/bin/env python3
"""Diagnose exact source-confirmed error patches from a saved real holdout run.

    ./py probes/diagnose_confirmed.py

The probe reuses saved algorithm camera/masks, checks the renderer code hash,
and compares observed donors under independent reference geometry. Reference
images and transforms enter diagnostics only. Individual crops retain uint16
precision; the labeled sheet and heatmaps are inspection previews.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath  # noqa: E402
from cadence.io import save16  # noqa: E402
from cadence.layers import LayeredRenderer, warp_image, warp_validity  # noqa: E402
from eval.real_layered import _camera_only, _image_strip, stable_regions  # noqa: E402
from tools.layered import load_frames  # noqa: E402


def diagnose(shot, run, frame, bounds, out, allow_renderer_change=False):
    """Reproduce one saved connected patch and report its rendering contributors."""
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((run / "report.json").read_text())
    actual_hash = hashlib.sha256((ROOT / "cadence/layers.py").read_bytes()).hexdigest()
    if actual_hash != report["code_sha256"]["cadence/layers.py"] and not allow_renderer_change:
        raise ValueError("renderer changed since saved measurement; choose a matching snapshot")
    frames, _ = load_frames(shot, report["size"][0], report["input_frames"])
    data = np.load(run / "analysis.npz")
    shape = tuple(data["screen_mask_shape"])
    masks = np.unpackbits(data["screen_masks"], axis=-1)[..., :shape[-1]].astype(bool)
    camera = CameraPath(data["even_camera"])
    reference = data["metric_reference_camera"]
    renderer = LayeredRenderer(frames[::2], camera, masks)
    index, time = frame // 2, frame / 2
    predicted = renderer.render(time)
    truth, left, right = frames[frame], frames[frame - 1], frames[frame + 1]
    error = np.abs(predicted - truth).mean(axis=2)
    recorded = next(row for row in report["rows"] if row["source_index"] == frame)
    np.testing.assert_allclose(error.mean(dtype=np.float64),
                               recorded["arms"]["layered"]["raw_full_frame"]["mae"], atol=1e-7)
    regions = stable_regions(truth, left, right, reference[frame], reference[frame - 1], reference[frame + 1])
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (regions["source_confirmed"] & (error > 10)).astype(np.uint8), connectivity=8)
    matching = np.flatnonzero(np.all(stats[:, :4] == np.asarray(bounds), axis=1))
    if len(matching) != 1:
        raise ValueError("requested connected patch was not reproduced")
    blob = labels == matching[0]
    layer = renderer.prepare(index)
    relative = camera.at(time) @ np.linalg.inv(camera.matrices[index])
    reference_left = warp_image(left, reference[frame] @ np.linalg.inv(reference[frame - 1]))
    reference_right = warp_image(right, reference[frame] @ np.linalg.inv(reference[frame + 1]))
    camera_only = _camera_only(left, camera, time)
    controls = {"source-left": left, "source-right": right, "camera-only": camera_only,
                "reference-left": reference_left, "reference-right": reference_right,
                "layered": predicted}
    source_donor = layer.donor[blob]
    moved_donor = warp_image(layer.donor.astype(np.float32), relative, nearest=True)[blob].astype(int)

    def distribution(values):
        names, counts = np.unique(values, return_counts=True)
        return {str(int(name)): int(count) for name, count in zip(names, counts)}

    result = dict(
        shot=str(shot), saved_run=str(run), source_frame=frame,
        blob_bounds=bounds, blob_pixels=int(blob.sum()), renderer_sha256=actual_hash,
        saved_renderer_sha256=report["code_sha256"]["cadence/layers.py"],
        renderer_change_authorized=allow_renderer_change,
        algorithm_relative_matrix=relative.tolist(),
        reference_relative_matrix=(reference[frame] @ np.linalg.inv(reference[frame - 1])).tolist(),
        region_counts={name: int((mask & blob).sum()) for name, mask in regions.items()},
        control_errors={name: dict(mae=float(np.abs(image - truth).mean(axis=2)[blob].mean()),
                                   maximum=float(np.abs(image - truth).mean(axis=2)[blob].max()))
                        for name, image in controls.items()},
        alpha=dict(mean=float(layer.alpha[blob].mean()), minimum=float(layer.alpha[blob].min()),
                   maximum=float(layer.alpha[blob].max()), above_half=int((layer.alpha[blob] > .5).sum())),
        screen_mask_pixels=int(masks[index][blob].sum()),
        source_background_donor_even_indices=distribution(source_donor),
        warped_background_donor_even_indices=distribution(moved_donor),
        source_inferred_pixels=int(layer.inferred[blob].sum()),
        warped_inferred_pixels=int((~warp_validity(~layer.inferred, relative) & blob).sum()),
        background_source_difference_mae=float(np.abs(layer.background - left).mean(axis=2)[blob].mean()),
    )
    x, y, w, h = bounds
    x0, y0 = max(0, x - 24), max(0, y - 16)
    x1, y1 = min(truth.shape[1], x + w + 24), min(truth.shape[0], y + h + 16)
    region = np.s_[y0:y1, x0:x1]
    for name, image in dict(truth=truth, **controls).items():
        save16(str(out / (name + ".png")), np.clip(np.rint(image[region] * 257), 0, 65535).astype(np.uint16))
    heat = cv2.applyColorMap(np.clip(error * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat[~regions["source_confirmed"]] = 0
    cv2.imwrite(str(out / "confirmed-error.png"), heat[region])
    cv2.imwrite(str(out / "alpha.png"), np.rint(layer.alpha[region] * 255).astype(np.uint8))
    cv2.imwrite(str(out / "component.png"), blob[region].astype(np.uint8) * 255)
    factor = max(1, int(np.ceil(180 / (x1 - x0))))

    def enlarged(image):
        return cv2.resize(image[region], None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)

    top = _image_strip([enlarged(truth), enlarged(predicted), enlarged(heat)],
                        ["Truth", "Layered", "Confirmed error x4"])
    bottom = _image_strip([enlarged(left), enlarged(camera_only), enlarged(reference_left)],
                           ["Source left", "Camera only", "Reference left"])
    cv2.imwrite(str(out / "diagnosis.jpg"), np.vstack([top, bottom]))
    (out / "diagnosis.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    """Inspect the currently recorded worst camera/world/screen error patches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-renderer-change", action="store_true",
                        help="allow documented metadata-only changes; reproduction checks still apply")
    args = parser.parse_args()
    cases = (("street-busy", "street-strict", 27, [148, 3, 25, 106]),
             ("market-pan", "market-strict", 19, [587, 269, 13, 30]),
             ("street-busy", "street-strict", 93, [496, 192, 35, 48]))
    for shot, run, frame, bounds in cases:
        result = diagnose(Path("work/shots") / shot, Path("work/real-layered") / run,
                          frame, bounds, Path("work/confirmed-diagnosis") / ("%s-f%05d" % (shot, frame)),
                          allow_renderer_change=args.allow_renderer_change)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
