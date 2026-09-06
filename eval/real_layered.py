#!/usr/bin/env python3
"""Reconstruct omitted real source frames without exposing them to the algorithm.

    ./py eval/real_layered.py work/shots/market-pan work/real-layered/market --limit 40

Only even source frames enter camera estimation, segmentation, and rendering.
The omitted odd images are ground truth at photographed instants, not at 60 fps
instants. Raw errors include redraws that cannot be inferred from the inputs.
Stable-region diagnostics require truth to agree with BOTH input neighbors.
They use a separate reference camera for measurement only, never predicted
masks, output matching, output realignment, or an automatic PASS declaration.
Local color agreement does not prove layer identity: a correctly held drawing
can occupy world-agreement pixels when the omitted photograph redraws it.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath, estimate_camera  # noqa: E402
from cadence.layers import LayeredRenderer  # noqa: E402
from tools.layered import encoder, load_frames, preview  # noqa: E402


def stable_regions(truth, left, right, target_matrix, left_matrix, right_matrix,
                   agreement_threshold=3.0):
    """Find source-confirmed world and screen holds using both neighboring inputs.

    Each RGB channel must agree within ``agreement_threshold`` 8-bit levels.
    World tests align the neighbors using the independent reference camera;
    screen tests compare the photographed coordinates directly. Four disjoint
    regions distinguish exclusive world/screen evidence, ambiguous agreement,
    and unresolved pixels. Unresolved includes redraws, occlusion, grain, and
    reference-model errors, so it must not be labeled a semantic redraw mask.
    No reconstruction or predicted segmentation is accepted by this function.
    Scope names describe local color agreement, not verified layer identity or
    visibility timing. A missing redraw can leave world-agreement sky where a
    legitimate source-held drawing still belongs in the reconstruction.
    """
    h, w = truth.shape[:2]
    world_difference = np.zeros((h, w), np.float32)
    screen_difference = np.zeros((h, w), np.float32)
    valid = np.ones((h, w), bool)
    for neighbor, matrix in ((left, left_matrix), (right, right_matrix)):
        transform = target_matrix @ np.linalg.inv(matrix)
        aligned = cv2.warpAffine(neighbor, transform[:2], (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT)
        support = cv2.warpAffine(np.ones((h, w), np.float32), transform[:2], (w, h),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        support = cv2.erode((support > 0.999).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        valid &= support
        world_difference = np.maximum(world_difference, np.abs(truth - aligned).max(axis=2))
        screen_difference = np.maximum(screen_difference, np.abs(truth - neighbor).max(axis=2))
    world = valid & (world_difference <= agreement_threshold)
    screen = screen_difference <= agreement_threshold
    gray = cv2.cvtColor(preview(truth), cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 35, 80), np.ones((3, 3), np.uint8)).astype(bool)
    regions = {
        "raw_full_frame": np.ones((h, w), bool),
        "source_confirmed": world | screen,
        "stable_world": world,
        "stable_screen": screen,
        "stable_world_only": world & ~screen,
        "stable_screen_only": screen & ~world,
        "stable_both": world & screen,
        "unresolved_or_redraw": ~(world | screen),
        "truth_edge_band": edges,
        "stable_world_edges": world & edges,
        "stable_screen_edges": screen & edges,
        "unresolved_edges": ~(world | screen) & edges,
    }
    return regions


def error_statistics(error, mask):
    """Summarize every selected pixel, including strict tails and the worst error.

    ``error`` is finite nonnegative per-pixel mean absolute BGR error in 8-bit
    levels. Thresholds are strict greater-than comparisons at 3, 10, and 25.
    Empty scopes retain zero counts and return None for undefined statistics.
    No outlier is removed and none of these numbers declares visual success.
    """
    error, mask = np.asarray(error), np.asarray(mask, bool)
    if error.shape != mask.shape or error.ndim != 2:
        raise ValueError("error and scope must have matching two-dimensional shapes")
    if not np.isfinite(error).all() or np.any(error < 0):
        raise ValueError("pixel errors must be finite and nonnegative")
    values = error[mask]
    count = int(values.size)
    total = float(values.sum(dtype=np.float64))
    result = dict(pixels=count, error_sum=total, mae=total / count if count else None,
                  maximum_pixel_mae=float(values.max()) if count else None)
    for threshold in (3, 10, 25):
        over = int((values > threshold).sum())
        result["over_%d_pixels" % threshold] = over
        result["over_%d_fraction" % threshold] = over / count if count else None
    return result


def connected_error_blobs(error, source_confirmed_mask):
    """Measure 8-connected error patches within source-agreement pixels.

    The caller must supply a scope derived only from source observations. At
    >3 and >10 levels every component counts, including a single wrong pixel;
    no erosion, minimum size, or output-dependent scope adjustment is applied.
    Bounds describe the largest component as [x, y, width, height].
    These are discrepancies, not guaranteed artifacts: agreement alone cannot
    resolve layer identity or the timing of an omitted redraw.
    """
    error, mask = np.asarray(error), np.asarray(source_confirmed_mask, bool)
    if error.shape != mask.shape or error.ndim != 2:
        raise ValueError("error and source-confirmed scope must have matching shapes")
    if not np.isfinite(error).all() or np.any(error < 0):
        raise ValueError("pixel errors must be finite and nonnegative")
    result = {}
    for threshold in (3, 10):
        bad = (mask & (error > threshold)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
        components = count - 1
        largest = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))] if components else None
        result["over_%d" % threshold] = dict(
            components=components, pixels=int(bad.sum()),
            largest_blob_pixels=int(largest[cv2.CC_STAT_AREA]) if components else 0,
            largest_blob_bounds=largest[:4].tolist() if components else None)
    return result


def _reference_camera(frames, scale, path, progress):
    if path is None:
        return estimate_camera(frames, progress=progress), dict(
            source="independently estimated from full source for measurement only",
            known_ground_truth=False)
    path = Path(path)
    if path.is_dir():
        path = path / "motion.json"
    data = json.loads(path.read_text())
    positions = np.asarray(data["positions"], np.float64)
    if positions.ndim == 3:
        if len(positions) != 1:
            raise ValueError("reference motion must contain exactly one camera plane")
        positions = positions[0]
    if len(positions) < len(frames):
        raise ValueError("reference motion is shorter than the selected footage")
    camera = CameraPath.from_positions(positions[:len(frames)] * np.asarray(scale))
    return camera, dict(source=str(path), known_ground_truth=False,
                        note="preexisting reference motion, used only to select metric regions",
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _camera_only(image, camera, time_value):
    index = int(np.floor(time_value))
    matrix = camera.at(time_value) @ np.linalg.inv(camera.matrices[index])
    h, w = image.shape[:2]
    warped = cv2.warpAffine(image, matrix[:2], (w, h), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(warped, 0, 255).astype(np.float32)


def _image_strip(panels, labels, width=640):
    source_h, source_w = panels[0].shape[:2]
    panel_w = min(width, source_w)
    panel_h = int(round(source_h * panel_w / source_w)) // 2 * 2
    strip = np.full((panel_h + 32, panel_w * len(panels), 3), 22, np.uint8)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        left = i * panel_w
        strip[32:, left:left + panel_w] = cv2.resize(preview(panel), (panel_w, panel_h),
                                                     interpolation=cv2.INTER_AREA)
        cv2.putText(strip, label, (left + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (230, 230, 230), 1, cv2.LINE_AA)
    return strip


def _regions_overlay(truth, regions):
    colors = preview(truth).astype(np.float32) * 0.35
    for name, color in (("stable_world_only", (55, 190, 70)),
                        ("stable_screen_only", (230, 100, 50)),
                        ("stable_both", (140, 140, 140)),
                        ("unresolved_or_redraw", (75, 75, 235))):
        colors[regions[name]] += np.asarray(color) * 0.65
    return np.clip(colors, 0, 255)


def _crop_bounds(error, edge_mask, width=224, height=160):
    h, w = error.shape
    cw, ch = min(width, w), min(height, h)
    weighted = error * (0.2 + edge_mask.astype(np.float32))
    density = cv2.boxFilter(weighted, cv2.CV_32F, (cw, ch), normalize=False,
                            borderType=cv2.BORDER_CONSTANT)
    density[:ch // 2] = density[h - (ch - ch // 2):] = -1
    density[:, :cw // 2] = density[:, w - (cw - cw // 2):] = -1
    y, x = np.unravel_index(np.argmax(density), density.shape)
    x = min(max(int(x) - cw // 2, 0), w - cw)
    y = min(max(int(y) - ch // 2, 0), h - ch)
    return x, y, cw, ch


def run_evaluation(shot, out, width=640, limit=0, reference_motion=None):
    """Run native even-only reconstruction and persist real held-out diagnostics.

    The report contains full-frame and source-confirmed-region MAEs, pixel
    coverage, error tails, connected patches, known-source identity, reference-camera
    provenance, and code hashes. A silent 24 fps comparison shows original
    photographs beside source-hold and layered reconstructions. JPEG crops
    retain the worst edge-weighted errors, without hiding unresolved redraws.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    code_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                   ("cadence/camera.py", "cadence/segmentation.py", "cadence/layers.py",
                    "tools/layered.py", "eval/real_layered.py")}
    frames, scale = load_frames(shot, width, limit)
    if len(frames) < 3:
        raise ValueError("at least three source frames are required")
    n, h, w = frames.shape[:3]
    kept_indices = np.arange(0, n, 2)
    source = frames[::2]
    held_indices = np.arange(1, kept_indices[-1], 2)
    print("Loaded %d real frames %dx%d: %d kept, %d held out" %
          (n, w, h, len(kept_indices), len(held_indices)), flush=True)

    def progress(stage):
        def update(i, total):
            if i % 10 == 0 or i == total - 1 or i == total:
                print("%s %d/%d (%.1fs)" % (stage, i, total, time.perf_counter() - started), flush=True)
        return update

    camera = estimate_camera(source, progress=progress("Even-only camera"))
    print("Even-only segmentation", flush=True)
    last_progress = [0.0]

    def layer_progress(index, row):
        now = time.perf_counter()
        if now - last_progress[0] >= 3 or index % 10 == 0:
            print("Layer analysis %s (%.1fs)" % (row, now - started), flush=True)
            last_progress[0] = now

    renderer = LayeredRenderer(source, camera, progress=layer_progress)
    print("Independent reference camera for metric regions", flush=True)
    reference, reference_info = _reference_camera(frames, scale, reference_motion,
                                                  progress("Metric reference camera"))
    report = dict(
        input=str(shot), input_frames=n, size=[w, h], kept_source_indices=kept_indices.tolist(),
        held_out_source_indices=held_indices.tolist(),
        unscored_trailing_source_indices=list(range(int(kept_indices[-1]) + 1, n)),
        agreement_threshold=3.0, error_units="8-bit BGR levels", code_sha256=code_hashes,
        error_definition="per-pixel mean absolute error over BGR channels",
        visible_error_thresholds=[3, 10, 25], blob_connectivity=8, blob_minimum_pixels=1,
        error_blobs_interpretation="Local source-agreement discrepancies, not guaranteed artifacts or an acceptance verdict",
        scope="real photographed odd instants reconstructed from even images only",
        limitations=[
            "Omitted drawings can have unknown timing or be absent from both inputs.",
            "Stable diagnostics are conditional on both-neighbor agreement under an estimated reference.",
            "Local color agreement does not establish layer identity or occlusion timing; a legitimate held drawing can occupy world-agreement pixels when an omitted frame redraws it.",
            "Raw and unresolved errors remain reported; no output is excused for resembling a neighbor.",
            "This evaluates 12-to-24 fps reconstruction, not unknown real 60 fps ground truth.",
        ], reference_camera=reference_info, algorithm_camera=camera.to_dict(),
        segmentation=renderer.segmentation, arms={}, rows=[], source_confirmed_error_blobs={})
    totals = {name: {} for name in ("source_hold", "camera_only", "layered")}
    known_max, known_equal = 0.0, True
    worst = []
    comparison = encoder(out / "comparison.mp4", (min(640, w) * 3,
                                                    int(round(h * min(640, w) / w)) // 2 * 2 + 32),
                         "24000/1001")
    try:
        for index in range(int(kept_indices[-1]) + 1):
            current = index // 2
            timestamp = index / 2.0
            truth = frames[index]
            rendered, info = renderer.render(timestamp, return_info=True)
            held = source[current]
            if index % 2 == 0:
                maximum = float(np.abs(rendered - source[current]).max())
                known_max = max(known_max, maximum)
                known_equal &= np.array_equal(rendered, source[current])
            else:
                camera_output = _camera_only(held, camera, timestamp)
                regions = stable_regions(truth, frames[index - 1], frames[index + 1],
                                         reference.matrices[index], reference.matrices[index - 1],
                                         reference.matrices[index + 1])
                row = dict(source_index=index, regions={key: int(mask.sum()) for key, mask in regions.items()},
                           arms={}, render_diagnostics=info, source_confirmed_error_blobs={})
                for name, result in (("source_hold", held), ("camera_only", camera_output),
                                     ("layered", rendered)):
                    error = np.abs(result - truth).mean(axis=2)
                    row["arms"][name] = {}
                    for region_name, mask in regions.items():
                        stats = error_statistics(error, mask)
                        entry = totals[name].setdefault(region_name, [0.0, 0, 0, 0, 0, 0.0])
                        entry[0] += stats["error_sum"]
                        entry[1] += stats["pixels"]
                        for slot, threshold in enumerate((3, 10, 25), 2):
                            entry[slot] += stats["over_%d_pixels" % threshold]
                        entry[5] = max(entry[5], stats["maximum_pixel_mae"] or 0)
                        row["arms"][name][region_name] = stats
                    row["source_confirmed_error_blobs"][name] = {
                        scope: connected_error_blobs(error, regions[scope])
                        for scope in ("source_confirmed", "stable_world", "stable_screen")}
                corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]])
                predicted_matrix = camera.at(timestamp)
                ref_matrix = reference.matrices[index] @ np.linalg.inv(reference.matrices[0])
                discrepancy = np.linalg.norm(corners @ predicted_matrix[:2].T - corners @ ref_matrix[:2].T,
                                             axis=1)
                row["camera_vs_reference_corner_mean_px"] = float(discrepancy.mean())
                row["camera_vs_reference_corner_max_px"] = float(discrepancy.max())
                report["rows"].append(row)
                error = np.abs(rendered - truth).mean(axis=2)
                key = float((error * (0.2 + regions["truth_edge_band"])).mean())
                if len(worst) < 6 or key > worst[-1][0]:
                    worst.append((key, index, truth.copy(), held.copy(), camera_output,
                                  rendered.copy(), error, regions))
                    worst.sort(key=lambda item: item[0], reverse=True)
                    worst = worst[:6]
            comparison.stdin.write(_image_strip(
                [truth, held, rendered], ["Photographed truth", "Even-source hold", "Layered from evens"]
            ).tobytes())
            if index % 10 == 1:
                latest = report["rows"][-1]
                print("Held-out f%05d raw MAE hold %.3f / camera %.3f / layered %.3f (%.1fs)" %
                      (index, *(latest["arms"][name]["raw_full_frame"]["mae"] for name in totals),
                       time.perf_counter() - started), flush=True)
    finally:
        comparison.stdin.close()
        code = comparison.wait()
    if code:
        raise RuntimeError("comparison encoder failed: %s" % code)
    full_pixels = len(held_indices) * h * w
    for name, regions in totals.items():
        report["arms"][name] = {}
        for region, (total, count, over3, over10, over25, maximum) in regions.items():
            stats = dict(mae=total / count if count else None, pixels=count, coverage=count / full_pixels,
                         maximum_pixel_mae=maximum if count else None)
            for threshold, over in ((3, over3), (10, over10), (25, over25)):
                stats["over_%d_pixels" % threshold] = over
                stats["over_%d_fraction" % threshold] = over / count if count else None
            candidates = [dict(source_index=row["source_index"], **row["arms"][name][region])
                          for row in report["rows"] if row["arms"][name][region]["pixels"]]
            stats["worst_frames"] = sorted(candidates, key=lambda row:
                (row["over_10_pixels"], row["over_3_pixels"], row["maximum_pixel_mae"]), reverse=True)[:5]
            report["arms"][name][region] = stats
        report["source_confirmed_error_blobs"][name] = {}
        for scope in ("source_confirmed", "stable_world", "stable_screen"):
            scoped = {}
            for threshold in (3, 10):
                label = "over_%d" % threshold
                candidates = [dict(source_index=row["source_index"],
                                   **row["source_confirmed_error_blobs"][name][scope][label])
                              for row in report["rows"]]
                ranked = sorted(candidates, key=lambda row:
                    (row["largest_blob_pixels"], row["pixels"]), reverse=True)
                scoped[label] = dict(total_pixels=sum(row["pixels"] for row in candidates),
                                     total_components=sum(row["components"] for row in candidates),
                                     largest_blob_pixels=ranked[0]["largest_blob_pixels"] if ranked else 0,
                                     worst_frames=[row for row in ranked if row["pixels"]][:5])
            report["source_confirmed_error_blobs"][name][scope] = scoped
    report["source_reconstruction"] = dict(timestamps_checked=len(kept_indices),
                                           max_error=known_max, bit_identical=bool(known_equal))
    report["layers"] = renderer.diagnostics
    report["seconds"] = time.perf_counter() - started
    report["worst_edge_error_frames"] = [item[1] for item in worst]
    for _, index, truth, held, camera_output, rendered, error, regions in worst:
        panels = [truth, held, camera_output, rendered, np.repeat((error * 5)[:, :, None], 3, axis=2)]
        labels = ["Truth f%05d" % index, "Source hold", "Camera only", "Layered", "Absolute error x5"]
        sheet = _image_strip(panels, labels, width=480)
        cv2.imwrite(str(out / ("comparison-f%05d.jpg" % index)), sheet)
        x, y, cw, ch = _crop_bounds(error, regions["truth_edge_band"])
        crop = _image_strip([p[y:y + ch, x:x + cw] for p in panels], labels)
        cv2.imwrite(str(out / ("boundary-crop-f%05d.jpg" % index)), crop)
        overlay = _image_strip([truth, _regions_overlay(truth, regions)],
                               ["Photographed truth", "World green / screen blue / unresolved red"])
        cv2.imwrite(str(out / ("scope-f%05d.jpg" % index)), overlay)
    np.savez_compressed(out / "analysis.npz", even_camera=camera.matrices,
                        metric_reference_camera=reference.matrices,
                        kept_source_indices=kept_indices, held_out_source_indices=held_indices,
                        screen_masks=np.packbits(renderer.masks, axis=-1),
                        screen_mask_shape=renderer.masks.shape)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, arm in report["arms"].items():
        print("%s: %s" % (name, ", ".join("%s %.4f (%0.1f%%)" %
              (key, arm[key]["mae"], arm[key]["coverage"] * 100) for key in
              ("raw_full_frame", "stable_world_only", "stable_screen_only", "unresolved_or_redraw")
              if arm[key]["mae"] is not None)), flush=True)
    print("Source identity: %s; artifacts %s; %.1fs" %
          (report["source_reconstruction"], out, report["seconds"]), flush=True)
    return report


def main():
    """Run real footage held-out evaluation and save its independent evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reference-motion", type=Path)
    args = parser.parse_args()
    if args.width < 32 or args.limit < 0:
        parser.error("width must be at least 32 and limit cannot be negative")
    run_evaluation(args.shot, args.out, args.width, args.limit, args.reference_motion)


if __name__ == "__main__":
    main()
