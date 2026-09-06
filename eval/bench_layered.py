#!/usr/bin/env python3
"""Run automatic layered interpolation against independent synthetic truth.

    ./py eval/bench_layered.py --nframes 12 --out work/layered-benchmark
    ./py eval/bench_layered.py --camera similarity --jpeg-quality 85 --oracle

The automatic arm receives source images only. Optional oracle arms use known
camera geometry or masks and are reported separately as diagnostic experiments.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.camera import CameraPath, estimate_camera  # noqa: E402
from cadence.layers import LayeredRenderer  # noqa: E402
from cadence.segmentation import segment_screen  # noqa: E402
from eval.layered_fixture import (  # noqa: E402
    FixtureConfig, LayeredFixture, evaluate_outputs, render_baseline, save_contact_sheet,
)


def mask_scores(actual, expected):
    """Return pooled and per-source binary precision, recall, and intersection/union.

    Empty predictions have zero precision when positives exist. A mutually
    empty prediction and target score one. The target is known screen alpha
    above 0.5, including thin appendages and occlusion boundaries.
    """
    actual, expected = np.asarray(actual, bool), np.asarray(expected, bool)
    if actual.shape != expected.shape or actual.ndim != 3:
        raise ValueError("mask stacks must have matching (N,H,W) shapes")

    def one(prediction, truth):
        tp = int((prediction & truth).sum())
        fp = int((prediction & ~truth).sum())
        fn = int((~prediction & truth).sum())
        return dict(precision=tp / (tp + fp) if tp + fp else float(not fn),
                    recall=tp / (tp + fn) if tp + fn else 1.0,
                    iou=tp / (tp + fp + fn) if tp + fp + fn else 1.0,
                    true_positive_pixels=tp, false_positive_pixels=fp,
                    false_negative_pixels=fn)

    result = one(actual, expected)
    result["per_source"] = [dict(frame=i, **one(a, b))
                            for i, (a, b) in enumerate(zip(actual, expected))]
    return result


def camera_scores(fixture, camera):
    """Measure reference-to-screen corner error at inputs and output instants.

    Ground truth is the fixture's analytic camera, independently evaluated at
    each time. Errors are distances in output pixels, not photometric fit scores.
    """
    corners = np.array([[0, 0, 1], [fixture.width - 1, 0, 1],
                        [0, fixture.height - 1, 1], [fixture.width - 1, fixture.height - 1, 1]])
    result = {}
    for name, times in (("source", fixture.source_times), ("output", fixture.output_times)):
        errors = []
        for t in times:
            actual = corners @ camera.at(float(t))[:2].T
            truth = corners @ fixture.camera_matrix(float(t)).T
            errors.append(np.linalg.norm(actual - truth, axis=1))
        errors = np.asarray(errors)
        result[name] = dict(mean_px=float(errors.mean()), p95_px=float(np.percentile(errors, 95)),
                            max_px=float(errors.max()), per_frame_max_px=errors.max(axis=1).tolist())
    return result


def _render_arm(fixture, source, camera, masks, segmentation):
    start = time.perf_counter()
    renderer = LayeredRenderer(source, camera, masks)
    frames, info = [], []
    for t in fixture.output_times:
        frame, diagnostic = renderer.render(float(t), return_info=True)
        frames.append(frame)
        info.append(dict(time=float(t), **diagnostic))
    frames = np.stack(frames)
    source_outputs = np.stack([renderer.render(float(t)) for t in fixture.source_times])
    seconds = time.perf_counter() - start
    scores = evaluate_outputs(fixture, frames, source_outputs=source_outputs)
    scores["render_seconds"] = seconds
    scores["source_timestamps_checked"] = len(source_outputs)
    scores["source_bit_identity"] = bool(np.array_equal(source_outputs, source))
    scores["render_diagnostics"] = info
    scores["layer_diagnostics"] = renderer.diagnostics
    scores["segmentation_diagnostics"] = segmentation
    return frames, scores


def _mask_sheet(path, fixture, source, actual, expected):
    truth = source.copy()
    prediction = source.copy()
    error = source.copy() * 0.55
    truth[expected] = 0.5 * truth[expected] + np.array([20, 230, 80]) * 0.5
    prediction[actual] = 0.5 * prediction[actual] + np.array([20, 230, 80]) * 0.5
    error[actual & ~expected] = (40, 40, 255)
    error[~actual & expected] = (255, 100, 40)
    save_contact_sheet(path, fixture, {"true screen support": truth,
                                      "estimated screen support": prediction,
                                      "FP red / FN blue": error}, fixture.source_times)


def _comparison_video(path, fixture, variants):
    from tools.layered import encoder, preview

    w, h = fixture.width, fixture.height
    names = ('truth', 'hold', 'flow', 'layered automatic')
    process = encoder(path, (2 * w, 2 * (h + 28)), fixture.config.output_fps)
    try:
        for i in range(len(fixture.output_times)):
            canvas = np.full((2 * (h + 28), 2 * w, 3), 22, np.uint8)
            for cell, name in enumerate(names):
                x, y = (cell % 2) * w, (cell // 2) * (h + 28)
                pixels = variants[name][i]
                if pixels.dtype == np.uint16:
                    pixels = pixels.astype(np.float32) / 257
                canvas[y + 28:y + 28 + h, x:x + w] = preview(pixels)
                cv2.putText(canvas, name, (x + 8, y + 19), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (230, 230, 230), 1, cv2.LINE_AA)
            process.stdin.write(canvas.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError('benchmark video encoding failed')


def run_benchmark(config, out, oracle=False):
    """Run and persist the native benchmark, returning its JSON-compatible report.

    Automatic scores are under ``arms``. Known-camera/mask experiments, enabled
    by ``oracle``, live under ``oracle_diagnostics`` and in a separate sheet.
    Every layered arm checks all original timestamps, including those omitted
    by the regular 60 fps grid. Source-code hashes identify measured revisions.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fixture = LayeredFixture(config)
    source = fixture.source_frames.astype(np.float32) / 257.0
    truth_masks = np.stack([fixture.render(t).screen_alpha > 0.5 for t in fixture.source_times])
    truth = fixture.ground_truth()
    report = {
        "config": asdict(config), "units": "MAE in 8-bit BGR levels; geometric error in pixels",
        "automatic_camera_model": "similarity",
        "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                        ("cadence/camera.py", "cadence/segmentation.py", "cadence/layers.py",
                         "eval/layered_fixture.py", "eval/bench_layered.py")},
        "arms": {}, "oracle_diagnostics": {},
    }
    variants = {"truth": truth}
    for mode in ("hold", "crossfade", "flow"):
        start = time.perf_counter()
        frames = render_baseline(fixture, mode=mode)
        seconds = time.perf_counter() - start
        sources = render_baseline(fixture, fixture.source_times, mode)
        report["arms"][mode] = evaluate_outputs(fixture, frames, source_outputs=sources)
        report["arms"][mode].update(render_seconds=seconds, source_timestamps_checked=len(sources),
                                    source_bit_identity=bool(np.array_equal(sources, fixture.source_frames)))
        variants[mode] = frames
    start = time.perf_counter()
    camera = estimate_camera(source)
    camera_seconds = time.perf_counter() - start
    start = time.perf_counter()
    masks, segmentation = segment_screen(source, camera)
    segmentation_seconds = time.perf_counter() - start
    print("estimated camera %.2fs, segmentation %.2fs" % (camera_seconds, segmentation_seconds), flush=True)
    frames, scores = _render_arm(fixture, source, camera, masks, segmentation)
    scores.update(camera_seconds=camera_seconds, segmentation_seconds=segmentation_seconds,
                  mask=mask_scores(masks, truth_masks), camera=camera_scores(fixture, camera))
    scores["total_seconds"] = camera_seconds + segmentation_seconds + scores["render_seconds"]
    report["arms"]["layered"] = scores
    report["estimated_camera"] = camera.to_dict()
    variants["layered automatic"] = frames
    save_contact_sheet(out / "automatic-contact-sheet.jpg", fixture, variants)
    _comparison_video(out / 'comparison.mp4', fixture, variants)
    _mask_sheet(out / "mask-contact-sheet.jpg", fixture, source, masks, truth_masks)
    np.savez_compressed(out / "automatic.npz", output=frames, output_times=fixture.output_times,
                        screen_masks=masks, camera_matrices=camera.matrices)
    if oracle:
        matrices = np.repeat(np.eye(3)[None], config.nframes, axis=0)
        matrices[:, :2] = np.stack([fixture.camera_matrix(t) for t in fixture.source_times])
        known_camera = CameraPath.from_matrices(matrices)
        start = time.perf_counter()
        known_camera_masks, known_camera_segmentation = segment_screen(source, known_camera)
        known_segmentation_seconds = time.perf_counter() - start
        oracle_variants = {"truth": truth, "layered automatic": frames}
        arms = (("oracle_camera", known_camera, known_camera_masks, known_camera_segmentation),
                ("oracle_masks", camera, truth_masks, []),
                ("oracle_camera_masks", known_camera, truth_masks, []))
        for name, path, support, diagnostic in arms:
            print("rendering diagnostic %s" % name, flush=True)
            rendered, result = _render_arm(fixture, source, path, support, diagnostic)
            result.update(mask=mask_scores(support, truth_masks), camera=camera_scores(fixture, path))
            if name == "oracle_camera":
                result["segmentation_seconds"] = known_segmentation_seconds
            report["oracle_diagnostics"][name] = result
            oracle_variants[name] = rendered
        save_contact_sheet(out / "oracle-contact-sheet.jpg", fixture, oracle_variants)
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    """Run configurable automatic and optional oracle benchmark arms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nframes", type=int, default=18)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--noise", type=float, default=1.2)
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--camera", choices=("translation", "similarity"), default="translation")
    parser.add_argument("--out", type=Path, default=Path("work/layered-benchmark"))
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    report = run_benchmark(FixtureConfig(nframes=args.nframes, seed=args.seed, noise_sigma=args.noise,
                                        jpeg_quality=args.jpeg_quality, camera=args.camera),
                           args.out, args.oracle)
    keys = ("all_mae", "background_mae", "boundary_mae", "pose_change_mae",
            "source_reconstruction_max", "render_seconds")
    for group in ("arms", "oracle_diagnostics"):
        print(group)
        for name, scores in report[group].items():
            print("  %s: %s" % (name, ", ".join("%s=%.4f" % (key, scores[key])
                                                for key in keys if scores.get(key) is not None)))
    print("artifacts: %s" % args.out)


if __name__ == "__main__":
    main()
