#!/usr/bin/env python3
"""Independent full-ledger and selected native-pixel placement audit."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_video_motion import measure_patch, summarize_trace
from cadence.cels import TransformTrack


WINDOWS = [
    dict(name="early_left_head", group="left_rear_bear", first_source=1, last_source=3, roi=[320, 487, 100, 100]),
    dict(name="early_right_head", group="right_bear", first_source=1, last_source=3, roi=[1605, 586, 100, 100]),
    dict(name="early_caster_torso", group="hooded_caster", first_source=1, last_source=3, roi=[403, 722, 85, 100]),
    dict(name="late_central_head", group="central_human", first_source=73, last_source=75, roi=[804, 629, 70, 70]),
    dict(name="late_blond_head", group="foreground_blond_archer", first_source=49, last_source=51, roi=[1350, 430, 130, 165]),
]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_delta(motion, group, time, donor):
    desired = motion["desired_position_xy"][:, group]
    position = [np.interp(float(time), np.arange(len(desired)), desired[:, axis]) for axis in (0, 1)]
    return np.asarray(position) - motion["observed_position_xy"][donor, group]


def identity_collapse_candidates(producer, cameras):
    track = TransformTrack(np.arange(len(cameras)), cameras)
    rows = []
    for index, row in enumerate(producer["frame_ledger"]):
        if not row.get("placement_collapsed_to_source_warp", False):
            continue
        relative = track.at(float(Fraction(row["source_time"]))) @ np.linalg.inv(cameras[row["source"]])
        active = np.asarray(row["layer_active"], bool)
        deltas = np.asarray(row["layer_translations_xy"], float)[active]
        identity = np.allclose(relative, np.eye(3), rtol=0, atol=1e-10)
        zero_layers = bool(np.all(deltas == 0))
        rows.append(dict(output=index, source=row["source"], source_to_camera=relative.tolist(),
                         identity_camera=bool(identity), all_active_layer_deltas_zero=zero_layers,
                         eligible_for_exact_source_comparison=bool(identity and zero_layers)))
    return rows


def check_ledger(producer, motion):
    """Reject stale renderer tags, source resets, absent rows and nonfinite transforms."""
    ledger = producer["frame_ledger"]
    source_count = len(motion["observed_position_xy"])
    source_rate, output_rate = Fraction(producer["source_fps"]), Fraction(producer["output_fps"])
    expected_count = -(-(source_count * output_rate / source_rate).numerator //
                       (source_count * output_rate / source_rate).denominator)
    errors = []
    if producer.get("status") != "complete":
        errors.append("producer_not_complete")
    if len(ledger) != expected_count or producer.get("output_frames") != expected_count:
        errors.append("incomplete_output_ledger")
    if producer.get("legacy_video_fallback") is not False or producer.get("legacy_video_inputs") != []:
        errors.append("legacy_video_fallback_or_inputs_declared")
    if any(Path(path).suffix.lower() in [".mp4", ".mkv", ".mov", ".avi"] for path in producer.get("input_sha256", {})):
        errors.append("video_used_as_render_input")
    names = list(map(str, motion["group_names"]))
    layer_names = producer["layer_names"]
    if sorted(layer_names) != sorted(names) or len(set(layer_names)) != len(layer_names):
        errors.append("layer_identity_mismatch")
        return dict(status="failed", errors=errors, expected_frames=expected_count)
    max_error, active_rows, inactive_rows = 0., 0, 0
    for index, row in enumerate(ledger):
        time = min(index * source_rate / output_rate, Fraction(source_count - 1))
        donor = time.numerator // time.denominator
        if (row.get("output") != index or Fraction(row["source_time"]) != time or row.get("source") != donor
                or row.get("renderer") != "full_shot_layered" or row.get("legacy_video_fallback") is not False):
            errors.append(f"frame_{index}_clock_or_renderer_mismatch")
        if any(len(row.get(key, [])) != len(names) for key in ["layer_donors", "layer_translations_xy", "layer_active"]):
            errors.append(f"frame_{index}_incomplete_layers")
            continue
        for layer, name in enumerate(layer_names):
            active = row["layer_active"][layer]
            if type(active) is not bool or row["layer_donors"][layer] != donor:
                errors.append(f"frame_{index}_{name}_donor_or_activity_mismatch")
                continue
            expected = expected_delta(motion, names.index(name), time, donor) if active else np.zeros(2)
            actual = np.asarray(row["layer_translations_xy"][layer], float)
            if actual.shape != (2,) or not np.isfinite(actual).all() or not np.isfinite(expected).all():
                errors.append(f"frame_{index}_{name}_invalid_translation")
                continue
            difference = float(np.max(np.abs(actual - expected)))
            max_error = max(max_error, difference)
            active_rows += active
            inactive_rows += not active
            if difference > 1e-8:
                errors.append(f"frame_{index}_{name}_translation_mismatch")
    return dict(status="passed" if not errors else "failed", errors=errors, expected_frames=expected_count,
                checked_frames=len(ledger), active_layer_rows=active_rows, inactive_layer_rows=inactive_rows,
                maximum_declared_translation_error=max_error, scope="Provenance and applied transform arithmetic; not visual quality")


def audit(run, out):
    if out.exists():
        raise ValueError("Use a new audit output")
    report_path = run / "report.json"
    producer = json.loads(report_path.read_text())
    if producer.get("status") != "complete":
        raise ValueError("Full export must finish before the audit")
    for name, expected in producer["code_sha256"].items():
        if sha(run / "producer" / name) != expected:
            raise ValueError("Archived render producer differs from recorded code")
    placement_path = Path(producer["placement"]) / "placements.npz"
    if sha(placement_path) != producer["input_sha256"][str(placement_path.resolve())]:
        raise ValueError("Placement artifact changed")
    with np.load(placement_path) as data:
        motion = {name: data[name] for name in data.files}
    ledger_result = check_ledger(producer, motion)
    ledger = producer["frame_ledger"]
    cameras = None
    for path, expected in producer["input_sha256"].items():
        if Path(path).suffix != ".json":
            continue
        document = json.loads(Path(path).read_text())
        camera = document.get("camera")
        if isinstance(camera, dict) and "matrices" in camera:
            if sha(path) != expected:
                raise ValueError("Camera calibration changed")
            cameras = np.asarray(camera["matrices"], float)
            break
    if cameras is None:
        raise ValueError("No bound camera calibration for exact-source invariant audit")
    collapse_rows = identity_collapse_candidates(producer, cameras)
    identity_indices = {row["output"] for row in collapse_rows if row["eligible_for_exact_source_comparison"]}
    wanted = {i for i, row in enumerate(ledger) if any(window["first_source"] <= row["source"] <= window["last_source"] for window in WINDOWS)}
    wanted |= identity_indices
    video = run / "candidate-rgb8.mp4"
    video_hash = sha(video)
    if video_hash != producer["exports"][video.name]["file_sha256"]:
        raise ValueError("Video file differs from producer export")
    rate = Fraction(producer["output_fps"])
    decoded, digest, timestamp_failures = {}, hashlib.sha256(), []
    count = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        for i, frame in enumerate(container.decode(stream)):
            pixels = frame.to_ndarray(format="bgr24")
            digest.update(pixels.tobytes())
            if frame.pts is None or frame.pts * frame.time_base != i / rate:
                timestamp_failures.append(i)
            if i in wanted:
                decoded[i] = pixels.astype(np.float32)
            count += 1
    source_cache = {}
    def source(index):
        if index not in source_cache:
            item = producer["source_manifest"][index]
            raw = cv2.imread(str(Path(producer["source"]) / item["name"]), cv2.IMREAD_UNCHANGED)
            if raw is None or hashlib.sha256(raw.tobytes()).hexdigest() != item["pixel_sha256"]:
                raise ValueError("Original evaluation pixels differ from rendered source")
            source_cache[index] = raw.astype(np.float32) / 257
        return source_cache[index]
    identity_results = []
    for index in sorted(identity_indices):
        expected = np.rint(source(ledger[index]["source"])).astype(np.uint8)
        actual = decoded[index].astype(np.uint8)
        difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
        identity_results.append(dict(output=index, source=ledger[index]["source"],
                                     bit_exact=bool(np.array_equal(actual, expected)),
                                     changed_channel_values=int(np.count_nonzero(difference)),
                                     maximum_channel_error=int(difference.max())))
    windows = []
    names = list(map(str, motion["group_names"]))
    for window in WINDOWS:
        group = names.index(window["group"])
        layer = producer["layer_names"].index(window["group"])
        reference = source(window["first_source"])
        source_rows = [dict(source=n, **measure_patch(reference, source(n), window["roi"], search=(128, 48))) for n in range(window["first_source"], window["last_source"] + 1)]
        witnesses = {row["source"]: row for row in source_rows}
        video_rows = []
        for i in sorted(wanted):
            row = ledger[i]
            donor = row["source"]
            if not window["first_source"] <= donor <= window["last_source"]:
                continue
            measured = measure_patch(reference, decoded[i], window["roi"], search=(128, 48))
            expected = expected_delta(motion, group, Fraction(row["source_time"]), donor)
            item = dict(output=i, donor=donor, layer_active=row["layer_active"][layer], applied_translation_xy=row["layer_translations_xy"][layer], expected_donor_translation_xy=expected.tolist(), **measured)
            witness = witnesses[donor]
            if witness["status"] == measured["status"] == "measured":
                expected_from_reference = np.asarray(witness["displacement_xy"]) + expected
                item.update(expected_reference_displacement_xy=expected_from_reference.tolist(), translation_error_pixels=float(np.linalg.norm(np.asarray(measured["displacement_xy"]) - expected_from_reference)))
            video_rows.append(item)
        errors = [row["translation_error_pixels"] for row in video_rows if "translation_error_pixels" in row]
        complete = len(errors) == len(video_rows) and len(video_rows) >= 3
        windows.append(dict(**window, roi_used_for_rendering=False, source_witnesses=source_rows, video_witnesses=video_rows,
                            measurement=summarize_trace(source_rows, video_rows), measured_video_frames=len(errors), requested_video_frames=len(video_rows),
                            placement_agreement="passed" if complete and max(errors) <= .25 else "failed" if complete else "unobserved",
                            maximum_translation_error_pixels=max(errors) if errors else None))
    result = dict(quality_accepted=False, scope="Selected fixed native reference patches, never mask centroids. Ledger success does not prove artifact freedom; weak matches remain unobserved.",
                  ledger=ledger_result, video_decode=dict(frames=count, timestamp_failures=timestamp_failures, decoded_pixel_sha256=digest.hexdigest(),
                    matches_rendered_rgb=digest.hexdigest()==producer["exports"][video.name]["decoded_pixel_sha256"], full_count=count==producer["output_frames"]),
                  windows=windows, producer_report_sha256=sha(report_path), video_sha256=video_hash, placement_sha256=sha(placement_path),
                  exact_source_identity=dict(collapsed_geometry=collapse_rows, decoded_checks=identity_results,
                    all_checked_bit_exact=all(row["bit_exact"] for row in identity_results),
                    expected_endpoint_indices=[0, 248, 249, 250],
                    endpoints_checked=all(index in identity_indices for index in [0, 248, 249, 250])),
                  code_sha256={name:sha(ROOT / name) for name in ["probes/audit_full_battle_export.py", "probes/audit_video_motion.py", "probes/probe_rigid_cel.py"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    result = audit(args.run, args.out)
    print(json.dumps(dict(ledger=result["ledger"], windows=[{key:row[key] for key in ["name", "placement_agreement", "measured_video_frames", "requested_video_frames", "maximum_translation_error_pixels"]} for row in result["windows"]]), indent=2))
