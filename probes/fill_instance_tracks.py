#!/usr/bin/env python3
"""Bounded opaque-contour cleanup of explicitly prompted instance tracks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fill_masks(original, close_size=5):
    """Retain observed mask pixels; only fill holes and gaps not claimed by another instance."""
    original = np.asarray(original, dtype=bool)
    result = original.copy()
    counts = original.sum(axis=0)
    for j, mask in enumerate(original):
        if not mask.any():
            continue
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8)).astype(bool)
        filled = ndimage.binary_fill_holes(closed)
        others = counts > mask.astype(np.int16)
        result[j] |= filled & ~others
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--close-size", type=int, default=5)
    args = parser.parse_args()
    source_report_path = args.source / "report.json"
    source_hash = sha(source_report_path)
    report = json.loads(source_report_path.read_text())
    if not report["complete"] or args.close_size < 1 or args.close_size % 2 != 1:
        raise ValueError("Require complete source and odd positive close size")
    args.out.mkdir(parents=True, exist_ok=False)
    report.update(complete=False, source_report=str(source_report_path.resolve()), source_report_sha256=source_hash,
                  source_producer_sha256=report["script_sha256"], script_sha256=sha(__file__), frames=[],
                  mask_cleanup={"close_size": args.close_size, "operation": "Per-instance morphological closing and enclosed-hole filling; retain original foreground; newly filled pixels cannot overwrite any other original instance. This is an opaque-topology assumption, not measured alpha.",
                                "entrant_10_entry_control": "Sources 13..29 restricted to original image x>=1400, based on observed right-edge entry; this rejects the false old-lower-bear identity but cannot recover missed entrant pixels."})
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    colors = [(255,80,50),(70,240,70),(20,230,250),(230,60,240),(220,210,70),(70,130,250),(235,180,130),(140,240,200),(245,245,245),(80,180,230),(120,240,100),(220,100,220)]
    for entry in json.loads(source_report_path.read_text())["frames"]:
        index = entry["source_index"]
        source = args.source / f"source-{index:05d}" / "masks.npz"
        with np.load(source) as data:
            original, ids = data["masks"], data["object_ids"]
        if sha(source) != entry["mask_sha256"]:
            raise ValueError("Input mask hash changed")
        corrected = original.copy()
        match = np.flatnonzero(ids == 10)
        if 13 <= index < 30 and len(match):
            corrected[match[0], :, :1400] = False
        filled = fill_masks(corrected, args.close_size)
        directory = args.out / f"source-{index:05d}"
        directory.mkdir()
        np.savez_compressed(directory / "masks.npz", masks=filled, original_masks=original, object_ids=ids, source_index=index)
        report["frames"].append(dict(source_index=index, object_ids=ids.tolist(), pixels=filled.sum(axis=(1,2)).tolist(), added_pixels=(filled & ~original).sum(axis=(1,2)).tolist(), rejected_pixels=(original & ~filled).sum(axis=(1,2)).tolist(), overlap_pixels=int((filled.sum(axis=0)>1).sum()), mask_sha256=sha(directory / "masks.npz"), input_mask_sha256=entry["mask_sha256"]))
        if index in [1,16,30,50,75,99]:
            source_frame = Path(report["source_manifest"][index]["path"])
            image = cv2.imread(str(source_frame), cv2.IMREAD_UNCHANGED)
            if image.dtype == np.uint16:
                image = np.rint(image.astype(np.float32)/257).astype(np.uint8)
            overlay = image.copy()
            for mask, obj_id in zip(filled, ids):
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, colors[(int(obj_id)-1)%len(colors)], 2)
            cv2.imwrite(str(directory / "overlay.png"), overlay)
        print(f"source {index} added {int((filled & ~original).sum())} rejected {int((original & ~filled).sum())}", flush=True)
    report.update(complete=True, input_report_unchanged=sha(source_report_path)==source_hash, script_hash_unchanged=sha(__file__)==report["script_sha256"])
    (args.out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
