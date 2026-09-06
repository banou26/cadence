#!/usr/bin/env python3
"""Explicitly prompted eight-instance SAM 2 native-source prototype, not automatic masks."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work/models/sam2"))
from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor


PROMPTS = [
    {"name": "left_rear_bear", "positive": [[367, 544], [590, 378], [320, 863], [309, 1024], [564, 1015], [151, 666]], "negative": [[421, 681], [436, 803], [443, 979], [515, 736], [126, 871], [155, 1000]]},
    {"name": "right_bear", "positive": [[1650, 651], [1746, 857], [1763, 1025], [1890, 700], [1418, 730]], "negative": [[1477, 819], [1430, 885], [1486, 1026], [1585, 885]]},
    {"name": "central_human", "positive": [[952, 665], [938, 792], [950, 1022], [1001, 888], [1072, 1025], [1158, 1061], [943, 633]], "negative": [[1114, 966], [1185, 978], [1161, 1015], [910, 609]]},
    {"name": "left_edge_human", "positive": [[95, 724], [126, 871], [155, 1000], [217, 689], [197, 766], [56, 810]], "negative": [[17, 720], [18, 934], [15, 1050], [151, 666], [291, 854]]},
    {"name": "left_edge_bear", "positive": [[17, 720], [18, 934], [15, 1050], [17, 817]], "negative": [[95, 724], [126, 871], [155, 1000], [56, 810], [70, 975]]},
    {"name": "hooded_caster", "positive": [[421, 681], [436, 803], [443, 979], [515, 736], [579, 696]], "negative": [[367, 544], [590, 378], [320, 863], [309, 1024], [564, 1015], [151, 666], [567, 741], [321, 734]]},
    {"name": "right_archer", "positive": [[1477, 819], [1430, 885], [1486, 1026], [1370, 952], [1250, 1024]], "negative": [[1650, 651], [1746, 857], [1763, 1025], [1418, 730], [1537, 874], [1320, 876], [1323, 1055]]},
    {"name": "lower_bear", "positive": [[1114, 966], [1185, 978], [1100, 1073], [1060, 924]], "negative": [[950, 1022], [1072, 1025], [1158, 1061], [1250, 1024], [1187, 856]]},
]
BACKGROUND_NEGATIVES = [[735, 900], [1280, 716], [1587, 473], [802, 487], [640, 467]]
COLORS = [(255, 80, 50), (70, 240, 70), (20, 230, 250), (230, 60, 240), (220, 210, 70), (70, 130, 250), (235, 180, 130), (140, 240, 200)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_source(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Not a native color image: {path}")
    if image.dtype == np.uint16:
        return np.rint(image.astype(np.float32) / 257).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(image.dtype)
    return image


class NativeFrames:
    def __init__(self, paths, image_size, gamma=1.0):
        self.paths = paths
        self.image_size = image_size
        self.cache = OrderedDict()
        self.gamma = gamma

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self.cache:
            rgb = read_source(self.paths[index])[:, :, ::-1]
            if self.gamma != 1:
                rgb = np.rint(255 * (rgb.astype(np.float32) / 255) ** self.gamma).astype(np.uint8)
            resized = np.array(Image.fromarray(rgb).resize((self.image_size, self.image_size)))
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255
            mean = torch.tensor([.485, .456, .406])[:, None, None]
            std = torch.tensor([.229, .224, .225])[:, None, None]
            self.cache[index] = (tensor - mean) / std
            while len(self.cache) > 3:
                self.cache.popitem(last=False)
        return self.cache[index]


def panels(image, masks, ids, output):
    overlay = image.copy()
    for mask, obj_id in zip(masks, ids):
        color = COLORS[(obj_id - 1) % len(COLORS)]
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        ys, xs = np.nonzero(mask)
        if len(xs):
            cv2.putText(overlay, f"{obj_id}: {PROMPTS[obj_id - 1]['name']}", (int(np.median(xs)), max(25, int(ys.min()) - 8)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    cv2.imwrite(str(output / "overlay.png"), overlay)
    for mask, obj_id in zip(masks, ids):
        rendered = (image.astype(np.float32) * .25).astype(np.uint8)
        rendered[mask] = image[mask]
        source_index = int(output.name.split("-")[-1])
        for seed in PROMPTS[obj_id - 1].get("seeds", [PROMPTS[obj_id - 1]]):
            if source_index == seed.get("frame", 1):
                for x, y in seed["positive"]:
                    cv2.drawMarker(rendered, (x, y), (50, 250, 50), cv2.MARKER_CROSS, 9, 1)
                for x, y in seed["negative"]:
                    cv2.drawMarker(rendered, (x, y), (30, 30, 250), cv2.MARKER_TILTED_CROSS, 9, 1)
        cv2.imwrite(str(output / f"instance-{obj_id:02d}.png"), rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "work/shots/street-busy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--last", type=int, default=11)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--precision", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--seed-mode", choices=["image", "video"], default="image")
    parser.add_argument("--model-gamma", type=float, default=1.0)
    parser.add_argument("--fill-seed-holes", action="store_true")
    args = parser.parse_args()
    global PROMPTS
    if args.prompts:
        PROMPTS = json.loads(args.prompts.read_text())
    if not PROMPTS or args.last < 1:
        raise ValueError("This manual prototype needs declared instances and at least two sources")
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = ROOT / "work/models/sam2.1_hiera_large.pt"
    source_paths = [args.source / f"f{i:05d}.png" for i in range(args.last + 1)]
    manifest = [{"index": i, "path": str(p.resolve()), "sha256": sha(p)} for i, p in enumerate(source_paths)]
    report = {"complete": False, "quality_accepted": False, "automatic": False, "scope": "Manual positive and negative source-1 point prompts; native source PNGs are read without JPEG encoding; model-only RGB8/1024 input conversion; original pixels are never replacement-generated.", "prompts": PROMPTS, "background_negative_points": BACKGROUND_NEGATIVES, "source_manifest": manifest, "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint), "script_sha256": sha(__file__), "torch": torch.__version__, "cuda": torch.version.cuda, "precision": args.precision, "gpu": torch.cuda.get_device_name(), "frames": []}
    report.update(seed_mode=args.seed_mode, model_gamma=args.model_gamma, fill_seed_holes=args.fill_seed_holes, seed_topology_assumption="Enclosed seed-mask holes filled as an opaque-ink prior" if args.fill_seed_holes else None)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    (args.out / "prompts.json").write_text(json.dumps(PROMPTS, indent=2))
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    start = time.monotonic()
    precision_context = torch.autocast("cuda", dtype=torch.bfloat16) if args.precision == "bfloat16" else nullcontext()
    with torch.inference_mode(), precision_context:
        predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(checkpoint), device="cuda", hydra_overrides_extra=["++model.fill_hole_area=0", "++model.non_overlap_masks=false", "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true", "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05", "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98", "++model.binarize_mask_from_pts_for_mem_enc=true"], apply_postprocessing=False)
        def loader(**kwargs):
            image = read_source(source_paths[0])
            return NativeFrames(source_paths, kwargs["image_size"], args.model_gamma), image.shape[0], image.shape[1]
        with patch("sam2.sam2_video_predictor.load_video_frames", loader):
            state = predictor.init_state(str(args.source), offload_video_to_cpu=True, offload_state_to_cpu=True)
        image_predictor = None
        if args.seed_mode == "image":
            image_predictor = SAM2ImagePredictor(predictor)
        ids, logits = None, None
        events = []
        for i, prompt in enumerate(PROMPTS):
            for seed in prompt.get("seeds", [prompt]):
                events.append((seed.get("frame", 1), i, seed))
        last_seed_frame = None
        for seed_frame, i, seed in sorted(events, key=lambda event: event[0]):
            if seed_frame > args.last:
                raise ValueError("A prompt is beyond --last")
            others = [other["positive"][0] for frame, j, other in events if frame == seed_frame and j != i]
            negatives = seed["negative"] + others + (BACKGROUND_NEGATIVES if seed_frame == 1 else [])
            points = np.asarray(seed["positive"] + negatives, np.float32)
            labels = np.array([1] * len(seed["positive"]) + [0] * len(negatives), np.int32)
            if image_predictor is None:
                _, ids, logits = predictor.add_new_points_or_box(state, frame_idx=seed_frame, obj_id=i + 1, points=points, labels=labels)
            else:
                if seed_frame != last_seed_frame:
                    seed_rgb = read_source(source_paths[seed_frame])[:, :, ::-1].copy()
                    if args.model_gamma != 1:
                        seed_rgb = np.rint(255 * (seed_rgb.astype(np.float32) / 255) ** args.model_gamma).astype(np.uint8)
                    image_predictor.set_image(seed_rgb)
                    last_seed_frame = seed_frame
                candidates, qualities, _ = image_predictor.predict(point_coords=points, point_labels=labels, multimask_output=True)
                selected = int(np.argmax(qualities))
                seed_mask = candidates[selected].astype(bool)
                if args.fill_seed_holes:
                    seed_mask = ndimage.binary_fill_holes(seed_mask)
                _, ids, logits = predictor.add_new_mask(state, frame_idx=seed_frame, obj_id=i + 1, mask=seed_mask)
                print(f"seed scores {qualities.tolist()} selected {selected}", flush=True)
            print(f"prompted {i + 1}: {PROMPTS[i]['name']} source {seed_frame}", flush=True)

        def save(index, object_ids, values):
            directory = args.out / f"source-{index:05d}"
            directory.mkdir(exist_ok=True)
            values = values[:, 0].float().cpu().numpy()
            masks = values > 0
            for j, obj_id in enumerate(object_ids):
                visible = PROMPTS[obj_id - 1].get("visible_range", [0, args.last])
                if not visible[0] <= index <= visible[1]:
                    masks[j] = False
            np.savez_compressed(directory / "masks.npz", masks=masks, object_ids=np.asarray(object_ids), source_index=index)
            if index in [0, 1, 4, 7, 10, 11, 16, 20, 25, 30, 50, 75, 99]:
                panels(read_source(source_paths[index]), masks, object_ids, directory)
            if index == 1:
                np.savez_compressed(directory / "logits.npz", logits=values.astype(np.float16), object_ids=np.asarray(object_ids))
            print(f"saved source {index}: {masks.sum(axis=(1, 2)).tolist()}", flush=True)
            return {"source_index": index, "object_ids": list(object_ids), "pixels": masks.sum(axis=(1, 2)).tolist(), "overlap_pixels": int((masks.sum(axis=0) > 1).sum()), "mask_sha256": sha(directory / "masks.npz")}

        for index, ids, logits in predictor.propagate_in_video(state, start_frame_idx=0):
            report["frames"].append(save(index, ids, logits))
    report["frames"].sort(key=lambda row: row["source_index"])
    report["complete"] = True
    report["seconds"] = time.monotonic() - start
    report["source_hashes_unchanged"] = all(sha(row["path"]) == row["sha256"] for row in manifest)
    report["script_hash_unchanged"] = sha(__file__) == report["script_sha256"]
    report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ["complete", "seconds", "source_hashes_unchanged", "script_hash_unchanged", "peak_gpu_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
