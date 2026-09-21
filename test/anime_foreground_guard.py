"""Bounded automatic anime foreground prior, used only as a possible recovery veto."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.probe_anime_matte import MODEL_SHA256, digest, load_official_model
from reconstruct import view_of


def run(shot, index, output, size=1024):
    shot, output = Path(shot).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink() or index < 0 or size < 32:
        raise ValueError('fresh output, nonnegative source index, and valid network size required')
    source = shot/f'f{index:05d}.png'
    repo, checkpoint = ROOT/'work/models/anime-segmentation', ROOT/'work/models/anime-isnetis.ckpt'
    if digest(checkpoint) != MODEL_SHA256:
        raise ValueError('local checkpoint differs from pinned official model')
    bindings = {str(path): digest(path) for path in [source, checkpoint, Path(__file__),
        ROOT/'probes/probe_anime_matte.py', repo/'inference.py', repo/'model/isnet.py', repo/'export.py']}
    original = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if original is None or original.dtype != np.uint16 or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('native 16-bit BGR source required')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    bgr = np.clip(np.rint(original.astype(np.float32)/257.), 0, 255).astype(np.uint8)
    started = time.perf_counter()
    model, get_mask, model_info = load_official_model(repo, checkpoint)
    loaded = time.perf_counter()
    with torch.inference_mode():
        probability = get_mask(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_amp=False, s=size)[..., 0]
    elapsed = time.perf_counter()-loaded
    if probability.shape != original.shape[:2] or not np.isfinite(probability).all() \
            or probability.min() < 0 or probability.max() > 1:
        raise ValueError('model output is not a finite native-sized probability map')
    veto = probability >= .5
    overlay = bgr.copy()
    overlay[veto] = np.rint(.7*overlay[veto]+.3*np.array([30, 230, 230])).astype(np.uint8)
    contours, _ = cv2.findContours(veto.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (30, 230, 230), 2)
    if any(digest(path) != checksum for path, checksum in bindings.items()):
        raise ValueError('source, model, or implementation changed during inference')
    output.mkdir(parents=True)
    for name, image in [('foreground-probability.png', np.rint(probability*65535).astype(np.uint16)),
                        ('foreground-veto.png', veto.astype(np.uint8)*255), ('overlay.png', overlay)]:
        if not cv2.imwrite(str(output/name), image):
            raise ValueError('could not save diagnostic image')
    np.savez_compressed(output/'foreground.npz', probability=probability, veto=veto, source_index=index)
    report = dict(status='complete_anime_foreground_veto_diagnostic', source=str(source), source_index=index,
        purpose='Conservative foreground exclusion prior only; absence of predicted foreground does not certify background.',
        physical_alpha=False, generated_rgb=False, source_or_extraction_modified=False,
        threshold=.5, probability_min=float(probability.min()), probability_max=float(probability.max()),
        veto_pixels=int(veto.sum()), veto_fraction=float(veto.mean()),
        input_size=size, model='SkyTNT ISNetDIS with intermediate supervision', model_info=model_info,
        device='cpu', threads=1, torch_version=torch.__version__, autocast=False,
        load_seconds=loaded-started, inference_seconds=elapsed,
        web_scope='Local model repository provides ONNX export (opset11); browser execution and performance were not tested.',
        input_bindings=bindings, output_bindings={p.name: digest(p) for p in output.iterdir() if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: report[key] for key in ('status', 'probability_max', 'veto_pixels', 'inference_seconds')}), flush=True)
    return report


def run_crops(shot, index, layers, output, size=1024):
    shot, layers, output = Path(shot).resolve(), Path(layers).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('fresh crop diagnostic directory required')
    source, evidence_path = shot/f'f{index:05d}.png', layers/'plate-evidence.npz'
    repo, checkpoint = ROOT/'work/models/anime-segmentation', ROOT/'work/models/anime-isnetis.ckpt'
    if digest(checkpoint) != MODEL_SHA256:
        raise ValueError('checkpoint differs from pinned official model')
    bindings = {str(path): digest(path) for path in [source, evidence_path, checkpoint, Path(__file__),
        ROOT/'probes/probe_anime_matte.py', ROOT/'test/reconstruct.py', repo/'inference.py', repo/'model/isnet.py']}
    original = cv2.imread(str(source), -1)
    if original is None or original.dtype != np.uint16 or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError('16-bit source required')
    height, width = original.shape[:2]
    with np.load(evidence_path, allow_pickle=False) as evidence:
        here = view_of(evidence['contested'].astype(np.float32)*255., *evidence['spots'][index], height, width) > 127
    count, _, stats, _ = cv2.connectedComponentsWithStats(here.astype(np.uint8), connectivity=8)
    parts = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:2]
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, get_mask, model_info = load_official_model(repo, checkpoint)
    bgr = np.clip(np.rint(original.astype(np.float32)/257.), 0, 255).astype(np.uint8)
    result = np.zeros((height, width), np.float32)
    rows, images = [], []
    for part in parts:
        x, y, w, h, area = [int(v) for v in stats[part]]
        dx, dy = int(np.ceil(w*.25)), int(np.ceil(h*.25))
        x0, y0, x1, y1 = max(0, x-dx), max(0, y-dy), min(width, x+w+dx), min(height, y+h+dy)
        crop = bgr[y0:y1, x0:x1]
        started = time.perf_counter()
        with torch.inference_mode():
            probability = get_mask(model, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), use_amp=False, s=size)[..., 0]
        if not np.isfinite(probability).all() or probability.shape != crop.shape[:2]:
            raise ValueError('invalid crop probability')
        result[y0:y1, x0:x1] = np.maximum(result[y0:y1, x0:x1], probability)
        veto = probability >= .5
        overlay = crop.copy()
        overlay[veto] = np.rint(.7*overlay[veto]+.3*np.array([30, 230, 230])).astype(np.uint8)
        contours, _ = cv2.findContours(veto.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (30, 230, 230), 2)
        images.extend([(f'component-{part}-source.png', crop), (f'component-{part}-overlay.png', overlay),
                       (f'component-{part}-probability.png', np.rint(probability*65535).astype(np.uint16))])
        row = dict(component=part, component_pixels=area, source_xyxy=[x0, y0, x1, y1],
            probability_max=float(probability.max()), veto_pixels=int(veto.sum()), inference_seconds=time.perf_counter()-started)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if any(digest(path) != checksum for path, checksum in bindings.items()):
        raise ValueError('input changed during crop inference')
    output.mkdir(parents=True)
    for name, image in images:
        if not cv2.imwrite(str(output/name), image):
            raise ValueError('could not save crop evidence')
    np.savez_compressed(output/'foreground.npz', probability=result, veto=result >= .5, source_index=index)
    report = dict(status='complete_automatic_crop_foreground_veto', source=str(source), source_index=index,
        rule='Largest2 connected contested components projected to source frame, bbox expanded25% per side.',
        crops=rows, threshold=.5, veto_pixels=int((result >= .5).sum()), model_info=model_info,
        native_source_unchanged=True, physical_alpha=False, generated_rgb=False, device='cpu', threads=1,
        input_size=size, input_bindings=bindings, output_bindings={p.name: digest(p) for p in output.iterdir() if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--crop-layers', type=Path)
    args = parser.parse_args()
    if args.crop_layers:
        run_crops(args.shot, args.index, args.crop_layers, args.out, args.size)
    else:
        run(args.shot, args.index, args.out, args.size)
