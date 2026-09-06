#!/usr/bin/env python3
"""Full-shot source-bound opaque-cel matting trial; no measured-alpha claims."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.cohort_model_matte import finish_model_matte, opaque_contour_trimap
from cadence.io import load16


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def temporal_core_compatible(image, neighbors, *, maximum_difference=6.4):
    """Only veto an opaque prior on visible change; agreement is not opacity proof."""
    image = np.asarray(image)
    neighbors = [np.asarray(item) for item in neighbors]
    if (image.ndim != 3 or image.shape[-1] != 3 or not neighbors
            or any(item.shape != image.shape or not np.isfinite(item).all() for item in neighbors)
            or not np.isfinite(image).all() or not np.isfinite(maximum_difference)
            or maximum_difference <= 0):
        raise ValueError('finite native image and at least one matching temporal neighbor required')
    differences = [np.max(np.abs(item.astype(np.float32) - image.astype(np.float32)), axis=2)
                   for item in neighbors]
    return np.minimum.reduce(differences) <= maximum_difference


def coarse_constraints(coarse, *, core_radius=4, search_radius=32, core_compatible=None):
    """Create declared priors only. These are not physical alpha measurements."""
    if coarse.ndim != 2 or coarse.dtype != bool or not coarse.any():
        raise ValueError('nonempty native boolean silhouette required')
    inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * core_radius + 1,) * 2)
    outer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * search_radius + 1,) * 2)
    core = cv2.erode(coarse.astype(np.uint8), inner_kernel, borderType=cv2.BORDER_REPLICATE).astype(bool)
    if core_compatible is not None:
        core_compatible = np.asarray(core_compatible)
        if core_compatible.shape != coarse.shape or core_compatible.dtype != bool:
            raise ValueError('temporal opaque-core compatibility must be a matching boolean raster')
        core &= core_compatible
    domain = cv2.dilate(coarse.astype(np.uint8), outer_kernel).astype(bool)
    alpha = np.full(coarse.shape, np.nan, np.float32)
    constraints = core | ~domain
    alpha[core], alpha[~domain] = 1, 0
    return alpha, constraints, core, domain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--masks', type=Path, required=True,
                        help='object-tracks.npz or directory with source-NNNNN/masks.npz')
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--indices', help='optional comma-separated native source indices')
    parser.add_argument('--aligned-cohort', action='append', default=[],
                        help='optional comma-separated sources independently verified to share screen-aligned artwork')
    parser.add_argument('--model', default='hustvl/vitmatte-small-composition-1k')
    parser.add_argument('--revision', default='6a58ad7646403c1df626fbd746900aec7361ea1d')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('choose a fresh output directory')
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    requested = None if args.indices is None else set(map(int, args.indices.split(',')))
    aligned_cohorts = [set(map(int, item.split(','))) for item in args.aligned_cohort]
    if any(len(group) < 2 or min(group) < 0 for group in aligned_cohorts):
        raise ValueError('aligned cohorts require at least two distinct nonnegative source indices')
    masks, mask_paths = {}, []
    if args.masks.is_dir():
        for path in sorted(args.masks.glob('source-*/masks.npz')):
            index = int(path.parent.name.split('-')[-1])
            if requested is None or index in requested:
                with np.load(path, allow_pickle=False) as data:
                    values = data['masks']
                    if values.ndim != 3 or values.dtype != bool:
                        raise ValueError('per-source masks must be native boolean instance rasters')
                    masks[index] = values.any(axis=0)
                mask_paths.append(path)
    else:
        with np.load(args.masks, allow_pickle=False) as data:
            values = data['object_masks']
            indices = data['source_indices']
            if (values.ndim != 4 or values.dtype != bool or indices.shape != (len(values),)
                    or indices.dtype.kind not in 'iu' or len(np.unique(indices)) != len(indices)
                    or np.any(indices < 0)):
                raise ValueError('track archive must contain boolean instances and unique native source indices')
            for slot, value in enumerate(indices):
                index = int(value)
                if requested is None or index in requested:
                    masks[index] = values[slot].any(axis=0)
        mask_paths = [args.masks]
    if not masks or (requested is not None and set(masks) != requested):
        raise ValueError('all requested native mask sources must exist')
    sources = {index: args.source / f'f{index:05d}.png' for index in masks}
    neighbor_paths = {index: [args.source / f'f{other:05d}.png' for other in (index - 1, index + 1)
                             if any(index in group and other in group for group in aligned_cohorts)
                             and (args.source / f'f{other:05d}.png').exists()]
                      for index in masks}
    inputs = list(dict.fromkeys([*mask_paths, *sources.values(), *[path for paths in neighbor_paths.values() for path in paths]]))
    input_hashes = {str(path.resolve()): digest(path) for path in inputs}
    code = [Path(__file__), ROOT / 'cadence/cohort_model_matte.py', ROOT / 'cadence/io.py']
    code_hashes = {str(path.relative_to(ROOT)): digest(path) for path in code}
    model_path = Path(snapshot_download(args.model, revision=args.revision,
        allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors']))
    processor = VitMatteImageProcessor.from_pretrained(model_path)
    model = VitMatteForImageMatting.from_pretrained(model_path, use_safetensors=True).to(args.device).eval()
    args.out.mkdir(parents=True)
    for path in code:
        target = args.out / 'producer' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    report = dict(status='running', quality_accepted=False, artifact_free_target_met=False,
        scope='Full-shot union matte from source-specific masks; all output alpha is inferred',
        source=str(args.source.resolve()), masks=str(args.masks.resolve()), source_indices=sorted(masks),
        input_sha256=input_hashes, producer_sha256=code_hashes,
        model=args.model, model_revision=model_path.name,
        model_file_sha256={path.name: digest(path) for path in model_path.iterdir() if path.is_file()},
        package_versions={name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'transformers', 'numpy')},
        parameters=dict(core_radius=4, search_radius=32, edge_radius=2, grabcut_iterations=5,
                        opaque_core_maximum_neighbor_difference=6.4,
                        aligned_cohorts=[sorted(group) for group in aligned_cohorts],
                        temporal_rule='only explicitly pre-aligned same-artwork cohort neighbors can veto; no temporal veto elsewhere',
                        guide='original source RGB8 for model only', native_resize=False),
        original_rgb_modified=False, original_rgb_denoised=False, physical_alpha_known_pixels=0,
        primary_sources=['https://huggingface.co/docs/transformers/model_doc/vitmatte',
                         'https://docs.opencv.org/4.x/d3/d47/group__imgproc__segmentation.html'],
        limitations=['Complete opaque cores and bounded spatial extent are assumptions.',
                     'No image model output is measured foreground opacity.',
                     'Source-specific alpha must be held with its source drawing, not blended over time.',
                     'No missing backgrounds, occluded art, depth or emission ownership is recovered.'],
        frames=[], artifact_sha256={})
    report_path = args.out / 'report.json'
    try:
        for index in sorted(masks):
            started = time.monotonic()
            raw = load16(str(sources[index]))
            original = raw.astype(np.float32) / 257
            guide = np.rint(original).astype(np.uint8)
            coarse = masks[index]
            if guide.shape[:2] != coarse.shape:
                raise ValueError('native mask and source geometry differ')
            if not coarse.any() or coarse.all():
                result = dict(alpha=coarse.astype(np.float32), trimap=coarse.astype(np.uint8) * 255)
                silhouette = coarse.copy()
            else:
                neighbors = [load16(str(path)).astype(np.float32) / 257 for path in neighbor_paths[index]]
                compatible = temporal_core_compatible(original, neighbors) if neighbors else None
                alpha, constraints, core, domain = coarse_constraints(coarse, core_compatible=compatible)
                trimap, silhouette = opaque_contour_trimap(guide, coarse, alpha, constraints, core, domain)
                model_inputs = processor(images=Image.fromarray(guide[..., ::-1]), trimaps=Image.fromarray(trimap),
                                         return_tensors='pt').to(args.device)
                with torch.inference_mode():
                    prediction = model(**model_inputs).alphas[0, 0].cpu().numpy()
                height, width = coarse.shape
                if prediction.shape[0] < height or prediction.shape[1] < width:
                    raise ValueError('model unexpectedly reduced native geometry')
                result = finish_model_matte(prediction[:height, :width], alpha, constraints, core, domain,
                                            inferred_trimap=trimap)
            result['known'] = np.zeros(coarse.shape, bool)
            result['assumed'] = np.ones(coarse.shape, bool)
            artifact = args.out / f'source-{index:05d}.npz'
            pixel_hash = hashlib.sha256(raw.tobytes()).hexdigest()
            np.savez_compressed(artifact, alpha=result['alpha'], known=result['known'], assumed=result['assumed'],
                                source_indices=np.array([index], np.int64),
                                source_pixel_sha256=np.array(pixel_hash))
            if index in (0, 1, 10, 25, 30, 50, 75, max(masks)):
                cv2.imwrite(str(args.out / f'alpha-{index:05d}.png'), np.rint(result['alpha'] * 65535).astype(np.uint16))
                overlay = guide.copy()
                contours, _ = cv2.findContours((result['alpha'] > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (30, 220, 245), 1)
                cv2.imwrite(str(args.out / f'contour-{index:05d}.png'), overlay)
            report['artifact_sha256'][artifact.name] = digest(artifact)
            report['frames'].append(dict(source_index=index, source_pixel_sha256=pixel_hash,
                coarse_pixels_failing_aligned_temporal_check=int((coarse & ~compatible).sum())
                    if coarse.any() and not coarse.all() and compatible is not None else 0,
                temporal_neighbors=[path.name for path in neighbor_paths[index]],
                opaque_pixels=int((result['alpha'] == 1).sum()),
                soft_pixels=int(((result['alpha'] > 0) & (result['alpha'] < 1)).sum()),
                seconds=time.monotonic() - started))
            report_path.write_text(json.dumps(report, indent=2) + '\n')
            print('source %d complete in %.2fs' % (index, report['frames'][-1]['seconds']), flush=True)
        if any(digest(Path(path)) != value for path, value in input_hashes.items()):
            raise ValueError('input changed during model evaluation')
        if any(digest(ROOT / path) != value for path, value in code_hashes.items()):
            raise ValueError('producer changed during model evaluation')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
