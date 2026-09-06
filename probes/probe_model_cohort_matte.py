#!/usr/bin/env python3
"""Native ViTMatte control with fixed observed-cohort constraints and source RGB."""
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
from cadence.cohort_model_matte import finish_model_matte, model_trimap, opaque_contour_trimap
from cadence.io import load16


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', type=Path, default=Path('work/cohort-matte/street-001-003-allphase-plate-v1/matte.npz'))
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--camera', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', default='hustvl/vitmatte-small-composition-1k')
    parser.add_argument('--revision', default='6a58ad7')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--opaque-contour', action='store_true',
                        help='explicit GrabCut opaque-cel prior, then a two-pixel matting neighborhood')
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('choose a fresh output directory')
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    with np.load(args.strict, allow_pickle=False) as data:
        indices, camera = data['source_indices'], data['camera']
        alpha, known, core, domain = (data[key].copy() for key in ('alpha', 'known', 'opaque_core', 'search_domain'))
        coarse = data['coarse_masks'].any(axis=0)
    strict_report_path = args.strict.with_name('report.json')
    strict_report = json.loads(strict_report_path.read_text())
    if (strict_report.get('artifact_sha256', {}).get(args.strict.name) != digest(args.strict)
            or strict_report.get('code_changed_during_run') is not False
            or strict_report.get('source_indices') != indices.tolist()):
        raise ValueError('strict cohort artifact differs from its completed producer')
    trimap = model_trimap(alpha, known, core, domain)
    camera_report = json.loads(args.camera.read_text())
    if not np.array_equal(camera, np.asarray(camera_report['camera']['matrices'])[indices]):
        raise ValueError('strict and source camera differ')
    files = [args.source / f'f{index:05d}.png' for index in indices]
    inputs = [args.strict, strict_report_path, args.camera, *files]
    input_hashes = {str(path.resolve()): digest(path) for path in inputs}
    source_images = []
    for slot, (path, index) in enumerate(zip(files, indices)):
        raw = load16(str(path))
        pixel_hash = hashlib.sha256(raw.tobytes()).hexdigest()
        if (pixel_hash != camera_report['source_manifest'][index]['pixel_sha256']
                or pixel_hash != strict_report['source_manifest'][slot]['pixel_sha256']):
            raise ValueError('original RGB differs from camera manifest')
        source_images.append(raw.astype(np.float32) / 257)
    source_images = np.stack(source_images)
    guide = np.rint(source_images.mean(axis=0)).astype(np.uint8)
    silhouette = None
    if args.opaque_contour:
        print('Estimating explicitly assumed opaque contour with GrabCut', flush=True)
        trimap, silhouette = opaque_contour_trimap(guide, coarse, alpha, known, core, domain)
    model_path = Path(snapshot_download(args.model, revision=args.revision,
        allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors']))
    model_hashes = {path.name: digest(path) for path in model_path.iterdir() if path.is_file()}
    processor = VitMatteImageProcessor.from_pretrained(model_path)
    model = VitMatteForImageMatting.from_pretrained(model_path, use_safetensors=True).to(args.device).eval()
    model_inputs = processor(images=Image.fromarray(guide[..., ::-1]), trimaps=Image.fromarray(trimap),
                             return_tensors='pt').to(args.device)
    args.out.mkdir(parents=True)
    code = [Path(__file__), ROOT / 'cadence/cohort_model_matte.py', ROOT / 'cadence/io.py']
    code_hashes = {str(path.relative_to(ROOT)): digest(path) for path in code}
    print('Running native ViTMatte on %s; padded input %s' % (args.device, tuple(model_inputs['pixel_values'].shape)), flush=True)
    start = time.monotonic()
    with torch.inference_mode():
        prediction = model(**model_inputs).alphas[0, 0].cpu().numpy()
    h, w = alpha.shape
    if prediction.shape[0] < h or prediction.shape[1] < w:
        raise ValueError('model unexpectedly reduced native geometry')
    prediction = prediction[:h, :w]
    result = finish_model_matte(prediction, alpha, known, core, domain,
                                inferred_trimap=trimap if args.opaque_contour else None)
    if silhouette is not None:
        result['assumed_opaque_silhouette'] = silhouette
    elapsed = time.monotonic() - start
    artifact = args.out / 'matte.npz'
    np.savez_compressed(artifact, **result, source_indices=indices, camera=camera,
                        strict_alpha=alpha, strict_known=known)
    cv2.imwrite(str(args.out / 'alpha.png'), np.rint(result['alpha'] * 65535).astype(np.uint16))
    cv2.imwrite(str(args.out / 'trimap.png'), trimap)
    overlay = np.rint(source_images[0]).astype(np.uint8)
    for level, color in ((.01, (230, 120, 30)), (.5, (30, 220, 245))):
        contours, _ = cv2.findContours((result['alpha'] > level).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 1)
    cv2.imwrite(str(args.out / 'contour-overlay.png'), overlay)
    for path in code:
        target = args.out / 'producer' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    if any(digest(Path(path)) != value for path, value in input_hashes.items()):
        raise ValueError('input changed during model evaluation')
    if any(digest(ROOT / path) != value for path, value in code_hashes.items()):
        raise ValueError('producer changed during model evaluation')
    report = dict(status='complete', quality_accepted=False, artifact_free_target_met=False,
        algorithm='ViTMatte small Composition-1K, native raster, strict evidence restored after model',
        opaque_contour_prior=bool(args.opaque_contour),
        contour_prior_parameters=dict(algorithm='OpenCV GrabCut', iterations=5, seed=0, edge_radius=2)
                                 if args.opaque_contour else None,
        source_indices=indices.tolist(), original_rgb_modified=False, original_rgb_denoised=False,
        guide='rounded mean held cohort for model only; never replacement source RGB',
        model=args.model, model_revision=model_path.name, model_file_sha256=model_hashes,
        device=args.device, inference_dtype='float32', native_shape=list(alpha.shape),
        model_input_shape=list(model_inputs['pixel_values'].shape), native_resize=False,
        elapsed_seconds=elapsed, strict_artifact=str(args.strict.resolve()),
        input_sha256=input_hashes, producer_sha256=code_hashes,
        artifact_sha256={artifact.name: digest(artifact)},
        known_pixels=int(known.sum()), assumed_pixels=int((~known).sum()),
        opaque_pixels=int((result['alpha'] == 1).sum()), soft_pixels=int(((result['alpha'] > 0) & (result['alpha'] < 1)).sum()),
        inferred_pixels_promoted_known=0, observed_values_unchanged=bool(np.array_equal(result['alpha'][known], alpha[known])),
        package_versions={name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'transformers', 'numpy')},
        primary_sources=['https://huggingface.co/docs/transformers/model_doc/vitmatte',
                         'https://github.com/hustvl/ViTMatte',
                         'https://docs.opencv.org/4.x/d3/d47/group__imgproc__segmentation.html'],
        limitations=['Pretrained matting output is an inference, not physical opacity evidence.',
                     'Core opacity, outer trimap extent, common exposure and object grouping remain supplied priors.',
                     'No hidden drawing or missing background is recovered.',
                     'No source RGB from the model is used; transfer extraction must separately unmix original RGB.'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('elapsed_seconds', 'opaque_pixels', 'soft_pixels', 'observed_values_unchanged')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
