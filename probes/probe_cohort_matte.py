#!/usr/bin/env python3
"""Native observed-background held-cohort matte, with explicit unknown coverage."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.cohort_matte import CohortMatteConfig, fit_cohort_matte
from cadence.io import load16


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_background_source_binding(path, indices, source_manifest, camera, camera_report_path):
    metadata_path = path.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text())
    declared_hash = metadata.get('artifact_sha256')
    if isinstance(declared_hash, dict):
        declared_hash = declared_hash.get(path.name)
    if declared_hash != digest(path):
        raise ValueError('observed background archive does not match its producer hash')
    declared = {row['name']: row for row in metadata['source_manifest']}
    for row in source_manifest:
        expected = declared.get(row['name'])
        if expected is None or any(expected[key] != row[key] for key in ('shape', 'dtype', 'pixel_sha256')):
            raise ValueError('observed background was produced from different source pixels')
    if not set(int(value) for value in indices).issubset(metadata['source_indices']):
        raise ValueError('background metadata does not cover selected source indices')
    if digest(camera_report_path) != metadata.get('camera_report_sha256'):
        raise ValueError('background camera report hash differs from the supplied control')
    camera_report = json.loads(camera_report_path.read_text())
    matrices = np.asarray(camera_report['camera']['matrices'], np.float64)
    if (hashlib.sha256(matrices.tobytes()).hexdigest() != metadata.get('camera_matrices_sha256') or
            not np.array_equal(camera, matrices[np.asarray(indices, np.int64)])):
        raise ValueError('background source-coordinate camera does not match the control')
    return dict(metadata=str(metadata_path.resolve()), metadata_sha256=digest(metadata_path),
                archive_hash_verified=True, source_pixels_verified=True,
                camera_slice_verified=True,
                producer_camera_report_sha256=metadata.get('camera_report_sha256'),
                source_time_background_truth_proven=metadata.get('source_time_background_truth_proven', False),
                assumption_enabled_neutral_extension=metadata.get('assumption_enabled_neutral_extension'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backgrounds', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--coarse', type=Path,
        default=Path('work/shot-masks/street0-11-joint-expanded-v3/masks.npz'))
    parser.add_argument('--indices', default='1,2,3')
    parser.add_argument('--object-ids', default='',
        help='Optional comma-separated IDs when --coarse is object-tracks.npz')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--camera-report', type=Path,
        default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be empty')
    indices = np.asarray([int(value) for value in args.indices.split(',')], np.int64)
    if len(indices) < 3 or len(np.unique(indices)) != len(indices):
        raise ValueError('need at least three distinct source indices')
    cv2.setNumThreads(4)
    config = CohortMatteConfig()
    code = [Path(__file__), ROOT / 'cadence/cohort_matte.py', ROOT / 'cadence/io.py']
    start_hashes = {str(path.relative_to(ROOT)): digest(path) for path in code}
    with np.load(args.backgrounds) as data:
        lookup = {int(index): slot for slot, index in enumerate(data['source_indices'])}
        slots = [lookup[int(index)] for index in indices]
        backgrounds = data['backgrounds'][slots].copy()
        key = 'known' if 'known' in data.files else 'background_valid'
        known_background = data[key][slots].copy()
        camera = data['camera'][slots].copy()
    with np.load(args.coarse) as data:
        lookup = {int(index): slot for slot, index in enumerate(data['source_indices'])}
        slots = [lookup[int(index)] for index in indices]
        object_ids = [int(value) for value in args.object_ids.split(',') if value]
        if object_ids:
            ids = data['object_ids'].tolist()
            selected = [ids.index(value) for value in object_ids]
            masks = data['object_masks'][slots][:, selected].any(axis=1)
        else:
            masks = data['masks'][slots].copy()
    source_paths = [args.source / f'f{index:05d}.png' for index in indices]
    sources = [load16(str(path)) for path in source_paths]
    images = np.stack(sources).astype(np.float32) / 257
    source_manifest = [dict(source_index=int(index), name=path.name,
        shape=list(image.shape), dtype=str(image.dtype), file_sha256=digest(path),
        pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        for index, path, image in zip(indices, source_paths, sources)]
    background_binding = verify_background_source_binding(args.backgrounds, indices, source_manifest,
                                                          camera, args.camera_report)
    del sources
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = fit_cohort_matte(images, backgrounds, known_background, masks, config=config)
    archive = args.out / 'matte.npz'
    fields = {name: value for name, value in vars(result).items() if isinstance(value, np.ndarray)}
    np.savez_compressed(archive, **fields, source_indices=indices, camera=camera,
                        coarse_masks=masks, complete_observed_background=known_background.all(axis=0))
    palette = np.asarray([[80, 80, 80], [70, 190, 50], [20, 255, 100],
                          [230, 190, 30], [230, 90, 30]], np.uint8)
    panel = np.clip(np.rint(images[0]), 0, 255).astype(np.uint8)
    painted = np.rint(.45 * panel + .55 * palette[result.state]).astype(np.uint8)
    painted[~result.search_domain] = panel[~result.search_domain]
    cv2.imwrite(str(args.out / 'state-overlay.png'), painted)
    alpha_display = np.nan_to_num(result.alpha, nan=.5)
    cv2.imwrite(str(args.out / 'alpha-known.png'), np.rint(alpha_display * 65535).astype(np.uint16))
    cv2.imwrite(str(args.out / 'unknown.png'), result.unknown.astype(np.uint8) * 255)
    union = masks.any(axis=0)
    extension = result.known & ~union & (np.nan_to_num(result.alpha) > .01)
    extension_overlay = panel.copy()
    extension_overlay[extension] = (40, 230, 240)
    cv2.imwrite(str(args.out / 'extension-overlay.png'), extension_overlay)
    report = dict(status='experimental_candidate_requires_review', source=str(args.source.resolve()),
        source_indices=indices.tolist(), source_manifest=source_manifest,
        object_ids=object_ids, source_alignment='identity within supplied held cohort',
        background_artifact=str(args.backgrounds.resolve()), background_sha256=digest(args.backgrounds),
        background_source_provenance=background_binding,
        coarse_artifact=str(args.coarse.resolve()), coarse_sha256=digest(args.coarse),
        config=asdict(config), result=result.report,
        runtime_seconds=time.perf_counter()-started,
        code_sha256_start=start_hashes,
        code_sha256_end={str(path.relative_to(ROOT)): digest(path) for path in code},
        artifact_sha256={archive.name: digest(archive)},
        native_truth_available=False, generated_rgb=False,
        source_rgb_modified=False, physical_alpha_export='alpha; NaN where unknown',
        opaque_core_contract='Prior-derived and held-color-consistent; not independently measured physical alpha',
        transmission_export='q_unconstrained and premultiplied_offset preserve free fit, including alpha-incompatible fits',
        renderer_contract='Use original donor I-q*B for source-specific P, never the averaged fitted P as replacement artwork',
        holdout_contract='Every source predicted from all remaining sources at the same center pixel; no spatial pooling',
        notes=['Do not replace NaN alpha with a per-pixel camera fallback and claim a complete coherent cel.',
               'State0 unknown;1 prior core;2 measured opaque;3 measured fractional;4 observed background.',
               'Search-radius dilation only limits tested pixels. It is not the output mask.'])
    report['code_changed_during_run'] = report['code_sha256_start'] != report['code_sha256_end']
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(result.report, indent=2), flush=True)


if __name__ == '__main__':
    main()
