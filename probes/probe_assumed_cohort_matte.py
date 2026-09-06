#!/usr/bin/env python3
"""Separately labeled spatial completion of a strict native cohort matte."""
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
from cadence.cohort_matte_assumed import complete_color_line_alpha
from cadence.io import load16


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--maximum-iterations', type=int, default=300)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be empty')
    cv2.setNumThreads(4)
    code = [Path(__file__), ROOT / 'cadence/cohort_matte_assumed.py', ROOT / 'cadence/io.py']
    code_start = {str(path.relative_to(ROOT)): digest(path) for path in code}
    with np.load(args.strict) as data:
        indices, camera = data['source_indices'].copy(), data['camera'].copy()
        coarse = data['coarse_masks'].any(axis=0)
        strict_alpha, known, core = data['alpha'].copy(), data['known'].copy(), data['opaque_core'].copy()
    sources = [args.source / f'f{index:05d}.png' for index in indices]
    images = np.stack([load16(str(path)).astype(np.float32)/257 for path in sources])
    guide = images.mean(axis=0)
    args.out.mkdir(parents=True, exist_ok=True)
    print('Solving native shared color-line matte', flush=True)
    started = time.perf_counter()
    result = complete_color_line_alpha(guide, coarse, strict_alpha, known & ~core, core,
                                       maximum_iterations=args.maximum_iterations)
    print(json.dumps(result['report'], indent=2), flush=True)
    archive = args.out / 'matte.npz'
    np.savez_compressed(archive, **{key: value for key, value in result.items() if isinstance(value, np.ndarray)},
                        source_indices=indices, camera=camera, coarse_mask=coarse,
                        strict_alpha=strict_alpha, strict_known=known)
    alpha = result['alpha']
    cv2.imwrite(str(args.out / 'alpha.png'), np.rint(alpha*65535).astype(np.uint16))
    rgb = np.clip(np.rint(images[0]), 0, 255).astype(np.uint8)
    rgba_preview = np.clip(np.rint(rgb.astype(np.float32) * alpha[..., None]), 0, 255).astype(np.uint8)
    cv2.imwrite(str(args.out / 'source-weighted-coverage-preview.png'), rgba_preview)
    overlay = rgb.copy()
    for level, color in ((.01, (230, 120, 30)), (.5, (30, 220, 245))):
        contours, _ = cv2.findContours((alpha > level).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 1)
    cv2.imwrite(str(args.out / 'contour-overlay.png'), overlay)
    report = dict(status='assumption_enabled_candidate_requires_review', source_indices=indices.tolist(),
        source_manifest=[dict(name=path.name, file_sha256=digest(path)) for path in sources],
        strict_artifact=str(args.strict.resolve()), strict_sha256=digest(args.strict),
        result=result['report'], runtime_seconds=time.perf_counter()-started,
        guide='mean supplied held sources, only for alpha regularization; never output replacement RGB',
        source_rgb_modified=False, exact_foreground_core_invariant=bool(np.all(alpha[core] == 1)),
        native_ground_truth_available=False, complete_extraction_verified=False,
        code_sha256_start=code_start,
        code_sha256_end={str(path.relative_to(ROOT)): digest(path) for path in code},
        artifact_sha256={archive.name: digest(archive)},
        notes=['Dense alpha outside strict-known support is explicitly assumed.',
               'The source-weighted coverage image is a diagnostic, not recovered premultiplied foreground.',
               'Observed background absence still prevents verified compositing of fractional-alpha pixels.',
               'No rendering, inpaint, camera estimation, or drawing schedule inference occurs in this probe.'])
    report['code_changed_during_run'] = report['code_sha256_start'] != report['code_sha256_end']
    (args.out / 'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
