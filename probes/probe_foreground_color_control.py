#!/usr/bin/env python3
"""Bounded source-1 color-unmix control. No alpha, motion, or plate changes."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.foreground_color_control import estimate_foreground_colors, error_summary
from cadence.io import load16
from cadence.transfer_cels import extract_transfer


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def produce(args):
    if args.out.exists():
        raise ValueError('choose a fresh output directory')
    cv2.setNumThreads(4)
    import numba
    numba.set_num_threads(4)
    from pymatting import estimate_foreground_ml
    source = args.source / f'f{args.index:05d}.png'
    raw = load16(str(source))
    image = raw.astype(np.float32) / 257
    manifest_report = json.loads(args.camera.read_text())
    pixel_hash = hashlib.sha256(raw.tobytes()).hexdigest()
    if pixel_hash != manifest_report['source_manifest'][args.index]['pixel_sha256']:
        raise ValueError('source differs from control camera manifest')
    with np.load(args.matte, allow_pickle=False) as data:
        if args.index not in data['source_indices']:
            raise ValueError('source index outside supplied held matte')
        alpha, assumed = data['alpha'].copy(), data['assumed'].copy()
    with np.load(args.background, allow_pickle=False) as data:
        slot = data['source_indices'].tolist().index(args.index)
        observed_background, background_known = data['backgrounds'][slot], data['known'][slot]
    input_paths = [source, args.matte, args.background, args.camera]
    input_sha256 = {str(path.resolve()): digest(path) for path in input_paths}
    producer_paths = [Path(__file__), ROOT / 'cadence/foreground_color_control.py',
                      ROOT / 'cadence/transfer_cels.py', Path(inspect.getfile(estimate_foreground_ml))]
    producer_sha256 = {str(path.resolve()): digest(path) for path in producer_paths}
    started = time.monotonic()
    candidates = estimate_foreground_colors(image, alpha, estimator=estimate_foreground_ml)
    elapsed = time.monotonic() - started
    fitted_background = candidates.pop('fitted_background_diagnostic')
    old, extraction = extract_transfer(image, candidates['attenuation'], observed_background,
                                      background_known, np.ones(alpha.shape, bool))
    old_offset, conditional_known = old.offset.copy(), old.known.copy()
    old_offset[alpha == 0], conditional_known[alpha == 0] = 0, True
    eligible = candidates['inferred_support'] & ~conditional_known
    candidates['eligible_unknown_soft_support'] = eligible
    candidates['conditional_original_known'] = conditional_known
    candidates['alpha_assumed'] = assumed
    q = candidates['attenuation'][..., None]
    roundtrip = {}
    offsets = dict(invalid_old=old_offset, alpha_source=candidates['offset_alpha_source'],
                   multilevel=candidates['offset_ml'])
    for name, offset in offsets.items():
        roundtrip[name] = {}
        for region_name, region in [('all', np.ones(alpha.shape, bool)),
                                    ('soft', candidates['inferred_support']),
                                    ('eligible_unknown_soft', eligible),
                                    ('observed_background_soft', candidates['inferred_support'] & background_known)]:
            roundtrip[name][region_name] = error_summary(image, offset+q*fitted_background, region)
        roundtrip[name]['independent_observed_background_soft'] = error_summary(
            image, offset+q*observed_background, candidates['inferred_support'] & background_known)
    args.out.mkdir(parents=True)
    artifact = args.out / f'source-{args.index:05d}.npz'
    np.savez_compressed(artifact, **candidates, source_indices=np.array([args.index], np.int64),
                        source_pixel_sha256=np.array(pixel_hash),
                        matte_sha256=np.array(input_sha256[str(args.matte.resolve())]))
    panels = []
    for label, array in [('Source', image), ('Old P + fitted B | diagnostic only', old_offset+q*fitted_background),
                         ('Alpha * source + fitted B', candidates['offset_alpha_source']+q*fitted_background),
                         ('Estimated P + fitted B', candidates['offset_ml']+q*fitted_background)]:
        pixels = np.rint(np.clip(array, 0, 255)).astype(np.uint8)
        pixels = cv2.resize(pixels, (960, 540), interpolation=cv2.INTER_AREA)
        header = np.zeros((36, 960, 3), np.uint8)
        cv2.putText(header, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (230, 230, 230), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, pixels)))
    cv2.imwrite(str(args.out / 'roundtrip-control.png'), np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:]))))
    for path in producer_paths:
        destination = args.out / 'producer' / path.name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(path.read_bytes())
    if any(digest(Path(path)) != expected for path, expected in input_sha256.items()):
        raise ValueError('input changed while estimating colors')
    if any(digest(Path(path)) != expected for path, expected in producer_sha256.items()):
        raise ValueError('producer changed while estimating colors')
    report = dict(status='complete', quality_accepted=False, source_index=args.index,
        scope='Source-1 union foreground-color inference; unchanged alpha, no motion or instance recovery',
        artifact=str(artifact.resolve()), artifact_sha256={artifact.name: digest(artifact)},
        input_sha256=input_sha256, producer_sha256=producer_sha256,
        source_pixel_sha256=pixel_hash, matte_sha256=input_sha256[str(args.matte.resolve())],
        package_versions={name: importlib.metadata.version(name) for name in ('pymatting', 'numba', 'numpy', 'scipy')},
        algorithm='PyMatting estimate_foreground_ml defaults, float32 BGR code values / 255',
        primary_sources=['https://pymatting.github.io/foreground.html#estimate_foreground_ml',
                         'https://github.com/pymatting/pymatting/blob/master/examples/advanced_example.py'],
        elapsed_seconds=elapsed, alpha_changed=False, original_rgb_denoised=False,
        source_exact_opaque_pixels=int((alpha == 1).sum()),
        opaque_max_difference=float(np.max(np.abs(candidates['offset_ml'][alpha == 1]-image[alpha == 1]))),
        soft_inferred_pixels=int(candidates['inferred_support'].sum()),
        failed_soft_pixels=int(candidates['failed_support'].sum()),
        eligible_unknown_soft_pixels=int(eligible.sum()),
        eligible_still_unknown_pixels=int((eligible & ~conditional_known).sum()),
        inferred_pixels_promoted_known=0, original_extraction=extraction,
        fitted_background_used_as_plate=False, fitted_background_exported=False,
        limitations=['Conditional color estimate is not measured foreground or background.',
                     'Estimated background is used only for a circular source round-trip diagnostic.',
                     'Independent observed-background residual is reported separately.',
                     'No hidden foreground, depth ownership, missing character, additive light, or alpha correction.',
                     'Caller must only replace unknown soft-alpha offsets and retain their unknown state.'],
        source_recomposition_residual_0_255=roundtrip)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: report[key] for key in ('artifact', 'elapsed_seconds', 'source_exact_opaque_pixels',
                                                'soft_inferred_pixels', 'eligible_unknown_soft_pixels',
                                                'failed_soft_pixels', 'source_recomposition_residual_0_255')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--index', type=int, default=1)
    parser.add_argument('--camera', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    parser.add_argument('--matte', type=Path, default=Path('work/cohort-matte/street-001-003-spatial-v4-allphase/matte.npz'))
    parser.add_argument('--background', type=Path, default=Path('work/observed-background/street-control-camera-allphase-v1/cohort-001-003.npz'))
    parser.add_argument('--out', type=Path, default=Path('work/ghosting/color-unmix-v1'))
    produce(parser.parse_args())
