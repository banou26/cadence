#!/usr/bin/env python3
"""Test a local held-light veto inside generically measured effect components.

The preceding observation is a decision constraint, not independent validation.
No local transmission field, brightness threshold or inspection ROI is inferred.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.io import load16
from cadence.layers import warp_image, warp_validity
from probes.audit_shot_regions import observed_witnesses
from probes.probe_additive_plate import component_light_support, effect_candidates, smooth_fit_inputs
from probes.recompose_native_masks import validate_artifact
from tools.layered import load_frames


def digest(path):
    """Return a file SHA-256."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def local_hold_support(images, backgrounds, validity, approved, strict_screen,
                       reference_to_previous, *,
                       maximum_hold_mae=1, minimum_gain=1, maximum_ratio=.5,
                       minimum_energy=4, window=7):
    """Select measured q0 support only where light and WORLD alternatives lose.

All channels must fit hold absolutely and have background excitation. A local
per-channel improvement by either light model vetoes whole-RGB hold. The fixed
7x7 residual average follows a 9x9 image filter; complete 15x15 operand support is
required. No q0 ownership spreads into neutral or unobserved neighboring pixels.
"""
    if (len(images) != 2 or strict_screen.shape != approved.shape or strict_screen.dtype != np.bool_
            or approved.dtype != np.bool_ or window < 1 or window % 2 != 1):
        raise ValueError('two observations, boolean support and an odd local window are required')
    si, sb, common = smooth_fit_inputs(images, backgrounds, validity, approved)
    transform = np.asarray(reference_to_previous)
    if (transform.shape != (3, 3) or not np.isfinite(transform).all()
            or abs(np.linalg.det(transform)) < 1e-10):
        raise ValueError('an invertible observed camera transform is required')
    previous_to_reference = np.linalg.inv(transform)
    source_full = cv2.erode(np.ones(approved.shape, np.uint8), np.ones((9, 9), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    common &= warp_validity(source_full, previous_to_reference)
    di, db = si[1] - si[0], sb[1] - sb[0]
    screen_q = np.clip((255 - si[0]) / np.maximum(255 - sb[0], 1), 0, 1)
    errors = [np.abs(di), np.abs(di - db * screen_q), np.abs(di - db),
              np.abs(si[0] - warp_image(si[1], previous_to_reference))]
    # Exclude invalid operands before the running-sum filter as well as at output.
    local = [cv2.blur(np.where(common[..., None], error, 0), (window, window),
                      borderType=cv2.BORDER_CONSTANT) for error in errors]
    energy = cv2.blur(np.where(common[..., None], db * db, 0), (window, window),
                      borderType=cv2.BORDER_CONSTANT)
    full = cv2.erode(common.astype(np.uint8), np.ones((window, window), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    hold, screen, additive, world = local
    hold_mean = hold.mean(axis=2)
    best_other = np.minimum.reduce([error.mean(axis=2) for error in (screen, additive, world)])
    per_channel_counter = (np.minimum.reduce([screen, additive, world]) + .25 < hold).any(axis=2)
    support = (full & strict_screen & (hold.max(axis=2) <= maximum_hold_mae)
               & (energy.min(axis=2) >= minimum_energy)
               & (best_other >= hold_mean + minimum_gain)
               & (hold_mean <= maximum_ratio * best_other) & ~per_channel_counter)
    return support, dict(full=full, hold_mae=hold, screen_mae=screen, additive_mae=additive,
                         world_mae=world, energy=energy, per_channel_counter=per_channel_counter)


def mixed_fixture(noise=0, seed=0, *, flat_core=False):
    """Provide known synthetic q0 core and SCREEN halo for independent controls."""
    yy, xx = np.mgrid[:160, :192].astype(np.float32)
    background = np.stack([65 + 24 * np.sin(xx / (4 + c) + yy / (8 + c))
                            + 17 * np.cos(xx / (9 + c) - yy / (5 + c))
                            for c in range(3)], axis=2)
    transform = np.array([[1, 0, 7.25], [0, 1, 0], [0, 0, 1]], np.float64)
    backgrounds = np.stack((background, warp_image(background, transform)))
    distance = np.hypot(xx - 96, yy - 80)
    core, effect = distance <= 30, distance <= 65
    core_rgb = np.empty_like(background)
    pattern = 0 if flat_core else 9 * np.sin(xx / 3) + 7 * np.cos(yy / 4)
    core_rgb[:] = np.array([100, 160, 220], np.float32)
    core_rgb += np.asarray(pattern)[..., None] if not flat_core else 0
    images = backgrounds.copy()
    for index in range(2):
        halo = 255 - (255 - backgrounds[index]) * np.array([.65, .45, .25], np.float32)
        images[index][effect] = halo[effect]
        images[index][core] = core_rgb[core]
    images += np.random.default_rng(seed).normal(0, noise, images.shape).astype(np.float32)
    validity = np.stack((np.ones(core.shape, bool),
                         warp_validity(np.ones(core.shape, bool), transform)))
    truth = dict(core=distance <= 21, halo=(distance >= 41) & (distance <= 56))
    return images, backgrounds, validity, effect, transform, truth


def synthetic_controls():
    """Evaluate masks with independent observation noise, not reused fit errors."""
    rows = []
    for sigma in (0, .5, 1, 2):
        images, backgrounds, validity, approved, transform, truth = mixed_fixture(sigma, 310)
        strict, _, _ = observed_witnesses(images, np.stack((np.eye(3), transform)),
                                          0, radius=1, required_pairs=1)
        held, _ = local_hold_support(images, backgrounds, validity, approved, strict, transform)
        independent = mixed_fixture(sigma, 719)[0]
        si, sb, _ = smooth_fit_inputs(independent, backgrounds, validity, approved)
        di, db = si[1] - si[0], sb[1] - sb[0]
        q_screen = np.clip((255 - si[0]) / np.maximum(255 - sb[0], 1), 0, 1)
        rows.append(dict(noise_sigma=sigma, core_pixels=int(truth['core'].sum()),
                         core_held=int((held & truth['core']).sum()),
                         halo_pixels=int(truth['halo'].sum()),
                         halo_held=int((held & truth['halo']).sum()), held_pixels=int(held.sum()),
                         independent_noise_hold_mae=float(np.abs(di[held]).mean()) if held.any() else None,
                         independent_noise_screen_mae=float(np.abs(di-db*q_screen)[held].mean()) if held.any() else None))
    return dict(fixture='textured SCREEN-held opaque core and exact SCREEN-transmissive halo',
                trials=rows, validation='Independent observation noise on the same known synthetic scene; not real temporal holdout.')


def run(args):
    """Save a single exact-source q0 intervention and its conditional diagnostics."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    code_paths = [Path(__file__), ROOT / 'probes/probe_additive_plate.py',
                  ROOT / 'probes/audit_shot_regions.py', ROOT / 'cadence/layers.py']
    start_code_hashes = {str(path.relative_to(ROOT)): digest(path) for path in code_paths}
    plate_report = json.loads(args.plate.with_name('report.json').read_text())
    prior_report = json.loads(args.previous.read_text())
    if not validate_artifact(plate_report, args.plate):
        raise ValueError('plate lacks producer-hashed provenance')
    manifest = []
    source, _ = load_frames(args.shot, limit=1, manifest=manifest)
    source16 = load16(str(args.shot / manifest[0]['name']))
    if (plate_report['source_manifest'][0] != manifest[0]
            or prior_report['source_manifest'][0] != manifest[0]):
        raise ValueError('source0 bindings differ')
    with np.load(args.plate) as data:
        plate, known, matrices = data['background'].copy(), data['known'].copy(), data['camera'].copy()
    with np.load(args.opaque) as data:
        opaque = data['masks'][0]
    if not validate_artifact(json.loads(args.opaque.with_name('report.json').read_text()), args.opaque):
        raise ValueError('opaque masks lack producer-hashed provenance')
    entry = next(row for row in prior_report['frames'] if row['source_index'] == -1)
    prior16 = load16(str(Path(prior_report['context']) / entry['name']))
    if hashlib.sha256(prior16.tobytes()).hexdigest() != entry['pixel_sha256']:
        raise ValueError('preceding source pixels differ')
    reverse = np.linalg.inv(np.asarray(prior_report['selected_previous_to_source']))
    images = np.stack((source[0], prior16.astype(np.float32) / 257))
    backgrounds = np.stack((plate, warp_image(plate, reverse)))
    validity = np.stack((known, warp_validity(known, reverse)))
    proposed, _ = effect_candidates(source[0], plate, known, opaque)
    approved, codes, components = component_light_support(images, backgrounds, validity, proposed)
    strict, strict_world, strict_report = observed_witnesses(
        images, np.stack((np.eye(3), reverse)), 0, radius=1, required_pairs=1)
    hold, details = local_hold_support(images, backgrounds, validity, approved, strict, reverse)
    time = 800 / 1001
    transform = CameraPath.from_matrices(matrices).at(time) @ np.linalg.inv(matrices[0])
    target_valid = warp_validity(known, transform)
    active = hold & known & target_valid
    baseline16 = cv2.imread(str(args.baseline), cv2.IMREAD_UNCHANGED)
    if baseline16 is None or baseline16.dtype != np.uint16 or baseline16.shape != source16.shape:
        raise ValueError('baseline must be native RGB16 at source time800/1001')
    candidate16 = baseline16.copy()
    candidate16[active] = source16[active]
    if not np.array_equal(candidate16[~active], baseline16[~active]):
        raise RuntimeError('q0 intervention changed pixels outside its support')
    regions = dict(approved_effect=approved, strict_screen_only=approved & strict,
                   local_hold=hold, active_q0=active)
    if args.transmission is not None:
        if not validate_artifact(json.loads(args.transmission.with_name('report.json').read_text()),
                                 args.transmission):
            raise ValueError('evaluation transmission artifact lacks producer-hashed provenance')
        with np.load(args.transmission) as data:
            regions.update(evaluation_brightest_five_percent=data['brightest_five_percent'],
                           evaluation_brightest_decile=data['brightest_decile'])
    summaries = {}
    raw_di = np.abs(images[1] - images[0])
    for name, region in regions.items():
        tested = region & details['full']
        summaries[name] = dict(pixels=int(region.sum()), tested_pixels=int(tested.sum()),
            held_pixels=int((region & hold).sum()),
            local_hold_mae=float(details['hold_mae'][tested].mean()) if tested.any() else None,
            local_screen_mae=float(details['screen_mae'][tested].mean()) if tested.any() else None,
            local_additive_mae=float(details['additive_mae'][tested].mean()) if tested.any() else None,
            local_world_mae=float(details['world_mae'][tested].mean()) if tested.any() else None,
            raw_pair_delta_mae=float(raw_di[tested].mean()) if tested.any() else None)
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / 'hold-support.npz', held=hold, active=active,
                        approved=approved, strict_screen=strict, strict_world=strict_world,
                        model_codes=codes, **details)
    cv2.imwrite(str(args.out / 'candidate-00002.png'), candidate16)
    cv2.imwrite(str(args.out / 'held-pixels.png'), active.astype(np.uint8) * 255)
    end_code_hashes = {str(path.relative_to(ROOT)): digest(path) for path in code_paths}
    report = dict(status='conditional_local_hold_unaccepted', source_pair=[0, -1], source_time=time,
                  source_manifest=manifest, source_pixel_sha256=manifest[0]['pixel_sha256'],
                  prior_pixel_sha256=entry['pixel_sha256'], previous_report_sha256=digest(args.previous),
                  plate_sha256=digest(args.plate), opaque_sha256=digest(args.opaque),
                  baseline=str(args.baseline.resolve()), baseline_sha256=digest(args.baseline),
                  code_sha256_at_start=start_code_hashes, code_sha256_at_end=end_code_hashes,
                  code_changed_during_run=start_code_hashes != end_code_hashes,
                  inference_uses_manual_regions=False,
                  brightness_threshold_used_for_inference=False,
                  prior_observation_used_as_constraint=True, prior_is_not_independent_validation=True,
                  q0_pixels=int(active.sum()), strict_screen_only_pixels=int((strict & approved).sum()),
                  complete_observed_effective_fit_support=[15, 15], components=components,
                  world_competitor_uses_identical_fit_support=True,
                  constraints=dict(maximum_hold_channel_mae=1, minimum_background_channel_energy=4,
                                   minimum_gain=1, maximum_ratio=.5, per_channel_counterexample_margin=.25),
                  strict_screen_evidence=strict_report, regions=summaries,
                  synthetic_controls=synthetic_controls(),
                  unchanged_outside_q0_support=True, q0_native_source_pixels_exact=True,
                  unknown_plate_filled=False, generated_rgb=False,
                  limitations=['The same pair chooses q0; conditional residuals are not held-out accuracy.',
                               'q0 transition boundaries and rejected low-excitation holes can still create artifacts.',
                               'The observed plate and unchanged emitted drawing remain conditional assumptions.',
                               'The baseline image is hashed, but its renderer and timestamp were not independently replayed.',
                               'Evaluation brightness strata do not influence support or thresholds.'],
                  artifact_sha256={name:digest(args.out / name) for name in
                                   ('hold-support.npz', 'candidate-00002.png')})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(q0_pixels=int(active.sum()), regions=summaries)), flush=True)


def main():
    """Parse a source0-only held-light diagnostic, not an exporter configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--plate', type=Path, default=Path('work/long-plate/street-source0-neutral/observed-plate.npz'))
    parser.add_argument('--opaque', type=Path, default=Path('work/shot-masks/street0-11-joint-expanded-v3/masks.npz'))
    parser.add_argument('--previous', type=Path, default=Path('work/shot-audit/preceding-verified/report.json'))
    parser.add_argument('--baseline', type=Path, default=Path('work/additive-plate/street-source0/screen-blend-candidate-00002.png'))
    parser.add_argument('--transmission', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
