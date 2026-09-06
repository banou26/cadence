#!/usr/bin/env python3
"""Cross-check local transmission using one observed held pair and sparse plate.

Fits are conditional on unchanged emitted light. Spatial holdouts test a local
model, not a new temporal observation, alpha ground truth or an interpolator.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import frame_names, load16
from cadence.layers import warp_image, warp_validity
from probes.probe_additive_plate import effect_candidates, smooth_fit_inputs
from probes.recompose_native_masks import validate_artifact
from tools.layered import load_frames


def digest(path):
    """Return an artifact SHA-256."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def local_transmission(di, db, prior, training, *, window=33, ridge=1, intercept=False):
    """Fit spatially pooled per-channel q with a training-only SCREEN prior.

The q prior is averaged over training pixels, never taken from a held-out
target. Training support, predictor excitation and out-of-range slopes remain
explicit. q is clipped to [0,1] only after recording the raw fit.
"""
    if (di.shape != db.shape or di.shape != prior.shape or di.ndim != 3
            or di.shape[-1] != 3 or training.shape != di.shape[:2] or training.dtype != np.bool_
            or window < 3 or window % 2 != 1 or ridge <= 0):
        raise ValueError('invalid local transmission arrays or configuration')
    weight = training.astype(np.float32)
    if not all(np.isfinite(values[training]).all() for values in (di, db, prior)):
        raise ValueError('training operands must be finite')
    train_i, train_b, train_prior = [np.where(training[..., None], values, 0)
                                   for values in (di, db, prior)]

    def pool(array):
        return cv2.boxFilter(array, -1, (window, window), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)

    count = pool(weight)
    denominator = np.maximum(count[..., None], 1)
    mean_i = pool(train_i) / denominator
    mean_b = pool(train_b) / denominator
    mean_prior = pool(train_prior) / denominator
    energy = pool(train_b * train_b) / denominator
    cross = pool(train_i * train_b) / denominator
    variance = np.maximum(energy - mean_b * mean_b, 0)
    slope_energy = variance if intercept else energy
    slope_cross = cross - mean_b * mean_i if intercept else cross
    raw = (slope_cross + ridge * mean_prior) / (slope_energy + ridge)
    q = np.clip(raw, 0, 1)
    offset = mean_i - q * mean_b if intercept else np.zeros_like(q)
    identified = (count[..., None] >= 16) & (slope_energy >= 4)
    return dict(q=q, raw_q=raw, offset=offset, identified=identified,
                count=count, energy=slope_energy, prior=mean_prior)


def spatial_folds(common, *, block=16, guard=4):
    """Create complementary spatial holdouts with disjoint 9x9 input footprints."""
    yy, xx = np.indices(common.shape)
    parity = ((xx // block + yy // block) % 2).astype(bool)
    kernel = np.ones((2 * guard + 1, 2 * guard + 1), np.uint8)
    interiors = [cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                           borderValue=0) > 0 for mask in (parity, ~parity)]
    return [(common & interiors[0], common & interiors[1]),
            (common & interiors[1], common & interiors[0])]


def compare_models(di, db, screen, fitted, scope):
    """Compare all predictions on the same identified per-channel samples."""
    keep = scope[..., None] & fitted['identified']
    predictions = dict(q0=np.zeros_like(di), q1=db, screen=db * screen,
                       local_q=db * fitted['q'] + fitted['offset'])
    result = dict(identified_channel_samples=keep.sum(axis=(0, 1)).tolist(), models={})
    for name, prediction in predictions.items():
        residual = np.abs(di - prediction)
        result['models'][name] = dict(
            mae_bgr=[float(residual[..., c][keep[..., c]].mean()) if keep[..., c].any() else None
                     for c in range(3)],
            pooled_mae=float(residual[keep].mean()) if keep.any() else None)
    return result


def summarize_q(fit, screen, regions):
    """Describe source-derived regions without using inspection coordinates."""
    result = {}
    for name, region in regions.items():
        row = dict(pixels=int(region.sum()), channels=[])
        for channel in range(3):
            keep = region & fit['identified'][..., channel]
            q, raw = fit['q'][..., channel][keep], fit['raw_q'][..., channel][keep]
            row['channels'].append(dict(identified_pixels=int(keep.sum()),
                q_quantiles=np.quantile(q, [.1, .5, .9]).tolist() if q.size else None,
                raw_q_quantiles=np.quantile(raw, [.1, .5, .9]).tolist() if q.size else None,
                screen_q_quantiles=np.quantile(screen[..., channel][keep], [.1, .5, .9]).tolist()
                if q.size else None,
                background_energy_quantiles=np.quantile(fit['energy'][..., channel][keep], [.1, .5, .9]).tolist()
                if q.size else None,
                raw_q_outside_unit_fraction=float(((raw < 0) | (raw > 1)).mean()) if q.size else None))
        result[name] = row
    return result


def run(args):
    """Fit and cross-check fields without generating candidate RGB or filling B."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    code_hash = digest(Path(__file__))
    plate_report = json.loads(args.plate.with_name('report.json').read_text())
    prior_report = json.loads(args.previous.read_text())
    if not validate_artifact(plate_report, args.plate):
        raise ValueError('observed plate needs producer-hashed provenance')
    with np.load(args.plate) as data:
        plate, known, camera = data['background'].copy(), data['known'].copy(), data['camera'].copy()
    with np.load(args.opaque) as data:
        opaque = data['masks'][0].copy()
    manifest = []
    sources, _ = load_frames(args.shot, limit=1, manifest=manifest)
    if (plate_report['source_manifest'][0] != manifest[0]
            or prior_report['source_manifest'][0] != manifest[0]):
        raise ValueError('observed plate, prior frame and source0 manifests differ')
    previous_entry = next(row for row in prior_report['frames'] if row['source_index'] == -1)
    previous16 = load16(str(Path(prior_report['context']) / previous_entry['name']))
    if hashlib.sha256(previous16.tobytes()).hexdigest() != previous_entry['pixel_sha256']:
        raise ValueError('preceding source differs from its verified pixel digest')
    images = np.stack((previous16.astype(np.float32) / 257, sources[0]))
    reverse = np.linalg.inv(np.asarray(prior_report['selected_previous_to_source']))
    backgrounds = np.stack((warp_image(plate, reverse), plate))
    validity = np.stack((warp_validity(known, reverse), known))
    scope, light = effect_candidates(sources[0], plate, known, opaque)
    smooth_i, smooth_b, common = smooth_fit_inputs(images, backgrounds, validity, scope)
    di, db = smooth_i[1] - smooth_i[0], smooth_b[1] - smooth_b[0]
    screen = np.clip((255 - smooth_i[1]) / np.maximum(255 - smooth_b[1], 1), 0, 1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(scope.astype(np.uint8), connectivity=4)
    biggest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1) if count > 1 else 0
    component = (labels == biggest) & common if biggest else np.zeros_like(common)
    intensity = light.max(axis=2)
    thresholds = {fraction:float(np.quantile(intensity[component], fraction)) if component.any() else np.inf
                  for fraction in (.75, .9, .95)}
    distance = distance_transform_edt(labels == biggest) if biggest else np.zeros_like(intensity)
    regions = dict(all_effect=common, largest_component=component,
                   brightest_quartile=component & (intensity >= thresholds[.75]),
                   brightest_decile=component & (intensity >= thresholds[.9]),
                   brightest_five_percent=component & (intensity >= thresholds[.95]),
                   deep_interior=component & (distance >= .6 * distance.max()))
    full = local_transmission(di, db, screen, common)
    folds = spatial_folds(common)
    comparisons, parameter_stability = [], []
    for window in (17, 33, 65):
        for ridge in (.25, 1, 4):
            parameter_fit = local_transmission(di, db, screen, common, window=window, ridge=ridge)
            parameter_stability.append(dict(window=window, ridge=ridge,
                q_summary=summarize_q(parameter_fit, screen, regions),
                residuals={name:compare_models(di, db, screen, parameter_fit, region)
                           for name, region in regions.items()}))
            for with_intercept in (False, True):
                for fold, (training, testing) in enumerate(folds):
                    fit = local_transmission(di, db, screen, training,
                                             window=window, ridge=ridge, intercept=with_intercept)
                    row = dict(window=window, ridge=ridge, intercept=with_intercept, fold=fold,
                               training_pixels=int(training.sum()), testing_pixels=int(testing.sum()), regions={})
                    for name, region in regions.items():
                        row['regions'][name] = compare_models(di, db, screen, fit, testing & region)
                    if with_intercept:
                        identified = testing[..., None] & fit['identified']
                        row['offset_absolute_mean'] = float(np.abs(fit['offset'][identified]).mean()) if identified.any() else None
                    comparisons.append(row)
    perturbations = []
    for sigma in (.5, 1, 2):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            noisy_images = images + rng.normal(0, sigma, images.shape).astype(np.float32)
            noisy_plate = plate + rng.normal(0, sigma, plate.shape).astype(np.float32)
            noisy_backgrounds = np.stack((warp_image(noisy_plate, reverse), noisy_plate))
            ni, nb, valid = smooth_fit_inputs(noisy_images, noisy_backgrounds, validity, scope)
            nd, bd = ni[1] - ni[0], nb[1] - nb[0]
            ns = np.clip((255 - ni[1]) / np.maximum(255 - nb[1], 1), 0, 1)
            fit = local_transmission(nd, bd, ns, valid)
            region_rows = {}
            for name, region in regions.items():
                keep = region[..., None] & full['identified'] & fit['identified']
                delta = np.abs(fit['q'] - full['q'])
                region_rows[name] = dict(samples=int(keep.sum()),
                    q_delta_mae=float(delta[keep].mean()) if keep.any() else None,
                    q_delta_p95=float(np.quantile(delta[keep], .95)) if keep.any() else None)
            perturbations.append(dict(raw_rgb_noise_sigma=sigma, seed=seed, regions=region_rows))
    camera_checks = []
    for dx, dy in ((-.25, 0), (.25, 0), (0, -.25), (0, .25)):
        moved = reverse.copy()
        moved[:2, 2] += [dx, dy]
        alternate = np.stack((warp_image(plate, moved), plate))
        alternate_valid = np.stack((warp_validity(known, moved), known))
        ni, nb, valid = smooth_fit_inputs(images, alternate, alternate_valid, scope)
        fit = local_transmission(ni[1] - ni[0], nb[1] - nb[0], screen, valid)
        rows = {}
        for name, region in regions.items():
            keep = region[..., None] & full['identified'] & fit['identified'] & valid[..., None]
            delta = np.abs(fit['q'] - full['q'])
            rows[name] = dict(samples=int(keep.sum()), q_delta_mae=float(delta[keep].mean()) if keep.any() else None,
                              q_delta_p95=float(np.quantile(delta[keep], .95)) if keep.any() else None)
        camera_checks.append(dict(previous_plate_perturbation_xy=[dx, dy], regions=rows))
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / 'transmission.npz', q=full['q'], raw_q=full['raw_q'],
                        identified=full['identified'], energy=full['energy'], common=common,
                        q_screen=screen, di=di, db=db, effect_scope=scope,
                        bright_core=regions['brightest_quartile'], deep_interior=regions['deep_interior'],
                        brightest_decile=regions['brightest_decile'],
                        brightest_five_percent=regions['brightest_five_percent'])
    for name, values in (('local-q', full['q']), ('screen-q', screen)):
        visualization = np.where(common[..., None], values, 0)
        cv2.imwrite(str(args.out / f'{name}-bgr.png'), np.rint(255 * np.clip(visualization, 0, 1)).astype(np.uint8))
    report = dict(status='diagnostic_local_transmission_not_accepted', source_pair=[-1, 0],
                  inference_uses_manual_regions=False, generated_rgb=False, unknown_plate_filled=False,
                  source_manifest=manifest, preceding_pixel_sha256=previous_entry['pixel_sha256'],
                  plate_sha256=digest(args.plate), prior_report_sha256=digest(args.previous),
                  opaque_sha256=digest(args.opaque), code_sha256=code_hash,
                  full_valid_effect_pixels=int(common.sum()), effect_pixels=int(scope.sum()),
                  largest_effect_component_xywh=stats[biggest, :4].tolist() if biggest else None,
                  default_fit=dict(window=33, ridge=1, intercept=False,
                                   minimum_background_energy=4, minimum_training_pixels=16),
                  filter=dict(kernel=9, sigma=1, complete_observed_footprint_required=True),
                  spatial_holdout=dict(block=16, guard=4, complementary_folds=2,
                                       train_and_test_source_image_filter_footprints_disjoint=True,
                                       plate_observations_share_the_same_reference_plate=True),
                  q_summary=summarize_q(full, screen, regions),
                  full_fit_residuals={name:compare_models(di, db, screen, full, region)
                                      for name, region in regions.items()},
                  spatial_cross_validation=comparisons, noise_stability=perturbations,
                  parameter_stability=parameter_stability,
                  camera_sensitivity=camera_checks,
                  limitations=['Only one temporal difference is observed; q is not identifiable per pixel without a spatial assumption.',
                               'Unchanged emission and correct plate/color alignment are model assumptions, not established by a low fit error.',
                               'Spatial holdouts test local transfer, not an independently withheld animation frame.',
                               'Known plate validity does not certify the plate has the correct light/color at this time.',
                               'Noise trials do not represent arbitrary systematic plate bias or changing emitted drawings.',
                               'A transmission field is not a solved alpha matte or evidence of artifact-free interpolation.'],
                  artifact_sha256={'transmission.npz':digest(args.out / 'transmission.npz')})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=report['status'], common=int(common.sum()),
                          q_summary=report['q_summary']['brightest_quartile'])), flush=True)


def main():
    """Parse immutable observed inputs for a transmission-only diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--plate', type=Path, default=Path('work/long-plate/street-source0-neutral/observed-plate.npz'))
    parser.add_argument('--opaque', type=Path, default=Path('work/shot-masks/street0-11-joint-expanded-v3/masks.npz'))
    parser.add_argument('--previous', type=Path, default=Path('work/shot-audit/preceding-verified/report.json'))
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
