"""Assess an additive-light hypothesis using an observed, explicitly sparse plate.

Only complete observed operands are used. Opaque semantic masks exclude figures;
positive smooth source-minus-plate residual selects candidate emissive regions.
That photometric signature is a hypothesis, not a semantic light detector.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, warp_image, warp_validity
from probes.probe_temporal_plate import _save_panel, native_witness_metrics
from tools.layered import load_frames, output16


def effect_candidates(source, background, known, opaque):
    """Find positive smooth residual outside opaque masks without color/ROI prompts.

Normalized smoothing proposes support only; it never fills background RGB or
renders an unknown pixel. Missing silhouettes or changing illumination can also
produce this signature and remain possible false positives.
"""
    residual = source - background
    weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 2)
    smooth = cv2.GaussianBlur(residual * known[..., None], (0, 0), 2)
    smooth /= np.maximum(weight[..., None], 1e-5)
    outside = ~(cv2.dilate(opaque.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    proposed = known & outside & (weight > .5)
    proposed &= (smooth.min(axis=2) >= -3) & (smooth.max(axis=2) >= 6)
    proposed &= residual.min(axis=2) >= -8
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposed.astype(np.uint8), connectivity=4)
    large = stats[:, cv2.CC_STAT_AREA] >= 16
    large[0] = False
    return proposed & large[labels], smooth


def additive_fit(images, backgrounds, scope):
    """Compare held, additive, SCREEN-blend, and fitted transmission on common pixels.

The model is I_j-I_0=q*(B_j-B_0). A fit is conditional on an unchanged emitted
drawing; it does not establish that premise, nor extrapolate q across a redraw.
Flat background pixels are excluded because they do not identify transmission.
"""
    images, backgrounds, scope = np.asarray(images), np.asarray(backgrounds), np.asarray(scope)
    if (images.shape != backgrounds.shape or images.ndim != 4 or images.shape[-1] != 3
            or len(images) < 2 or scope.shape != images.shape[1:3] or scope.dtype != np.bool_
            or not np.isfinite(images).all() or not np.isfinite(backgrounds).all()):
        raise ValueError('matching finite images/backgrounds and a boolean scope are required')
    di = images[1:] - images[0]
    db = backgrounds[1:] - backgrounds[0]
    energy = np.sum(db * db, axis=(0, 3))
    supported = scope & (energy > 4) & (backgrounds[0].max(axis=2) < 254)
    if not supported.any():
        return dict(scope_pixels=int(scope.sum()), identified_pixels=0,
                    reason='background variation does not identify transmission')
    di, db = di[:, supported], db[:, supported]
    q = np.sum(db * di, axis=(0, 1)) / np.maximum(np.sum(db * db, axis=(0, 1)), 1e-8)
    screen_q_raw = (255 - images[0][supported]) / (255 - backgrounds[0][supported])
    screen_q = np.clip(screen_q_raw, 0, 1)
    return dict(scope_pixels=int(scope.sum()), identified_pixels=int(supported.sum()),
                q0_mae=float(np.abs(di).mean()), q1_mae=float(np.abs(di - db).mean()),
                screen_blend_mae=float(np.abs(di - db * screen_q).mean()),
                screen_blend_q_mean_bgr=screen_q.mean(axis=0).tolist(),
                screen_blend_q_p10_bgr=np.quantile(screen_q, .1, axis=0).tolist(),
                screen_blend_q_p90_bgr=np.quantile(screen_q, .9, axis=0).tolist(),
                screen_blend_out_of_range_pixels=int(((screen_q_raw < 0) | (screen_q_raw > 1)).any(axis=1).sum()),
                fitted_q_bgr=q.tolist(), fitted_q_mae=float(np.abs(di - db * q).mean()),
                caveat='Conditional on an unchanged emitted drawing; not an opacity certificate.')


def smooth_fit_inputs(images, backgrounds, validity, scope):
    """Use explicit finite Gaussian support with no unknown-placeholder leakage.

Every compared pixel requires all 9x9 background samples to be valid in every
observation. Smoothing never expands what was observed, and changing values in
unknown background pixels cannot affect the selected photometric measurements.
"""
    images, backgrounds, validity, scope = map(np.asarray, (images, backgrounds, validity, scope))
    if (images.shape != backgrounds.shape or images.ndim != 4 or images.shape[-1] != 3
            or len(images) < 2 or not np.isfinite(images).all() or not np.isfinite(backgrounds).all()
            or validity.shape != images.shape[:3] or validity.dtype != np.bool_
            or scope.shape != images.shape[1:3] or scope.dtype != np.bool_):
        raise ValueError('fit images and boolean validity/scope must have matching geometry')
    full = np.stack([cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                     for mask in validity])
    common = scope & np.logical_and.reduce(full)
    return (np.stack([cv2.GaussianBlur(f.astype(np.float32), (9, 9), 1) for f in images]),
            np.stack([cv2.GaussianBlur(b.astype(np.float32), (9, 9), 1) for b in backgrounds]), common)


def component_light_support(images, backgrounds, validity, candidate_mask, *,
                            min_pixels=128, min_coverage=.5, max_mae=3.,
                            min_gain=1., max_ratio=.6):
    """Select conditional light models from actual adjacent-frame observations.

Index zero is the reference source. A connected positive-residual proposal must
have informative, fully observed evidence over at least half its area, and a
fixed light model must substantially outperform holding its source pixels.
Returns accepted support, uint8 model codes (0 abstain, 1 additive, 2 SCREEN),
and reports keyed by the candidate mask's four-connected component labels.
The caller must still reject unknown current/target rendering footprints.
"""
    if (not isinstance(min_pixels, (int, np.integer)) or min_pixels < 1
            or not np.isfinite([min_coverage, max_mae, min_gain, max_ratio]).all()
            or not 0 <= min_coverage <= 1 or max_mae < 0 or min_gain < 0
            or not 0 <= max_ratio <= 1):
        raise ValueError('component gate thresholds must be finite and in their valid ranges')
    smooth_images, smooth_backgrounds, common = smooth_fit_inputs(
        images, backgrounds, validity, candidate_mask)
    candidate_mask, validity = np.asarray(candidate_mask), np.asarray(validity)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=4)
    accepted = np.zeros_like(candidate_mask)
    codes = np.zeros(candidate_mask.shape, np.uint8)
    reports = []
    for label in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[label])
        bounds = np.s_[y:y + height, x:x + width]
        scope = common[bounds] & (labels[bounds] == label)
        fit = additive_fit(smooth_images[:, y:y + height, x:x + width],
                           smooth_backgrounds[:, y:y + height, x:x + width], scope)
        coverage = fit['identified_pixels'] / area
        row = dict(component=label, bounds_xywh=[x, y, width, height], pixels=area,
                   accepted=False, selected_model=None, selected_mae=None,
                   informative_coverage=coverage, fit=fit)
        if not fit['identified_pixels']:
            row['reason'] = 'background variation does not identify transmission'
        else:
            code = 1 if fit['q1_mae'] <= fit['screen_blend_mae'] else 2
            error = fit['q1_mae'] if code == 1 else fit['screen_blend_mae']
            gain = fit['q0_mae'] - error
            ratio = error / max(fit['q0_mae'], 1e-8)
            row.update(selected_model='additive' if code == 1 else 'screen-blend',
                       selected_mae=error, hold_improvement=gain, error_ratio_to_hold=ratio)
            if fit['identified_pixels'] < min_pixels:
                row['reason'] = 'insufficient informative pixels'
            elif coverage < min_coverage:
                row['reason'] = 'insufficient informative component coverage'
            elif error > max_mae:
                row['reason'] = 'light model residual exceeds limit'
            elif gain < min_gain or ratio > max_ratio:
                row['reason'] = 'light model does not sufficiently outperform hold'
            else:
                support = (labels == label) & validity[0]
                accepted[support] = True
                codes[support] = code
                row.update(accepted=True, reason='conditional adjacent-observation model supported')
        reports.append(row)
    return accepted, codes, reports


def combine_component_evidence(candidate_mask, pair_evidence, *, min_pixels=128,
                               min_coverage=.5, max_mae=3., min_gain=1., max_ratio=.6):
    """Arbitrate adjacent-pair fits without ignoring reliable hold counterexamples.

Each evidence entry contains a reference-first source_pair and component reports
from component_light_support on this same candidate mask. A sufficiently covered
low-error hold that beats both light hypotheses vetoes the whole component.
High-residual redraws alone do not veto. Otherwise the lowest-MAE accepted pair
selects one model; exact ties retain input order, never average model parameters.
Returns uint8 model codes and one decision report per connected component.
"""
    candidate_mask = np.asarray(candidate_mask)
    if candidate_mask.ndim != 2 or candidate_mask.dtype != np.bool_:
        raise ValueError('candidate mask must be two-dimensional boolean support')
    if (not isinstance(min_pixels, (int, np.integer)) or min_pixels < 1
            or not np.isfinite([min_coverage, max_mae, min_gain, max_ratio]).all()
            or not 0 <= min_coverage <= 1 or max_mae < 0 or min_gain < 0
            or not 0 <= max_ratio <= 1):
        raise ValueError('arbitration thresholds must be finite and in their valid ranges')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=4)
    grouped = [[] for _ in range(count)]
    reference, seen_pairs = None, set()
    for evidence in pair_evidence:
        pair = evidence['source_pair']
        if (len(pair) != 2 or not all(isinstance(v, (int, np.integer)) for v in pair)
                or abs(pair[0] - pair[1]) != 1):
            raise ValueError('evidence requires an actual adjacent reference-first source pair')
        if reference is None:
            reference = pair[0]
        if pair[0] != reference or tuple(pair) in seen_pairs:
            raise ValueError('all evidence must use the same reference and distinct adjacent pairs')
        seen_pairs.add(tuple(pair))
        seen_components = set()
        for row in evidence['components']:
            label = row['component']
            if (not isinstance(label, (int, np.integer)) or not 0 < label < count
                    or label in seen_components or row['pixels'] != int(stats[label, cv2.CC_STAT_AREA])
                    or row['bounds_xywh'] != stats[label, :4].tolist()):
                raise ValueError('component evidence does not match the candidate mask')
            seen_components.add(label)
            grouped[label].append((list(pair), row))
    codes = np.zeros(candidate_mask.shape, np.uint8)
    decisions = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        accepted_pairs, vetoes = [], []
        for pair, row in grouped[label]:
            fit = row['fit']
            identified = fit['identified_pixels']
            if not isinstance(identified, (int, np.integer)) or not 0 <= identified <= area:
                raise ValueError('invalid informative component count')
            if identified < min_pixels or identified / area < min_coverage:
                continue
            hold, additive, screen = (fit[key] for key in ('q0_mae', 'q1_mae', 'screen_blend_mae'))
            if not np.isfinite([hold, additive, screen]).all() or min(hold, additive, screen) < 0:
                raise ValueError('identified component errors must be finite and nonnegative')
            transmitted = min(additive, screen)
            if (hold <= max_mae and transmitted - hold >= min_gain
                    and hold / max(transmitted, 1e-8) <= max_ratio):
                vetoes.append(pair)
            if row['accepted']:
                model = row['selected_model']
                error = row['selected_mae']
                if model not in ('additive', 'screen-blend'):
                    raise ValueError('accepted component has an unknown light model')
                measured = additive if model == 'additive' else screen
                if not np.isfinite(error) or abs(error - measured) > 1e-6:
                    raise ValueError('accepted model error differs from its photometric fit')
                if (error <= max_mae and hold - error >= min_gain
                        and error / max(hold, 1e-8) <= max_ratio):
                    accepted_pairs.append((error, pair, model))
        decision = dict(component=label, pixels=area, accepted=False, selected_model=None,
                        selected_mae=None, selected_source_pair=None, hold_veto_pairs=vetoes,
                        accepted_pair_count=len(accepted_pairs),
                        accepted_models=sorted({item[2] for item in accepted_pairs}))
        if vetoes:
            decision['reason'] = 'reliable adjacent hold evidence vetoes transmitted correction'
        elif not accepted_pairs:
            decision['reason'] = 'no accepted adjacent light model'
        else:
            error, pair, model = min(accepted_pairs, key=lambda item: item[0])
            codes[labels == label] = 1 if model == 'additive' else 2
            decision.update(accepted=True, selected_model=model, selected_mae=error,
                            selected_source_pair=pair,
                            reason='lowest-error accepted adjacent model without a hold veto')
        decisions.append(decision)
    return codes, decisions


def validate_bindings(plate_report, plate_hash, source_manifest, baseline_report, *,
                       analysis_hash, opaque_hash, time, output_index=2):
    """Bind a diagnostic to its producer artifact, sources, camera, and baseline method/time.

This validates recorded identities. The caller must additionally compare loaded
camera matrices and replay the native baseline bytes; metadata alone does not
establish that an image belongs to its recorded timestamp.
"""
    if plate_report.get('status') != 'diagnostic-complete-no-render':
        raise ValueError('plate producer did not finish its diagnostic')
    if plate_report.get('artifact_sha256', {}).get('observed-plate.npz') != plate_hash:
        raise ValueError('plate artifact hash differs from its producer record')
    count = len(source_manifest)
    if (not count or plate_report.get('source_manifest', [])[:count] != source_manifest
            or baseline_report.get('source_manifest', [])[:count] != source_manifest):
        raise ValueError('source manifest differs from plate or baseline provenance')
    if (plate_report.get('camera_sha256') != analysis_hash
            or baseline_report.get('candidate_provenance', {}).get('analysis_sha256') != analysis_hash):
        raise ValueError('plate and baseline camera-analysis identities differ')
    if baseline_report.get('candidate_npz_sha256') != opaque_hash:
        raise ValueError('opaque mask artifact differs from the baseline method')
    if (baseline_report.get('status') != 'complete' or baseline_report.get('operation') != 'union-screen'
            or baseline_report.get('candidate_context') != [0, count]):
        raise ValueError('baseline must be the completed matching-context union-screen render')
    rows = [r for r in baseline_report.get('frame_reports', []) if r.get('output_index') == output_index]
    if (len(rows) != 1 or rows[0].get('sample_kind') != 'interpolated'
            or abs(rows[0].get('time', -1) - time) > 1e-12
            or rows[0].get('frame') != int(np.floor(time))):
        raise ValueError('baseline output time or source-frame identity differs')
    return dict(plate_producer_artifact_verified=True, source_manifest_verified=True,
                camera_analysis_identity_verified=True, opaque_artifact_verified=True,
                baseline_operation='union-screen', baseline_output_index=output_index,
                baseline_source_time=time)


def verify_native_baseline(reference, replay):
    """Reject a baseline artifact whose RGB16 bytes differ from its native replay."""
    if (reference.dtype != np.uint16 or reference.shape != replay.shape
            or not np.array_equal(output16(replay), reference)):
        raise ValueError('baseline image bytes do not match an exact replay at the recorded time/method')


def main():
    """Save one native supported-only additive candidate and its held-run test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--plate', type=Path, default=Path('work/long-plate/street-source0-neutral/observed-plate.npz'))
    parser.add_argument('--opaque', type=Path, default=Path('work/shot-masks/street0-11-joint-expanded-v3/masks.npz'))
    parser.add_argument('--baseline', type=Path, default=Path('work/shot-renders/street0-11-joint-v3-union/candidate-00002.png'))
    parser.add_argument('--analysis', type=Path, default=Path('work/layered/street-classical-v2/analysis.npz'))
    parser.add_argument('--out', type=Path, default=Path('work/additive-plate/street-source0'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(dict(status='running')) + '\n')
    with np.load(args.plate) as data:
        plate, known, matrices = data['background'], data['known'], data['camera']
    with np.load(args.opaque) as data:
        opaque, indices = data['masks'], data['source_indices']
        opaque_camera = data['camera']
    manifest = []
    frames, _ = load_frames(args.shot, limit=len(indices), manifest=manifest)
    if (plate.shape != frames.shape[1:] or known.dtype != np.bool_ or known.shape != frames.shape[1:3]
            or not np.array_equal(indices[:4], np.arange(4)) or opaque.shape[1:] != known.shape):
        raise ValueError('plate and opaque masks must use the native source geometry')
    camera = CameraPath.from_matrices(matrices)
    time = 800 / 1001
    plate_hash = hashlib.sha256(args.plate.read_bytes()).hexdigest()
    opaque_hash = hashlib.sha256(args.opaque.read_bytes()).hexdigest()
    plate_report = json.loads(args.plate.with_name('report.json').read_text())
    baseline_report = json.loads(args.baseline.with_name('report.json').read_text())
    bindings = validate_bindings(plate_report, plate_hash, manifest, baseline_report,
                                 analysis_hash=hashlib.sha256(args.analysis.read_bytes()).hexdigest(),
                                 opaque_hash=opaque_hash, time=time)
    filename = re.fullmatch(r'candidate-(\d+)\.png', args.baseline.name)
    if filename is None or int(filename.group(1)) != 2:
        raise ValueError('baseline filename does not identify requested output 2')
    with np.load(args.analysis) as analysis:
        if (not np.array_equal(matrices, analysis['camera'])
                or not np.array_equal(opaque_camera, matrices[:len(indices)])
                or hashlib.sha256(matrices.tobytes()).hexdigest() != plate_report.get('camera_matrices_sha256')):
            raise ValueError('loaded plate/opaque/baseline camera matrices differ')
        classical = np.unpackbits(analysis['screen'][:len(indices)], axis=-1)[..., :known.shape[1]].astype(bool)
    transform = camera.at(time) @ np.linalg.inv(matrices[0])
    target = warp_image(plate, transform)
    target_valid = warp_validity(known, transform)
    effect, residual = effect_candidates(frames[0], plate, known, opaque[0])
    eligible = effect & target_valid
    baseline16 = cv2.imread(str(args.baseline), cv2.IMREAD_UNCHANGED)
    if baseline16 is None or baseline16.dtype != np.uint16 or baseline16.shape != frames[0].shape:
        raise ValueError('baseline must be a native RGB16 frame at source time 800/1001')
    replay = LayeredRenderer(frames, CameraPath.from_matrices(matrices[:len(frames)]),
                              screen_masks=classical | opaque).render(time)
    verify_native_baseline(baseline16, replay)
    bindings['baseline_rgb16_replay_exact'] = True
    bindings['camera_matrices_exact'] = True
    baseline = baseline16.astype(np.float32) / 257
    corrected = frames[0] + target - plate
    screen_q = np.clip((255 - frames[0]) / np.maximum(255 - plate, 1), 0, 1)
    screen_corrected = frames[0] + screen_q * (target - plate)
    candidate = baseline.copy()
    candidate[eligible] = np.clip(corrected[eligible], 0, 255)
    screen_candidate = baseline.copy()
    screen_candidate[eligible] = np.clip(screen_corrected[eligible], 0, 255)
    cv2.imwrite(str(args.out / 'candidate-00002.png'), output16(candidate))
    cv2.imwrite(str(args.out / 'screen-blend-candidate-00002.png'), output16(screen_candidate))
    cv2.imwrite(str(args.out / 'effect-candidates.png'), effect.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / 'effect-supported.png'), eligible.astype(np.uint8) * 255)
    cv2.imwrite(str(args.out / 'positive-residual.png'), output16(np.where(known[..., None], residual, 0)))
    _save_panel(args.out / 'comparison-00002.png', [frames[0], baseline, candidate, screen_candidate],
                ['Source', 'Opaque-mask union baseline', 'Supported additive q=1', 'Supported SCREEN blend'], width=480)
    backgrounds, validity = [], []
    for i in range(1, 4):
        motion = matrices[i] @ np.linalg.inv(matrices[0])
        backgrounds.append(warp_image(plate, motion))
        validity.append(warp_validity(known, motion))
    effect1, _ = effect_candidates(frames[1], backgrounds[0], validity[0], opaque[1])
    smooth_images, smooth_backgrounds, common = smooth_fit_inputs(
        frames[1:4], np.stack(backgrounds), np.stack(validity), effect1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(effect1.astype(np.uint8), connectivity=4)
    component_fits = []
    for label in sorted(range(1, count), key=lambda k: -stats[k, cv2.CC_STAT_AREA]):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 128:
            continue
        component_fits.append(dict(component=label, bounds_xywh=[x, y, w, h], pixels=area,
                                    fit=additive_fit(smooth_images, smooth_backgrounds,
                                                     common & (labels == label))))
    report = dict(status='experimental-unaccepted', inference_uses_manual_regions=False,
                   source_time=time, plate_sha256=plate_hash,
                   opaque_sha256=opaque_hash, bindings=bindings, source_manifest=manifest,
                   baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                   proposed_effect_pixels=int(effect.sum()), supported_effect_pixels=int(eligible.sum()),
                   unsupported_effect_pixels=int((effect & ~eligible).sum()),
                   changed_pixels=int(np.count_nonzero(np.max(np.abs(candidate - baseline), axis=2) > .1)),
                   clipped_effect_pixels=int((((corrected < 0) | (corrected > 255)).any(axis=2) & eligible).sum()),
                   conditional_native_controls=native_witness_metrics(frames[:3], matrices[:3], candidate, transform),
                   screen_blend_native_controls=native_witness_metrics(frames[:3], matrices[:3], screen_candidate, transform),
                   held_source1_3_additive_fit=additive_fit(smooth_images, smooth_backgrounds, common),
                   fit_filter=dict(kernel=[9, 9], sigma=1, validity_eroded_by_full_kernel=True),
                   adjacent_pair_fits=[dict(source_pair=[i + 1, i + 2],
                                            fit=additive_fit(smooth_images[i:i + 2],
                                                             smooth_backgrounds[i:i + 2], common))
                                       for i in range(2)],
                   automatic_effect_component_fits=component_fits,
                   limitations=['No B pixels are filled or extrapolated.',
                                'Unsupported effect pixels retain the prior candidate, including its defects.',
                                'A positive residual does not establish additive light or q=1.',
                                'Source0 is a redraw boundary; held-run q must not be carried to it as fact.'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
