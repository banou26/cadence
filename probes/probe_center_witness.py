"""Experimental raw-center counterexamples to patch-based motion uniqueness.

This is veto-only evidence, not center-color motion selection or a layer mask.
The comparison limit is a nuisance envelope, not a statistical probability.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.grain import grain_bands
from cadence.motion_evidence import (AMBIGUOUS, _frames, compare_grain_motion_pixels,
                                     compare_motion_pixels)


@dataclass(frozen=True)
class CenterWitness:
    labels: np.ndarray
    raw_z: np.ndarray
    valid: np.ndarray
    compatible: np.ndarray
    retained: np.ndarray
    limit: float


def center_witness(first, second, evidence, *, limit=4.):
    """Withdraw uniqueness if any alternative fits its raw center sample.

    ``evidence`` must describe these same input frames and candidate matrices.
    No candidate's neighborhood score can exclude it from this counterexample
    test. Unknown center sampling/calibration also withholds uniqueness. Source
    warping uses the same bilinear convention as the patch evidence. Its raw
    sample footprint has no morphological erosion or neighborhood expansion.
    """
    first, second = _frames(first, second)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('positive finite center limit is required')
    h, w = first.shape[:2]
    count = len(evidence.matrices)
    if evidence.labels.shape != (h, w):
        raise ValueError('evidence must match input frame dimensions')
    labels = evidence.labels.copy()
    raw_z = np.full((count, h, w), np.inf, np.float32)
    valid = np.zeros((count, h, w), bool)
    reliable = all(profile.reliable for profile in evidence.profiles)
    for index, matrix in enumerate(evidence.matrices):
        footprint = cv2.warpAffine(np.ones((h, w), np.float32), matrix[:2], (w, h),
                                   flags=cv2.INTER_LINEAR)
        valid[index] = (footprint == 1) & reliable & bool(evidence.calibrated[index])
        warped = cv2.warpAffine(first, matrix[:2], (w, h), flags=cv2.INTER_LINEAR)
        # First generator item is exactly BGR and opponent colors, unfiltered.
        residual = next(grain_bands(warped - second))
        scale = np.maximum(evidence.source_band_sigma[index, 0]
                           + evidence.profiles[1].band_sigma[0], .5)
        if not np.isfinite(scale).all():
            valid[index] = False
            continue
        score = (np.abs(residual) / scale).max(axis=2)
        raw_z[index, valid[index]] = score[valid[index]]
    compatible = valid & (raw_z <= limit)
    retained = np.zeros((h, w), bool)
    if count:
        selected = np.maximum(labels, 0)
        selected_fits = np.take_along_axis(compatible, selected[None], axis=0)[0]
        retained = ((labels >= 0) & valid.all(axis=0) & selected_fits
                    & (compatible.sum(axis=0) == 1))
    labels[(labels >= 0) & ~retained] = AMBIGUOUS
    for value in (labels, raw_z, valid, compatible, retained):
        value.setflags(write=False)
    return CenterWitness(labels, raw_z, valid, compatible, retained, float(limit))


def _layer_counts(labels, matrices, true_matrix, visible):
    yy, xx = np.indices(visible.shape)
    points = np.stack((xx, yy), axis=-1)
    assigned = visible & (labels >= 0)
    wrong = np.zeros(visible.shape, bool)
    for index, matrix in enumerate(matrices):
        delta = matrix @ np.linalg.inv(true_matrix)
        projected = points @ delta[:2, :2].T + delta[:2, 2]
        error = np.linalg.norm(projected - points, axis=2)
        wrong |= assigned & (labels == index) & (error > 1)
    return dict(visible=int(visible.sum()), assigned=int(assigned.sum()), wrong=int(wrong.sum()),
                correct=int((assigned & ~wrong).sum())), wrong


def run_frozen(report_path, output):
    # Fixtures and oracle imports remain exclusively in the evaluation driver.
    from eval.recovery_fixture import make_recovery_suite
    from eval.recovery_holdout import make_recovery_holdout

    report = json.loads(report_path.read_text())
    frozen = report_path.parent
    output.mkdir(parents=True, exist_ok=True)
    paths = ('cadence/motion_evidence.py', 'cadence/grain.py',
             'eval/recovery_fixture.py', 'eval/recovery_holdout.py')
    for path in paths:
        digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if digest != report['code_sha256'][path]:
            raise ValueError(f'frozen producer mismatch: {path}')
    cases = {case.name: case for case in (*make_recovery_suite(), *make_recovery_holdout())}
    targets = [('similarity_redraw', 4), ('similarity_redraw', 2), ('similarity_redraw', 3),
               ('translation_pause', 3), ('holdout_spaced_figures', 2)]
    rows = []
    for name, index in targets:
        case = cases[name]
        saved = report['synthetic'][name]['pairs'][index]
        pair = case.observations.pair(index)
        for key, frame in (('source', pair.source), ('target', pair.target)):
            assert hashlib.sha256(frame.tobytes()).hexdigest() == saved[f'{key}_pixels_sha256']
        archive = np.load(frozen / 'synthetic' / name / f'pair-{index:03d}' / 'evidence.npz')
        matrices = archive['candidate_matrices']
        measured = np.asarray(saved['evidence']['measured_candidates'], bool)
        original = compare_grain_motion_pixels(pair.source, pair.target, matrices, measured=measured)
        iid = compare_motion_pixels(pair.source, pair.target, matrices, measured=measured)
        np.testing.assert_array_equal(original.labels, archive['labels'])
        np.testing.assert_array_equal(iid.labels, archive['iid_labels'])
        proposals = saved['discovery']['hypotheses']
        all_matrices = [np.asarray(item['matrix']) for item in proposals]
        all_measured = [item['validated'] for item in proposals]
        if not any(np.array_equal(matrix, np.eye(3)) for matrix in all_matrices):
            all_matrices.append(np.eye(3))
            all_measured.append(False)
        all_evidence = compare_grain_motion_pixels(pair.source, pair.target, all_matrices,
                                                   measured=np.asarray(all_measured, bool))
        variants = {'iid': iid, 'grain': original, 'all_proposals_grain': all_evidence}
        for bank, evidence in (('same', original), ('all', all_evidence)):
            for limit in (3., 4., 5.):
                variants[f'{bank}_center_{limit:g}'] = center_witness(
                    pair.source, pair.target, evidence, limit=limit)
        truth = case.truth.pair(index)
        alpha = case.truth._composite(pair.target_time)[1]['background']
        opaque = alpha >= 1 - 1e-6
        source_alpha = case.truth._composite(pair.source_time)[1]['background']
        # Evaluation only: no erosion, just the true bilinear source footprint.
        source_bg = cv2.warpAffine((source_alpha >= 1 - 1e-6).astype(np.float32),
                                   truth.transforms['background'][:2], opaque.shape[::-1],
                                   flags=cv2.INTER_LINEAR) >= 1 - 1e-6
        mutual_opaque = opaque & source_bg
        distance = cv2.distanceTransform(opaque.astype(np.uint8), cv2.DIST_L2, 5)
        locations = dict(mixed=truth.target_visible_masks['background'] & ~opaque,
                         opaque_near=opaque & (distance <= 8),
                         opaque_far=opaque & (distance > 8))
        layer_rows, location_rows, source_visibility_rows, wrong_maps = {}, {}, {}, {}
        for layer, mask in truth.target_visible_masks.items():
            layer_rows[layer] = {}
            for mode, value in variants.items():
                geometry = all_evidence.matrices if mode.startswith('all') else original.matrices
                counts, wrong = _layer_counts(value.labels, geometry, truth.transforms[layer], mask)
                layer_rows[layer][mode] = counts
                if layer == 'background':
                    location_rows[mode] = {key: int((wrong & region).sum())
                                           for key, region in locations.items()}
                    source_visibility_rows[mode] = dict(
                        opaque_mutual=int((wrong & mutual_opaque).sum()),
                        opaque_source_not_fully_bg=int((wrong & opaque & ~source_bg).sum()),
                        conservative_unchanged_support=int((wrong & truth.target_masks['background']).sum()))
                    wrong_maps[mode] = wrong
        shown = np.rint(pair.target).clip(0, 255).astype(np.uint8)
        overlay = shown.copy()
        overlay[wrong_maps['grain']] = (50, 50, 240)
        overlay[wrong_maps['same_center_4']] = (0, 220, 255)
        cv2.imwrite(str(output / f'{name}-{index:03d}.png'), np.concatenate((shown, overlay), axis=1))
        rows.append(dict(case=name, pair=index, layers=layer_rows,
                         background_locations=location_rows,
                         background_source_visibility=source_visibility_rows))
    return rows


def thin_controls():
    rows = []
    matrix = np.array([[1, 0, 6], [0, 1, 0], [0, 0, 1]], np.float64)
    for contrast in (6, 12, 24, 48):
        for sigma in (0., 1.):
            rng = np.random.default_rng(802)
            noise = cv2.GaussianBlur(rng.normal(size=(192, 256)).astype(np.float32), (0, 0), 1.2)
            noise *= sigma / noise.std()
            noise = np.repeat(noise[..., None], 3, axis=2)
            clean = np.full(noise.shape, 120, np.float32)
            cv2.line(clean, (70, 70), (180, 115), (120 - contrast,) * 3, 1)
            moved = cv2.warpAffine(clean, matrix[:2], clean.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
            first, second = clean + noise, moved + noise
            original = compare_grain_motion_pixels(first, second, [np.eye(3), matrix])
            variants = {'grain': original}
            for limit in (3., 4., 5.):
                variants[f'center_{limit:g}'] = center_witness(first, second, original, limit=limit)
            # Exact one-pixel authored ink, not an expanded neighborhood.
            ink = moved[..., 0] < 120
            scope = np.zeros(ink.shape, np.uint8)
            cv2.line(scope, (76, 70), (186, 115), 1, 3)
            scopes = dict(ink=ink, surrounding=scope.astype(bool) & ~ink)
            counts = {key: {name: dict(translated_label=int(((value.labels == 1) & mask).sum()),
                                       identity_label=int(((value.labels == 0) & mask).sum()),
                                       total=int(mask.sum()))
                            for name, value in variants.items()} for key, mask in scopes.items()}
            rows.append(dict(contrast=contrast, colored_grain_sigma=sigma, counts=counts,
                             note='Only authored ink identifies motion; flat surrounding pixels do not.'))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'work/motion-recovery/grain-aware-controlled-v1/report.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'work/shot-audit/center-witness-v1')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    rows = run_frozen(args.report, args.output)
    result = dict(scope='Posthoc fixed-geometry raw-center veto, not object masks or validation.',
                  source_report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  exact_original_labels_replayed=True, limit=4., limits=[3., 4., 5.],
                  rows=rows, thin_controls=thin_controls())
    (args.output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
