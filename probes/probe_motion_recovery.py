"""Audit source-only geometric discovery, without claiming recovered clean cels.

Inference receives only two flattened BGR frames. Independent fixture truth is
used afterwards for per-layer errors and coverage; it never selects candidates.
Native outputs are correspondence/compatibility diagnostics, not interpolations.
"""
import argparse
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.motion_discovery import discover_pair_motions
from cadence.center_evidence import (CenterMotionEvidence, ReciprocalMotionEvidence,
                                     restrict_motion_centers, restrict_reciprocal_centers)
from cadence.motion_evidence import (AMBIGUOUS, UNEXPLAINED, UNOBSERVED,
                                     GrainMotionEvidence, compare_grain_motion_pixels, compare_motion_pixels)
from tools.layered import load_frames, preview


PALETTE = [(80, 220, 100), (240, 175, 50), (90, 90, 245), (215, 90, 210),
           (40, 220, 240), (225, 160, 150), (150, 230, 180), (180, 160, 240)]


@dataclass
class PairInference:
    discovery: object
    evidence: object
    candidate_indices: list


def infer_pair(first, second, *, noise_model='iid'):
    """The entire inference boundary: flattened pixels in, evidence out."""
    if noise_model not in ('iid', 'correlated', 'correlated-center', 'correlated-reciprocal'):
        raise ValueError('unknown pixel evidence model')
    first, second = np.array(first, copy=True), np.array(second, copy=True)
    discovery = discover_pair_motions(first, second)
    indices = [i for i, hypothesis in enumerate(discovery.hypotheses) if hypothesis.validated]
    matrices = [discovery.hypotheses[i].matrix for i in indices]
    # Identity is an unfitted competing explanation, never a discovered layer.
    if matrices and not any(np.array_equal(matrix, np.eye(3)) for matrix in matrices):
        matrices.append(np.eye(3))
        indices.append(None)
    compare = compare_motion_pixels if noise_model == 'iid' else compare_grain_motion_pixels
    evidence = compare(first, second, matrices,
                       measured=np.asarray([index is not None for index in indices], bool))
    if noise_model in ('correlated-center', 'correlated-reciprocal'):
        evidence = restrict_motion_centers(first, second, evidence)
    if noise_model == 'correlated-reciprocal':
        evidence = restrict_reciprocal_centers(first, second, evidence)
    return PairInference(discovery, evidence, indices)


def evidence_stages(inference):
    """Recover the already computed stages with their own labels and summary types."""
    evidence = inference.evidence
    result = {'patch' if isinstance(evidence, GrainMotionEvidence) else 'iid': inference}
    def stage(kind, labels):
        values = {field.name: getattr(evidence, field.name) for field in fields(kind)}
        values['labels'] = labels
        return PairInference(inference.discovery, kind(**values), inference.candidate_indices)
    if isinstance(evidence, CenterMotionEvidence):
        result['patch'] = stage(GrainMotionEvidence, evidence.patch_labels)
    if isinstance(evidence, ReciprocalMotionEvidence):
        result['center'] = stage(CenterMotionEvidence, evidence.center_labels)
        result['reciprocal'] = inference
    elif isinstance(evidence, CenterMotionEvidence):
        result['center'] = inference
    return result


def iid_comparison(first, second, inference):
    """Hold discovered geometry fixed while changing only the pixel noise model."""
    evidence = compare_motion_pixels(first, second, inference.evidence.matrices,
                                     measured=inference.evidence.measured)
    return PairInference(inference.discovery, evidence, inference.candidate_indices)


def _points(mask, step=4):
    yy, xx = np.where(mask)
    selected = (yy % step == 0) & (xx % step == 0)
    return np.column_stack((xx[selected], yy[selected])).astype(np.float64)


def _project(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _statistics(error):
    return dict(samples=int(len(error)), mean=float(np.mean(error)) if len(error) else None,
                p90=float(np.percentile(error, 90)) if len(error) else None,
                maximum=float(np.max(error)) if len(error) else None,
                over_one_pixel=int((error > 1.).sum()))


def evaluate_pair(inference, truth):
    """Post-inference layer-specific geometry errors, with all misses retained."""
    rows = {}
    for name, matrix in truth.transforms.items():
        identifiable = getattr(truth, 'clean_motion_identifiable', {}).get(name, True)
        source_points = _points(truth.feature_masks[name])
        candidates = []
        for index, hypothesis in enumerate(inference.discovery.hypotheses):
            errors = np.linalg.norm(_project(source_points, hypothesis.matrix)
                                    - _project(source_points, matrix), axis=1)
            candidates.append(dict(index=index, validated=bool(hypothesis.validated),
                                   error=_statistics(errors)))
        ranked = [item for item in candidates if item['validated'] and item['error']['p90'] is not None]
        best = min(ranked, key=lambda item: item['error']['p90']) if ranked and identifiable else None
        scopes = {}
        for scope, mask in (('unchanged_visible', truth.target_masks[name]),
                            ('all_visible', truth.target_visible_masks[name])):
            assigned = mask & (inference.evidence.labels >= 0)
            errors, target_errors = [], []
            for index, proposed in enumerate(inference.evidence.matrices):
                yy, xx = np.where(assigned & (inference.evidence.labels == index))
                points = np.column_stack((xx, yy)).astype(np.float64)
                if len(points):
                    errors.append(np.linalg.norm(_project(points, np.linalg.inv(proposed))
                                                 - _project(points, np.linalg.inv(matrix)), axis=1))
                    target_errors.append(np.linalg.norm(_project(points, proposed @ np.linalg.inv(matrix))
                                                        - points, axis=1))
            error = np.concatenate(errors) if errors else np.empty(0)
            target_error = np.concatenate(target_errors) if target_errors else np.empty(0)
            scopes[scope] = dict(eligible_pixels=int(mask.sum()), assigned_pixels=int(assigned.sum()),
                                 unsupported_assignments=int(assigned.sum()) if not identifiable else 0,
                                 coverage=float(assigned.sum() / mask.sum()) if mask.any() else None,
                                 inverse_geometry_error=_statistics(error),
                                 target_geometry_error=_statistics(target_error),
                                 units=dict(inverse_geometry_error='source pixels',
                                            target_geometry_error='target pixels'))
        rows[name] = dict(drawing_same=bool(truth.drawing_same[name]), clean_motion_identifiable=identifiable,
                          best_validated_candidate=best, all_candidates=candidates, scopes=scopes)
    return rows


def evidence_pixels(inference):
    labels = inference.evidence.labels
    evidence = np.full((*labels.shape, 3), 52, np.uint8)
    evidence[labels == UNEXPLAINED] = (85, 65, 135)
    evidence[labels == UNOBSERVED] = (12, 12, 12)
    for index, hypothesis_index in enumerate(inference.candidate_indices):
        color = (210, 210, 210) if hypothesis_index is None else PALETTE[hypothesis_index % len(PALETTE)]
        evidence[labels == index] = color
    return evidence


def diagnostic_panel(first, second, inference, title):
    """Show discovered feature groups separately from conditional pixel evidence."""
    h, w = first.shape[:2]
    source = preview(first)
    target = preview(second)
    points = source.copy()
    for index, hypothesis in sorted(enumerate(inference.discovery.hypotheses),
                                    key=lambda item: item[1].validated):
        color = PALETTE[index % len(PALETTE)] if hypothesis.validated else (130, 130, 130)
        for item in hypothesis.support_indices:
            a = tuple(np.rint(inference.discovery.source_points[item]).astype(int))
            b = tuple(np.rint(inference.discovery.target_points[item]).astype(int))
            cv2.circle(points, a, max(2, w // 500), color, -1, cv2.LINE_AA)
            cv2.line(points, a, b, color, 1, cv2.LINE_AA)
    evidence = evidence_pixels(inference)
    def tile(pixels, label):
        if w > 960:
            pixels = cv2.resize(pixels, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
        result = cv2.copyMakeBorder(pixels, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(result, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .47, (235, 235, 235), 1, cv2.LINE_AA)
        return result
    panel = np.concatenate((np.concatenate((tile(source, 'Observed source'), tile(target, 'Observed next source')), axis=1),
                            np.concatenate((tile(points, 'Feature motions: colored = validated, gray = unsupported'),
                                            tile(evidence, 'Pixel evidence: gray = ambiguous, mauve = unexplained')), axis=1)), axis=0)
    panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title + ' | diagnostic only, not an interpolated frame', (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .47, (235, 235, 235), 1, cv2.LINE_AA)
    return panel


def grain_comparison_panel(first, second, inference, baseline, title):
    """Display unchanged inputs, fixed-candidate A/B maps, and independent fine evidence."""
    h, w = first.shape[:2]
    def tile(pixels, label):
        if w > 960:
            pixels = cv2.resize(pixels, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
        result = cv2.copyMakeBorder(pixels, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(result, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .42,
                    (235, 235, 235), 1, cv2.LINE_AA)
        return result
    evidence = inference.evidence
    structure = preview(np.repeat((evidence.texture > evidence.structure_floor)[..., None] * 255, 3, axis=2))
    fine = np.full((h, w, 3), 12, np.uint8)
    if len(evidence.matrices) and evidence.calibrated[0]:
        fine[evidence.valid[0]] = (52, 52, 52)
        fine[evidence.valid[0] & (evidence.fine_z[0] > evidence.fine_limit)] = (70, 100, 240)
    rows = [(tile(preview(first), 'Observed source: pixels unchanged'),
             tile(preview(second), 'Observed next source: pixels unchanged')),
            (tile(evidence_pixels(baseline), 'Old IID evidence: color = unique, gray = ambiguous'),
             tile(evidence_pixels(inference), 'Correlated-grain evidence: mauve = unexplained')),
            (tile(structure, 'White = local structure exceeds measured nuisance floor'),
             tile(fine, 'Orange = fine disagreement for candidate 0; not a redraw mask'))]
    panel = np.concatenate([np.concatenate(row, axis=1) for row in rows], axis=0)
    panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title + ' | diagnostic only; neither map is a compositing mask', (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .47, (235, 235, 235), 1, cv2.LINE_AA)
    return panel


def boundary_comparison_panel(target, inference, title):
    """Show the full observation and successive restrictions without hiding abstention."""
    stages = evidence_stages(inference)
    def tile(pixels, label):
        h, w = pixels.shape[:2]
        if w > 960:
            pixels = cv2.resize(pixels, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
        result = cv2.copyMakeBorder(pixels, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .46, 1)[0][0]
        scale = .46 * min(1., (pixels.shape[1] - 16) / max(size, 1))
        cv2.putText(result, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (235, 235, 235), 1, cv2.LINE_AA)
        return result
    final_name = 'reciprocal' if 'reciprocal' in stages else 'center'
    panel = np.concatenate((
        np.concatenate((tile(preview(target), 'Observed target: original pixels'),
                        tile(evidence_pixels(stages['patch']), 'Grain-aware patch claims')), axis=1),
        np.concatenate((tile(evidence_pixels(stages['center']), 'After center-sample veto'),
                        tile(evidence_pixels(stages[final_name]), 'After reciprocal veto' if final_name == 'reciprocal'
                             else 'No reciprocal stage')), axis=1)), axis=0)
    caption = title + ' | diagnostic, not masks; gray = withheld'
    result = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
    size = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, .46, 1)[0][0]
    scale = .46 * min(1., (panel.shape[1] - 16) / max(size, 1))
    cv2.putText(result, caption, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (235, 235, 235), 1, cv2.LINE_AA)
    return result


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save_pair(out, first, second, inference, title, baseline=None):
    out.mkdir(parents=True)
    cv2.imwrite(str(out / 'diagnostic.png'), diagnostic_panel(first, second, inference, title))
    extra = {}
    if hasattr(inference.evidence, 'fine_z'):
        extra.update(fine_z=inference.evidence.fine_z, calibrated=inference.evidence.calibrated,
                     structure=inference.evidence.texture,
                     source_calibration=inference.evidence.profiles[0].calibration,
                     target_calibration=inference.evidence.profiles[1].calibration)
    names = ['diagnostic.png', 'evidence.npz']
    if isinstance(inference.evidence, CenterMotionEvidence):
        extra.update(patch_labels=inference.evidence.patch_labels, center_z=inference.evidence.center_z,
                     center_valid=inference.evidence.center_valid,
                     center_compatible=inference.evidence.center_compatible)
        cv2.imwrite(str(out / 'boundary-comparison.png'), boundary_comparison_panel(second, inference, title))
        names.append('boundary-comparison.png')
    if isinstance(inference.evidence, ReciprocalMotionEvidence):
        extra.update(center_labels=inference.evidence.center_labels,
                     reciprocal_counts=inference.evidence.reciprocal_counts,
                     reciprocal_known=inference.evidence.reciprocal_known)
    if baseline is not None:
        extra['iid_labels'] = baseline.evidence.labels
        cv2.imwrite(str(out / 'grain-comparison.png'),
                    grain_comparison_panel(first, second, inference, baseline, title))
        names.append('grain-comparison.png')
    np.savez_compressed(out / 'evidence.npz', labels=inference.evidence.labels,
                        candidate_matrices=inference.evidence.matrices,
                        source_points=inference.discovery.source_points,
                        target_points=inference.discovery.target_points, **extra)
    return dict(discovery=inference.discovery.to_dict(), evidence=inference.evidence.summary(),
                candidate_indices=inference.candidate_indices,
                source_pixels_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
                target_pixels_sha256=hashlib.sha256(second.tobytes()).hexdigest(),
                artifacts={name: _hash(out / name) for name in names},
                iid_evidence=baseline.evidence.summary() if baseline is not None else None)


def summary_markdown(report):
    lines = ['# Source-Only Recovery Measurements', '',
             'This is geometry/compatibility evidence, not recovered cels or an artifact-free interpolation.',
             'Coverage and errors below are measured separately for every visible layer.', '',
             '| Case | Layer | Transform within 1 target pixel (p90) | Visible pixels assigned | Wrong assignments (>1 target pixel) |',
             '| --- | --- | --- | --- | --- |']
    for name, case in report['synthetic'].items():
        for layer in case['pairs'][0]['evaluation']:
            rows = [pair['evaluation'][layer] for pair in case['pairs']]
            correct = sum(row['best_validated_candidate'] is not None
                          and row['best_validated_candidate']['error']['p90'] <= 1 for row in rows)
            scopes = [row['scopes']['all_visible'] for row in rows]
            eligible = sum(scope['eligible_pixels'] for scope in scopes)
            assigned = sum(scope['assigned_pixels'] for scope in scopes)
            wrong = sum(scope['target_geometry_error']['over_one_pixel'] for scope in scopes)
            identifiable = all(row.get('clean_motion_identifiable', True) for row in rows)
            geometry = f'{correct}/{len(rows)} pairs' if identifiable else 'Unidentifiable'
            errors = f'{wrong}/{assigned}' if identifiable else f'{assigned}/{assigned} unsupported'
            lines.append(f'| {name} | {layer} | {geometry} | {assigned}/{eligible} | {errors} |')
    lines += ['', 'An absent transform is a miss. Withheld pixels are not counted as correct predictions.',
              'These geometry counts do not establish RGB fidelity, alpha, object identity, or complete contours.',
              'The two ambiguity cases have identical integer inputs but different possible fractional trajectories.',
              'Neither is a claim that fractional truth can be uniquely recovered.', '', '## Native Measurements', '']
    for name, shot in report['native'].items():
        lines.append(f'- {name}: {len(shot["pairs"])} adjacent pairs; {shot["quality"]}.')
    lines += ['', 'All diagnostic images and correspondence archives have hashes in report.json.',
              'Exact producer files are retained under producer/. No candidate interpolation was exported.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--holdout', action='store_true')
    parser.add_argument('--grain-suite', action='store_true')
    parser.add_argument('--boundary-suite', action='store_true')
    parser.add_argument('--noise-model', choices=('iid', 'correlated', 'correlated-center', 'correlated-reciprocal'),
                        default='iid', help='all correlated modes are experimental; none establishes ownership')
    parser.add_argument('--compare-iid', action='store_true')
    parser.add_argument('--shot', type=Path, action='append', default=[])
    parser.add_argument('--limit', type=int, default=12)
    parser.add_argument('--width', type=int, default=0)
    args = parser.parse_args()
    synthetic = args.synthetic or args.holdout or args.grain_suite or args.boundary_suite
    if args.out.exists() or not (synthetic or args.shot):
        raise ValueError('use a new output directory and at least one input set')
    if args.limit < 2 or args.width < 0:
        raise ValueError('need at least two frames and a nonnegative analysis width')
    if args.compare_iid and args.noise_model == 'iid':
        raise ValueError('IID comparison requires the correlated main model')
    cv2.setNumThreads(4)
    args.out.mkdir(parents=True)
    paths = ['cadence/motion_discovery.py', 'cadence/motion_evidence.py', 'cadence/grain.py',
             'cadence/center_evidence.py', 'probes/probe_motion_recovery.py',
             'cadence/camera.py', 'cadence/io.py', 'tools/layered.py']
    if synthetic:
        paths += ['eval/recovery_fixture.py', 'eval/layered_fixture.py',
                  'eval/boundary_metrics.py', 'eval/grain_metrics.py']
    if args.holdout or args.grain_suite or args.boundary_suite:
        paths += ['eval/recovery_holdout.py']
    if args.grain_suite or args.boundary_suite:
        paths += ['eval/grain_fixture.py']
    if args.boundary_suite:
        paths += ['eval/boundary_fixture.py']
    hashes = {path: _hash(ROOT / path) for path in paths}
    for path in paths:
        destination = args.out / 'producer' / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, destination)
    report = dict(status='running', scope='source-only pair geometry and conditional pixel evidence',
                  inference_inputs=['flattened source BGR frame', 'flattened target BGR frame'],
                  code_sha256=hashes, synthetic={}, native={},
                  noise_model=args.noise_model, iid_comparison_fixed_geometry=args.compare_iid,
                  environment=dict(python=sys.version, numpy=np.__version__, opencv=cv2.__version__,
                                   opencv_threads=cv2.getNumThreads()),
                  automatic_interpolation_target_met=False)
    def save_report():
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    save_report()
    if synthetic:
        from eval.boundary_metrics import evaluate_boundary_pair
        cases = []
        if args.synthetic:
            from eval.recovery_fixture import make_recovery_suite
            cases += [('development', case) for case in make_recovery_suite()]
        if args.holdout:
            from eval.recovery_holdout import make_recovery_holdout
            cases += [('separate_artwork', case) for case in make_recovery_holdout()]
        if args.grain_suite or args.boundary_suite:
            from eval.grain_fixture import make_grain_suite
            from eval.grain_metrics import evaluate_grain_pair
        if args.grain_suite:
            cases += [('controlled_grain', case) for case in make_grain_suite()]
        if args.boundary_suite:
            from eval.boundary_fixture import make_boundary_suite
            cases += [('fresh_boundary', case) for case in make_boundary_suite()]
        for split, case in cases:
            records = []
            for i in range(len(case.observations.frames) - 1):
                pair = case.observations.pair(i, i + 1)
                started = time.monotonic()
                inferred = infer_pair(pair.source, pair.target, noise_model=args.noise_model)
                baseline = iid_comparison(pair.source, pair.target, inferred) if args.compare_iid else None
                folder = args.out / 'synthetic' / case.name / f'pair-{i:03d}'
                row = _save_pair(folder, pair.source, pair.target, inferred, f'{case.name}, pair {i}', baseline)
                # Truth is consulted only after saving the input-only inference.
                truth = case.truth.pair(i, i + 1)
                row['evaluation'] = evaluate_pair(inferred, truth)
                if baseline is not None:
                    row['iid_evaluation'] = evaluate_pair(baseline, truth)
                if split in ('controlled_grain', 'fresh_boundary'):
                    row['grain_evaluation'] = evaluate_grain_pair(inferred, truth)
                stages = evidence_stages(inferred)
                if baseline is not None:
                    stages['iid'] = baseline
                # Compositor opacity is evaluation-only; visible bool masks are not opacity.
                oracle = getattr(case.truth, '_base', case.truth)
                offset = getattr(case.truth, '_offset', 0)
                opacity = {}
                if hasattr(oracle, '_composite'):
                    for key, time_value in (('source_opaque', truth.source_time),
                                            ('target_opaque', truth.target_time)):
                        weights = oracle._composite(time_value + offset)[1]
                        opacity[key] = {name: value >= 1 - 1e-6 for name, value in weights.items()}
                row['stage_evaluation'] = {name: evaluate_pair(stage, truth) for name, stage in stages.items()}
                row['boundary_evaluation'] = {name: evaluate_boundary_pair(stage, truth, **opacity)
                                               for name, stage in stages.items()}
                row['seconds'] = time.monotonic() - started
                records.append(row)
                print(json.dumps(dict(case=case.name, pair=i, seconds=row['seconds'],
                                      unique_fraction=row['evidence']['unique_fraction'])), flush=True)
            report['synthetic'][case.name] = dict(pairs=records,
                benchmark_split=split,
                ambiguity_group=case.ambiguity_group,
                unique_fractional_truth=case.truth.unique_fractional_truth)
            save_report()
    for shot in args.shot:
        manifest = []
        frames, scale = load_frames(shot, width=args.width, limit=args.limit, manifest=manifest)
        records = []
        for i in range(len(frames) - 1):
            started = time.monotonic()
            inferred = infer_pair(frames[i], frames[i + 1], noise_model=args.noise_model)
            baseline = iid_comparison(frames[i], frames[i + 1], inferred) if args.compare_iid else None
            folder = args.out / 'native' / shot.name / f'pair-{i:03d}'
            row = _save_pair(folder, frames[i], frames[i + 1], inferred, f'{shot.name}, pair {i}', baseline)
            row['seconds'] = time.monotonic() - started
            records.append(row)
            print(json.dumps(dict(shot=shot.name, pair=i, seconds=row['seconds'],
                                  unique_fraction=row['evidence']['unique_fraction'])), flush=True)
        report['native'][shot.name] = dict(path=str(shot.resolve()), scale=list(scale),
            source_manifest=manifest, pairs=records, quality='not assessed: no clean layer or fractional truth')
        save_report()
    if any(_hash(ROOT / path) != value for path, value in hashes.items()):
        raise RuntimeError('producer changed during experiment; output not marked complete')
    report.update(status='complete', limitations=[
        'Feature groups are not independent object instances or full artwork extents.',
        'Unique pixel labels are conditional compatibility, not alpha or safe compositing masks.',
        'Missing candidate motions, occluded artwork, depth and intended sparse placement keys remain unresolved.',
        'No interpolated native frames were produced; no artifact-free claim follows from these diagnostics.',
        'The ambiguity fixture cannot uniquely establish fractional motion from its integer observations.'])
    (args.out / 'MEASUREMENTS.md').write_text(summary_markdown(report))
    save_report()


if __name__ == '__main__':
    main()
