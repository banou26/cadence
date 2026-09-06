"""Fixed-parameter connected-support veto on five already diagnosed pairs only."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.center_evidence import restrict_motion_centers, restrict_reciprocal_centers
from cadence.motion_evidence import AMBIGUOUS
from probes.probe_connected_support import connected_costs
from probes.probe_motion_recovery import PairInference, infer_pair


TARGETS = [('similarity_redraw', 4), ('similarity_redraw', 2), ('similarity_redraw', 3),
           ('translation_pause', 3), ('holdout_spaced_figures', 2)]
CODE = ('probes/probe_connected_counterfactual.py', 'probes/probe_connected_support.py',
        'probes/probe_motion_recovery.py', 'cadence/center_evidence.py',
        'cadence/motion_discovery.py', 'cadence/motion_evidence.py', 'cadence/grain.py',
        'cadence/camera.py', 'cadence/io.py', 'tools/layered.py',
        'eval/recovery_fixture.py', 'eval/recovery_holdout.py', 'eval/layered_fixture.py',
        'eval/grain_metrics.py', 'eval/boundary_metrics.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def connected_veto(first, second, base):
    support = connected_costs(first, second, base.evidence, radius=4, range_limit=4.)
    labels = base.evidence.labels.copy()
    compatible = support.valid & (support.costs <= 4.)
    if len(base.evidence.matrices):
        own = np.take_along_axis(compatible, np.maximum(labels, 0)[None], axis=0)[0]
        keep = support.valid.all(axis=0) & own & (compatible.sum(axis=0) == 1)
        labels[(labels >= 0) & ~keep] = AMBIGUOUS
    labels.setflags(write=False)
    result = PairInference(base.discovery, replace(base.evidence, labels=labels), base.candidate_indices)
    return result, support


def _assert_veto(original, labels):
    np.testing.assert_array_equal(labels[original < 0], original[original < 0])
    if np.any((labels >= 0) & (labels != original)):
        raise AssertionError('veto created or changed a unique motion label')


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output must be new or empty')
    cv2.setNumThreads(4)
    snapshots = {name: (ROOT / name).read_bytes() for name in CODE}
    start_hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in snapshots.items()}
    frozen_bytes = args.report.read_bytes()
    frozen = json.loads(frozen_bytes)
    # Only the old development and old recovery holdout are constructed here.
    # The fresh boundary suite is neither imported nor inspected.
    from eval.recovery_fixture import make_recovery_suite
    from eval.recovery_holdout import make_recovery_holdout
    from eval.boundary_metrics import evaluate_boundary_pair
    from eval.grain_metrics import _target_error

    cases = {case.name: case for case in (*make_recovery_suite(), *make_recovery_holdout())}
    args.out.mkdir(parents=True)
    for name, raw in snapshots.items():
        path = args.out / 'producer' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (args.out / 'baseline-report.json').write_bytes(frozen_bytes)
    rows, image_rows = [], []
    for name, index in TARGETS:
        started = time.monotonic()
        pair = cases[name].observations.pair(index)
        input_hashes = {f'{key}_pixels_sha256': hashlib.sha256(frame.tobytes()).hexdigest()
                        for key, frame in (('source', pair.source), ('target', pair.target))}
        saved = frozen['synthetic'][name]['pairs'][index]
        for key, value in input_hashes.items():
            if saved[key] != value:
                raise AssertionError(f'{name}/{index}: source observation changed')
        base = infer_pair(pair.source, pair.target, noise_model='correlated')
        if base.discovery.to_dict() != saved['discovery'] or base.candidate_indices != saved['candidate_indices']:
            raise AssertionError(f'{name}/{index}: discovery changed')
        with np.load(args.report.parent / 'synthetic' / name / f'pair-{index:03d}' / 'evidence.npz',
                     allow_pickle=False) as old:
            np.testing.assert_array_equal(base.evidence.labels, old['labels'])
            np.testing.assert_array_equal(base.evidence.matrices, old['candidate_matrices'])
        connected, support = connected_veto(pair.source, pair.target, base)
        center = PairInference(base.discovery,
            restrict_motion_centers(pair.source, pair.target, base.evidence), base.candidate_indices)
        reciprocal = PairInference(base.discovery,
            restrict_reciprocal_centers(pair.source, pair.target, center.evidence), base.candidate_indices)
        variants = dict(patch=base, connected=connected, center=center, reciprocal=reciprocal)
        for inference in variants.values():
            _assert_veto(base.evidence.labels, inference.evidence.labels)

        # All truth access below this point is evaluation-only, after every inference.
        truth = cases[name].truth.pair(index)
        source_alpha = cases[name].truth._composite(pair.source_time)[1]
        target_alpha = cases[name].truth._composite(pair.target_time)[1]
        source_opaque = {layer: alpha >= 1 - 1e-6 for layer, alpha in source_alpha.items()}
        target_opaque = {layer: alpha >= 1 - 1e-6 for layer, alpha in target_alpha.items()}
        metrics = {mode: evaluate_boundary_pair(inference, truth, source_opaque=source_opaque,
                                               target_opaque=target_opaque)
                   for mode, inference in variants.items()}
        incremental, opaque_wrong = {}, {mode: np.zeros(pair.target.shape[:2], bool) for mode in variants}
        for layer, true_matrix in truth.transforms.items():
            correct = np.zeros(pair.target.shape[:2], bool)
            wrong = np.zeros_like(correct)
            for candidate, matrix in enumerate(base.evidence.matrices):
                taken = base.evidence.labels == candidate
                error = _target_error(matrix, true_matrix, correct.shape)
                correct |= taken & (error <= 1.)
                wrong |= taken & (error > 1.)
            layer_scope = truth.target_visible_masks[layer]
            incremental[layer] = {}
            for previous_name in ('center', 'reciprocal'):
                previously_assigned = variants[previous_name].evidence.labels >= 0
                removed = previously_assigned & (connected.evidence.labels < 0)
                incremental[layer][previous_name] = dict(
                    additional_withheld_visible=int((removed & layer_scope).sum()),
                    additional_correct_withheld=int((removed & layer_scope & correct).sum()),
                    additional_wrong_withheld=int((removed & layer_scope & wrong).sum()),
                    additional_correct_opaque_withheld=int((removed & target_opaque[layer] & correct).sum()),
                    additional_wrong_opaque_withheld=int((removed & target_opaque[layer] & wrong).sum()))
            for mode, inference in variants.items():
                opaque_wrong[mode] |= wrong & target_opaque[layer] & (inference.evidence.labels >= 0)

        pixels = np.rint(pair.target).clip(0, 255).astype(np.uint8)
        tiles = []
        for mode in ('target', *variants):
            panel = pixels.copy()
            if mode != 'target':
                labels = variants[mode].evidence.labels
                panel[labels >= 0] = np.rint(.7 * panel[labels >= 0] + .3 * np.array([40, 220, 70])).astype(np.uint8)
                panel[opaque_wrong[mode]] = (45, 45, 245)
                text = f'{mode}: unique {int((labels >= 0).sum())}, opaque wrong {int(opaque_wrong[mode].sum())}'
            else:
                text = f'{name} {index}->{index+1}'
            panel = cv2.copyMakeBorder(panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            cv2.putText(panel, text, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .39, (240, 240, 240), 1, cv2.LINE_AA)
            tiles.append(panel)
        image_rows.append(np.concatenate(tiles, axis=1))
        archive = args.out / f'{name}-{index:03d}.npz'
        np.savez_compressed(archive, source=pair.source, target=pair.target,
            candidate_matrices=base.evidence.matrices, connected_costs=support.costs,
            connected_valid=support.valid, support_mass=support.support_mass, support_count=support.support_count,
            **{f'{mode}_labels': inference.evidence.labels for mode, inference in variants.items()})
        row = dict(case=name, pair=index, **input_hashes, discovery_identical=True,
            original_patch_labels_identical=True, candidate_indices=base.candidate_indices,
            matrices=base.evidence.matrices.tolist(), evaluation=metrics, incremental=incremental,
            unique_pixels={mode: int((inference.evidence.labels >= 0).sum()) for mode, inference in variants.items()},
            archive=archive.name, archive_sha256=digest(archive), seconds=time.monotonic()-started)
        rows.append(row)
        print(json.dumps(dict(case=name, pair=index, unique_pixels=row['unique_pixels'],
            background_wrong={mode: data['layers']['background']['scopes']['all_visible']['unique_wrong_pixels']
                              for mode, data in metrics.items()}, seconds=row['seconds'])), flush=True)
    width = max(row.shape[1] for row in image_rows)
    image_rows = [cv2.copyMakeBorder(row, 0, 0, 0, width-row.shape[1], cv2.BORDER_CONSTANT) for row in image_rows]
    comparison = np.concatenate(image_rows, axis=0)
    header = np.full((35, width, 3), 25, np.uint8)
    cv2.putText(header, 'Green tint: retained unique claim. Red: wrong geometry on an opaque layer. No native truth claim.',
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1, cv2.LINE_AA)
    image_path = args.out / 'comparison.png'
    if not cv2.imwrite(str(image_path), np.concatenate((header, comparison), axis=0)):
        raise RuntimeError('could not write comparison image')
    end_hashes = {name: digest(ROOT/name) for name in CODE}
    result = dict(status='completed_counterfactual_not_quality_acceptance', rows=rows,
        parameters=dict(radius=4, range_limit=4., connected_veto_limit=4.),
        input_policy='source-only infer_pair correlated once, fixed candidates for all vetoes',
        evaluation_truth_after_all_inference=True, fresh_boundary_fixture_imported=False,
        baseline_report=str(args.report.resolve()), baseline_report_sha256=hashlib.sha256(frozen_bytes).hexdigest(),
        code_sha256_at_start=start_hashes, code_sha256_at_end=end_hashes,
        code_unchanged_during_run=start_hashes == end_hashes,
        artifact_sha256={path.name: digest(path) for path in args.out.iterdir() if path.is_file()},
        limitations=['Five diagnosed regressions are a development counterfactual, not held-out validation.',
            'Connected support may withhold correct claims and cannot establish physical ownership.',
            'Old fixture correctness is geometric; missing explicit identifiability metadata is not independent proof.',
            'Connected costs use global-coordinate remap; canonical costs use warpAffine, with possible small numerical differences.',
            'Opaque masks use observed-composite latent contribution >=1-1e-6 only after inference.'])
    (args.out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if start_hashes != end_hashes:
        raise RuntimeError('producer files changed during run; provenance mismatch recorded')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT/'work/motion-recovery/grain-aware-controlled-v1/report.json')
    parser.add_argument('--out', type=Path, default=ROOT/'work/boundary/connected-counterfactual-v1')
    run(parser.parse_args())
