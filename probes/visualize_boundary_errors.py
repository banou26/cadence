"""Annotate fixed synthetic observations with saved motion-label errors, never renders."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.boundary_fixture import make_boundary_suite
from eval.grain_fixture import make_grain_suite
from eval.recovery_fixture import make_recovery_suite
from eval.recovery_holdout import make_recovery_holdout
from tools.layered import preview


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error_masks(labels, matrices, truth, opaque):
    h, w = labels.shape
    yy, xx = np.indices((h, w))
    points = np.stack((xx, yy), axis=-1)
    wrong_opaque, wrong_mixed = np.zeros((h, w), bool), np.zeros((h, w), bool)
    eligible, assigned = 0, 0
    for name, actual in truth.transforms.items():
        visible = truth.target_visible_masks[name]
        eligible += int(visible.sum())
        assigned += int((visible & (labels >= 0)).sum())
        for index, proposed in enumerate(matrices):
            relative = proposed @ np.linalg.inv(actual)
            predicted = points @ relative[:2, :2].T + relative[:2, 2]
            bad = visible & (labels == index) & (np.linalg.norm(predicted - points, axis=-1) > 1)
            wrong_opaque |= bad & opaque[name]
            wrong_mixed |= bad & ~opaque[name]
    return wrong_opaque, wrong_mixed, dict(visible_contributions=eligible, assigned_contributions=assigned,
        wrong_opaque_pixels=int(wrong_opaque.sum()), wrong_mixed_pixels=int(wrong_mixed.sum()))


def caption(pixels, lines):
    result = cv2.copyMakeBorder(pixels, 24 * len(lines), 0, 0, 0, cv2.BORDER_CONSTANT)
    for index, line in enumerate(lines):
        text_width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .43, 1)[0][0]
        scale = .43 * min(1., (pixels.shape[1] - 16) / max(text_width, 1))
        cv2.putText(result, line, (8, 17 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (235, 235, 235), 1, cv2.LINE_AA)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', action='append', required=True)
    parser.add_argument('--pair', type=int, default=0)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('use a new visualization directory')
    report = json.loads((args.run / 'report.json').read_text())
    if report['status'] != 'complete':
        raise ValueError('only completed, fixed inference can be visualized')
    for path, expected in report['code_sha256'].items():
        if path.startswith('eval/') and digest(ROOT / path) != expected:
            raise ValueError('evaluation producer changed since inference')
    cases = {case.name: case for case in (*make_recovery_suite(), *make_recovery_holdout(),
                                         *make_grain_suite(), *make_boundary_suite())}
    args.out.mkdir(parents=True)
    records = {}
    for name in args.case:
        case = cases[name]
        pair = case.observations.pair(args.pair, args.pair + 1)
        row = report['synthetic'][name]['pairs'][args.pair]
        assert hashlib.sha256(pair.target.tobytes()).hexdigest() == row['target_pixels_sha256']
        path = args.run / 'synthetic' / name / f'pair-{args.pair:03d}' / 'evidence.npz'
        assert digest(path) == row['artifacts']['evidence.npz']
        truth = case.truth.pair(args.pair, args.pair + 1)
        if any(not value for value in getattr(truth, 'clean_motion_identifiable', {}).values()):
            raise ValueError('unidentifiable geometry cannot be visualized as recovered truth')
        oracle = getattr(case.truth, '_base', case.truth)
        weights = oracle._composite(truth.target_time + getattr(case.truth, '_offset', 0))[1]
        opaque = {key: value >= 1 - 1e-6 for key, value in weights.items()}
        tiles, metrics = [], {}
        with np.load(path) as arrays:
            for label, key in (('IID baseline', 'iid_labels'), ('Grain-aware patch', 'patch_labels'),
                               ('Center veto', 'center_labels'), ('Reciprocal veto', 'labels')):
                red, amber, counts = error_masks(arrays[key], arrays['candidate_matrices'], truth, opaque)
                target = preview(pair.target)
                target[amber] = (0, 190, 255)
                target[red] = (30, 30, 255)
                text = f"Opaque errors {counts['wrong_opaque_pixels']}; mixed {counts['wrong_mixed_pixels']}"
                coverage = f"Assigned {counts['assigned_contributions']}/{counts['visible_contributions']} contributions"
                tiles.append(caption(target, [label, text, coverage]))
                metrics[label] = counts
        panel = np.concatenate((np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)), axis=0)
        panel = caption(panel, [f'{name}, pair {args.pair}: observed target with error annotations, NOT output frames',
                                'Red: wrong opaque motion. Amber: disagreeing mixed contribution. Uncolored is NOT certified.'])
        output = args.out / f'{name}-{args.pair:03d}.png'
        if not cv2.imwrite(str(output), panel):
            raise RuntimeError('failed to write error panel')
        records[name] = dict(metrics=metrics, png_sha256=digest(output), source_archive_sha256=digest(path))
    result = dict(source_report_sha256=digest(args.run / 'report.json'),
                  visualizer_sha256=digest(__file__), records=records,
                  scope='posthoc geometric error annotation; not interpolated frames or RGB-error measurements')
    (args.out / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
