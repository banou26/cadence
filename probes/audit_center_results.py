"""Independent archive integrity and denominator audit, not a quality certificate.

No discovery or motion-evidence function is called. Fixed archive labels are
checked against their reports and frozen previous outputs; synthetic truth is
read only afterwards to independently recount every per-layer boundary scope.
"""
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

FROZEN_BOUNDARY = '1b884c0cb76bd03ceb29cecc70749e59fd358089d97b406ddfc47917523cd4d4'
STAGES = {'patch': 'patch_labels', 'center': 'center_labels', 'reciprocal': 'labels', 'iid': 'iid_labels'}
COUNT_KEYS = ('unique_correct_pixels', 'unique_wrong_pixels', 'unique_unsupported_pixels',
              'ambiguous_pixels', 'unexplained_pixels', 'unobserved_pixels')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pixel_digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def completed_report(root, wait_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            raw = (root / 'report.json').read_bytes()
            report = json.loads(raw)
            if report.get('status') == 'complete':
                return raw, report
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        require(time.monotonic() < deadline, f'run is not complete: {root}')
        time.sleep(5)


def snapshots(root, report, *, current=False):
    actual_paths = {str(path.relative_to(root / 'producer')) for path in (root / 'producer').rglob('*.py')}
    require(actual_paths == set(report['code_sha256']), f'producer inventory differs: {root}')
    for name, expected in report['code_sha256'].items():
        require(digest(root / 'producer' / name) == expected, f'producer snapshot hash differs: {root}/{name}')
        if current:
            require(digest(ROOT / name) == expected, f'workspace producer hash differs: {root}/{name}')
    return report['code_sha256']


def artifacts(root, section, name, index, row):
    folder = root / section / name / f'pair-{index:03d}'
    declared = set(row['artifacts'])
    actual = {path.name for path in folder.iterdir() if path.suffix in ('.png', '.npz')}
    require(actual == declared, f'artifact inventory differs: {folder}')
    inventory, arrays = [], None
    for filename, expected in row['artifacts'].items():
        path = folder / filename
        require(digest(path) == expected, f'artifact SHA-256 differs: {path}')
        record = dict(path=str(path), sha256=expected)
        if path.suffix == '.png':
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            require(image is not None and image.ndim == 3 and image.shape[2] == 3
                    and image.dtype == np.uint8 and min(image.shape[:2]) >= 16,
                    f'PNG does not decode as a diagnostic RGB8 image: {path}')
            record.update(shape=list(image.shape), dtype=str(image.dtype))
        elif path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            record['arrays'] = {key: dict(shape=list(value.shape), dtype=str(value.dtype))
                                for key, value in arrays.items()}
        else:
            raise ValueError(f'unexpected declared artifact: {path}')
        inventory.append(record)
    require(arrays is not None, f'missing correspondence archive: {folder}')
    return inventory, arrays


def label_counts(labels, indices):
    require(labels.ndim == 2 and labels.size and labels.dtype == np.int16, 'invalid label raster')
    require(np.isin(labels, [-3, -2, -1, *range(len(indices))]).all(), 'invalid motion label')
    require(all(candidate is not None or not (labels == i).any() for i, candidate in enumerate(indices)),
            'unique label assigned to an unmeasured null candidate')
    return dict(pixels=int(labels.size), unique=int((labels >= 0).sum()),
                ambiguous=int((labels == -1).sum()), unexplained=int((labels == -2).sum()),
                unobserved=int((labels == -3).sum()),
                candidate_unique_pixels=[int((labels == i).sum()) for i in range(len(indices))])


def summary_counts(labels, indices, summary):
    counts = label_counts(labels, indices)
    require(summary['measured_candidates'] == [i is not None for i in indices], 'measured flags differ')
    for key in ('unique', 'ambiguous', 'unexplained', 'unobserved'):
        require(np.isclose(summary[key + '_fraction'], counts[key] / labels.size, rtol=0, atol=1e-12),
                f'{key} report fraction differs from labels')
    require(summary['candidate_unique_pixels'] == counts['candidate_unique_pixels'], 'candidate counts differ')
    return counts


def subset(before, after):
    require(before.shape == after.shape, 'stage raster changed')
    require(np.array_equal(after[after >= 0], before[after >= 0]), 'stage added or switched a unique label')
    require(np.array_equal(after[before < 0], before[before < 0]), 'stage changed a previous negative label')
    removed = (before >= 0) & (after < 0)
    require((after[removed] == -1).all(), 'withdrawn unique labels must become ambiguous')
    return int(removed.sum())


def center_invariants(data, row):
    indices, summary = row['candidate_indices'], row['evidence']
    counts = {name: label_counts(data[key], indices) for name, key in STAGES.items()}
    summary_counts(data['labels'], indices, summary)
    summary_counts(data['iid_labels'], indices, row['iid_evidence'])
    patch, center, final = (data[key] for key in ('patch_labels', 'center_labels', 'labels'))
    removed_center, removed_final = subset(patch, center), subset(center, final)
    n, shape = len(indices), patch.shape
    tensor_shape = (n, *shape)
    z, valid, compatible = (data[key] for key in ('center_z', 'center_valid', 'center_compatible'))
    require(z.shape == valid.shape == compatible.shape == tensor_shape, 'center tensor dimensions differ')
    require(valid.dtype == compatible.dtype == bool and z.dtype == np.float32, 'center tensor dtype differs')
    require(np.array_equal(np.isfinite(z), valid) and np.isposinf(z[~valid]).all(),
            'center errors must be finite exactly where observed')
    require(np.array_equal(compatible, valid & (z <= summary['center_limit'])), 'center compatibility differs')
    require((z[valid] >= 0).all(), 'center residual has negative values')
    expected_center = patch.copy()
    if n:
        own = np.take_along_axis(compatible, np.maximum(patch, 0)[None], axis=0)[0]
        keep = valid.all(axis=0) & own & (compatible.sum(axis=0) == 1)
        expected_center[(patch >= 0) & ~keep] = -1
    require(np.array_equal(center, expected_center), 'center labels differ from archived center evidence')
    reciprocal, known = data['reciprocal_counts'], data['reciprocal_known']
    require(reciprocal.shape == known.shape == tensor_shape and reciprocal.dtype == np.int16
            and known.dtype == bool, 'reciprocal tensor geometry/dtype differs')
    for i in range(n):
        selected = center == i
        require(not known[i, ~selected].any() and (reciprocal[i, ~selected] == -1).all(),
                'untested reciprocal centers carry results')
        require((reciprocal[i, ~known[i]] == -1).all(), 'unknown reciprocal counts must be -1')
        require(((reciprocal[i, known[i]] >= 0) & (reciprocal[i, known[i]] <= n)).all(),
                'known reciprocal counts outside candidate range')
        kept = final == i
        require(known[i, kept].all() and (reciprocal[i, kept] == 1).all(),
                'surviving reciprocal labels lack unique known support')
        expected_valid = cv2.warpAffine(np.ones(shape, np.float32), data['candidate_matrices'][i, :2],
                                        (shape[1], shape[0]), flags=cv2.INTER_LINEAR) == 1
        if not data['calibrated'][i]:
            expected_valid[:] = False
        require(np.array_equal(valid[i], expected_valid), 'center observed footprint differs')
    expected_summary = dict(
        patch_unique_pixels=counts['patch']['unique'], center_withheld_pixels=removed_center,
        reciprocal_withheld_pixels=removed_final, reciprocal_tested_pixels=counts['center']['unique'],
        reciprocal_known_pixels=int(known.sum()), reciprocal_uncomputed_count=-1,
        center_compatible_pixels=[int(value.sum()) for value in compatible],
        center_observed_pixels=[int(value.sum()) for value in valid])
    for key, expected in expected_summary.items():
        require(summary[key] == expected, f'{key} report/archive mismatch')
    require(data['fine_z'].shape == tensor_shape and data['calibrated'].shape == (n,), 'grain tensor shape differs')
    require(np.array_equal(data['calibrated'], summary['calibrated_candidates']), 'calibration flags differ')
    for key in ('structure', 'source_calibration', 'target_calibration'):
        require(data[key].shape == shape, f'{key} raster differs')
    return dict(stages=counts, center_withdrawn=removed_center, reciprocal_withdrawn=removed_final,
                reciprocal_known=int(known.sum()), reciprocal_unknown_tested=counts['center']['unique'] - int(known.sum()))


def geometry(data, row):
    indices = row['candidate_indices']
    matrices = data['candidate_matrices']
    require(matrices.shape == (len(indices), 3, 3) and np.isfinite(matrices).all(), 'invalid candidate matrices')
    for key in ('source_points', 'target_points'):
        expected = np.asarray(row['discovery'][key], np.float64).reshape(-1, 2)
        require(np.array_equal(data[key], expected), f'{key} report/archive differs')
    for i, discovered in enumerate(indices):
        if discovered is None:
            require(np.array_equal(matrices[i], np.eye(3)), 'null candidate is not identity')
        else:
            hypothesis = row['discovery']['hypotheses'][discovered]
            require(hypothesis['validated'] and np.array_equal(matrices[i], hypothesis['matrix']),
                    'candidate differs from validated discovered geometry')


def scope_masks(case, truth, name):
    visible = truth.target_visible_masks[name]
    masks = dict(all_visible=visible, unchanged_visible=truth.target_masks[name])
    for scope, field in (('faint_ink', 'faint_ink_masks'), ('redraw', 'redraw_masks'),
                          ('raw_support', 'target_raw_support_masks'), ('occluded', 'target_occluded_masks'),
                          ('boundary_band', 'target_boundary_band_masks')):
        masks[scope] = getattr(truth, field, {}).get(name)
    oracle = getattr(case.truth, '_base', case.truth)
    offset = getattr(case.truth, '_offset', 0)
    if hasattr(oracle, '_composite'):
        source = oracle._composite(truth.source_time + offset)[1][name] >= 1 - 1e-6
        target = oracle._composite(truth.target_time + offset)[1][name] >= 1 - 1e-6
    else:
        source = getattr(truth, 'fully_opaque_masks', {}).get(name)
        target = getattr(truth, 'target_fully_opaque_masks', {}).get(name)
    masks.update(opaque=target, mixed=visible & ~target if target is not None else None,
                 mutually_opaque=None, target_opaque_source_hidden=None)
    if source is not None and target is not None:
        transported = cv2.warpAffine(source.astype(np.float32), truth.transforms[name][:2],
                                    (visible.shape[1], visible.shape[0]), flags=cv2.INTER_LINEAR)
        masks['mutually_opaque'] = target & (transported == 1)
        masks['target_opaque_source_hidden'] = target & (transported != 1)
    return masks


def synthetic_counts(case, index, row, data):
    truth = case.truth.pair(index, index + 1)
    require(set(row['stage_evaluation']) == set(row['boundary_evaluation']) == set(STAGES), 'missing scored stage')
    require(row['evaluation'] == row['stage_evaluation']['reciprocal'], 'final stage evaluation differs')
    require(row['iid_evaluation'] == row['stage_evaluation']['iid'], 'IID stage evaluation differs')
    result = []
    shape = data['labels'].shape
    y, x = np.indices(shape)
    points = np.column_stack((x.ravel(), y.ravel()))
    for name, true_matrix in truth.transforms.items():
        masks = scope_masks(case, truth, name)
        errors = []
        for matrix in data['candidate_matrices']:
            transport = matrix @ np.linalg.inv(true_matrix)
            error = np.linalg.norm(points @ transport[:2, :2].T + transport[:2, 2] - points, axis=1).reshape(shape)
            errors.append(error)
        identifiable = getattr(truth, 'clean_motion_identifiable', {}).get(name)
        scores = {}
        for stage, key in STAGES.items():
            evaluation = row['boundary_evaluation'][stage]['layers']
            require(set(evaluation) == set(truth.transforms), 'truth layer omitted from boundary report')
            reported_scopes = evaluation[name]['scopes']
            require(set(reported_scopes) == set(masks), 'boundary scope inventory differs')
            labels = data[key]
            assigned_error = np.full(shape, np.nan)
            for candidate, error in enumerate(errors):
                take = labels == candidate
                assigned_error[take] = error[take]
            scores[stage] = {}
            for scope, mask in masks.items():
                reported = reported_scopes[scope]
                if mask is None:
                    require(reported == dict(status='unavailable', eligible_pixels=None), 'missing truth scope claimed available')
                    continue
                assigned = mask & (labels >= 0)
                count, assigned_count = int(mask.sum()), int(assigned.sum())
                supported = identifiable is not False
                values = dict(eligible_pixels=count, assigned_pixels=assigned_count,
                    unique_correct_pixels=int((assigned & (assigned_error <= 1)).sum()) if supported else 0,
                    unique_wrong_pixels=int((assigned & (assigned_error > 1)).sum()) if supported else 0,
                    unique_unsupported_pixels=assigned_count if not supported else 0,
                    ambiguous_pixels=int((mask & (labels == -1)).sum()),
                    unexplained_pixels=int((mask & (labels == -2)).sum()),
                    unobserved_pixels=int((mask & (labels == -3)).sum()))
                require(reported['status'] == 'available', 'present truth scope declared unavailable')
                for metric, expected in values.items():
                    require(reported[metric] == expected, f'{case.name}/{index}/{stage}/{name}/{scope}: {metric} differs')
                require(sum(reported[k] for k in COUNT_KEYS) == count, 'assignment classes do not partition full denominator')
                fraction = assigned_count / count if count else None
                require(reported['assignment_fraction'] == fraction, 'assignment fraction denominator changed')
                e = assigned_error[assigned]
                stats = dict(samples=assigned_count, mean=float(e.mean()) if e.size else None,
                             p90=float(np.percentile(e, 90)) if e.size else None,
                             maximum=float(e.max()) if e.size else None)
                for metric, expected in stats.items():
                    actual = reported['target_geometry_error'][metric]
                    require(actual is None if expected is None else actual is not None and np.isclose(actual, expected, rtol=0, atol=1e-10),
                            f'{stage}/{name}/{scope}: target geometry statistic differs')
                if scope in ('all_visible', 'unchanged_visible'):
                    plain = row['stage_evaluation'][stage][name]['scopes'][scope]
                    require(plain['eligible_pixels'] == count and plain['assigned_pixels'] == assigned_count,
                            'legacy stage evaluation changed visible denominator/counts')
                    require(plain['target_geometry_error']['over_one_pixel'] == int((e > 1).sum()),
                            'legacy target error count differs')
                scores[stage][scope] = values
        for stage, scopes in scores.items():
            if 'opaque' in scopes:
                require(scopes['opaque']['eligible_pixels'] + scopes['mixed']['eligible_pixels']
                        == scopes['all_visible']['eligible_pixels'], 'opaque/mixed visible partition differs')
                require(scopes['mutually_opaque']['eligible_pixels'] + scopes['target_opaque_source_hidden']['eligible_pixels']
                        == scopes['opaque']['eligible_pixels'], 'mutual/source-hidden opaque partition differs')
            if 'raw_support' in scopes:
                require(scopes['all_visible']['eligible_pixels'] + scopes['occluded']['eligible_pixels']
                        == scopes['raw_support']['eligible_pixels'], 'full occlusion denominator dropped')
        result.append(dict(layer=name, foreground=name != 'background', clean_motion_identifiable=identifiable,
                           drawing_same=truth.drawing_same[name], stages=scores))
    return result


def self_test():
    before = np.array([[0, 1, -1, -2, -3]], np.int16)
    require(subset(before, np.array([[-1, 1, -1, -2, -3]], np.int16)) == 1, 'valid subset failed')
    invalid = ([1, 1, -1, -2, -3], [0, 1, 0, -2, -3], [0, 1, -2, -2, -3], [-2, 1, -1, -2, -3])
    for values in invalid:
        try:
            subset(before, np.array([values], np.int16))
        except ValueError:
            continue
        raise AssertionError('malformed stage transition escaped audit')
    try:
        label_counts(np.array([[0]], np.int16), [None])
    except ValueError:
        return 6
    raise AssertionError('unmeasured unique label escaped audit')


def run(args):
    cv2.setNumThreads(4)
    require(not args.out.exists() or not any(args.out.iterdir()), 'output must be new or empty')
    own = Path(__file__).read_bytes()
    reports = {}
    for root in [*args.runs, *args.baselines]:
        raw, report = completed_report(root, args.wait_seconds)
        reports[root] = (raw, report)
    current_hashes = {}
    for root, (_, report) in reports.items():
        recorded = snapshots(root, report, current=root in args.runs)
        if root in args.runs:
            for name, value in recorded.items():
                require(name not in current_hashes or current_hashes[name] == value, 'producer versions differ between current runs')
                current_hashes[name] = value
        require(report['automatic_interpolation_target_met'] is False, 'integrity audit cannot endorse a quality claim')
    require(current_hashes['eval/boundary_fixture.py'] == FROZEN_BOUNDARY, 'fresh fixture differs from frozen pre-evaluation version')
    from eval.recovery_fixture import make_recovery_suite
    from eval.recovery_holdout import make_recovery_holdout
    from eval.grain_fixture import make_grain_suite
    from eval.boundary_fixture import make_boundary_suite
    from tools.layered import load_frames

    cases = {case.name: case for case in [*make_recovery_suite(), *make_recovery_holdout(),
                                        *make_grain_suite(), *make_boundary_suite()]}
    baseline_rows = {}
    for root in args.baselines:
        for section in ('native', 'synthetic'):
            for name, entry in reports[root][1][section].items():
                for index, row in enumerate(entry['pairs']):
                    identity = section, name, index
                    require(identity not in baseline_rows, 'duplicate baseline pair')
                    baseline_rows[identity] = root, entry, row
    require(len(baseline_rows) == 95, 'expected exactly 95 frozen baseline pairs')
    compared, seen = set(), set()
    inventory, pairs, layers, sources = [], [], [], []
    for root in args.runs:
        report = reports[root][1]
        declared = set()
        for section in ('native', 'synthetic'):
            for name, entry in report[section].items():
                if section == 'native':
                    manifest = []
                    frames, scale = load_frames(Path(entry['path']), limit=len(entry['pairs']) + 1, manifest=manifest)
                    require(list(scale) == entry['scale'] == [1., 1.], 'native sources were resized')
                    require(manifest == entry['source_manifest'], 'decoded native source manifest differs')
                    hashes = [pixel_digest(frame) for frame in frames]
                    shapes = [frame.shape[:2] for frame in frames]
                    sources.append(dict(name=name, decoded_frames=len(frames), source_manifest=manifest, pixel_sha256=hashes))
                    del frames
                else:
                    case = cases[name]
                    hashes = [pixel_digest(frame) for frame in case.observations.frames]
                    shapes = [frame.shape[:2] for frame in case.observations.frames]
                    require(len(hashes) == len(entry['pairs']) + 1, 'synthetic observation pair count differs')
                for index, row in enumerate(entry['pairs']):
                    identity = section, name, index
                    require(identity not in seen, 'duplicate current pair')
                    seen.add(identity)
                    require(row['source_pixels_sha256'] == hashes[index]
                            and row['target_pixels_sha256'] == hashes[index + 1], 'decoded/regenerated input pixels differ')
                    verified, data = artifacts(root, section, name, index, row)
                    inventory.extend(verified)
                    declared.update(Path(item['path']).resolve() for item in verified)
                    require(data['labels'].shape == shapes[index] == shapes[index + 1], 'archive/input raster differs')
                    geometry(data, row)
                    checks = center_invariants(data, row)
                    if identity in baseline_rows:
                        oldroot, oldentry, old = baseline_rows[identity]
                        for key in ('source_pixels_sha256', 'target_pixels_sha256', 'candidate_indices', 'discovery', 'iid_evidence'):
                            require(row[key] == old[key], f'{identity}: frozen {key} differs')
                        if section == 'native':
                            require(all(entry[key] == oldentry[key] for key in ('path', 'scale', 'source_manifest')),
                                    'frozen native source contract differs')
                        verified_old, previous = artifacts(oldroot, section, name, index, old)
                        inventory.extend(verified_old)
                        summary_counts(previous['labels'], old['candidate_indices'], old['evidence'])
                        summary_counts(previous['iid_labels'], old['candidate_indices'], old['iid_evidence'])
                        for newkey, oldkey in (('patch_labels', 'labels'), ('iid_labels', 'iid_labels'),
                                               ('candidate_matrices', 'candidate_matrices'),
                                               ('source_points', 'source_points'), ('target_points', 'target_points')):
                            require(np.array_equal(data[newkey], previous[oldkey]), f'{identity}: frozen {newkey} differs')
                        compared.add(identity)
                        del previous
                    if section == 'synthetic':
                        evaluated = synthetic_counts(case, index, row, data)
                        layers.extend(dict(case=name, pair=index, split=entry['benchmark_split'], **layer) for layer in evaluated)
                    pairs.append(dict(section=section, case=name, pair=index, baseline_identical=identity in compared, **checks))
                    del data
                    print(json.dumps(dict(section=section, case=name, pair=index, integrity_checked=True)), flush=True)
                if section == 'synthetic':
                    require((entry['benchmark_split'] == 'fresh_boundary') == (('synthetic', name, 0) not in baseline_rows),
                            'unexpected fresh/baseline case categorization')
        actual = {path.resolve() for path in root.rglob('*') if path.suffix in ('.png', '.npz')}
        require(actual == declared, f'undeclared current-run image/archive artifacts: {root}')
    require(compared == set(baseline_rows), 'not every frozen baseline pair was compared')
    native = sum(pair['section'] == 'native' for pair in pairs)
    require(len(pairs) == 103 and native == 33, 'expected all 103 pairs, including 33 native and 70 synthetic')
    require(sum(pair['case'].startswith('boundary_') for pair in pairs) == 8, 'expected eight fresh boundary pairs')
    for root, (raw, _) in reports.items():
        require((root / 'report.json').read_bytes() == raw, f'input report changed during audit: {root}')
    require(all(digest(ROOT / name) == value for name, value in current_hashes.items()), 'producer code changed during audit')
    require(Path(__file__).read_bytes() == own, 'audit code changed while executing')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'auditor.py').write_bytes(own)
    for root, (raw, _) in reports.items():
        (args.out / f'{root.name}-report.json').write_bytes(raw)
    (args.out / 'per-layer-counts.json').write_text(json.dumps(layers, indent=2, allow_nan=False) + '\n')
    result = dict(
        status='integrity_checks_passed_quality_unresolved', pairs=len(pairs), native_pairs=native,
        synthetic_pairs=len(pairs) - native, frozen_baseline_pairs=len(compared), fresh_boundary_pairs=8,
        verified_png_count=sum(Path(item['path']).suffix == '.png' for item in inventory),
        verified_npz_count=sum(Path(item['path']).suffix == '.npz' for item in inventory),
        decoded_native_source_count=sum(source['decoded_frames'] for source in sources),
        synthetic_sources_regenerated_and_pixel_hashes_verified=True,
        all_stages_subset_without_switching=True, all_prior_negative_labels_unchanged=True,
        unmeasured_unique_labels=0, all_unknown_and_untested_reciprocal_counts_minus_one=True,
        all_frozen_discovery_points_matrices_iid_and_patch_labels_identical=True,
        all_per_layer_stage_denominators_and_counts_independently_recomputed=True,
        fresh_fixture_sha256=FROZEN_BOUNDARY, producer_snapshot_sha256={str(root): report['code_sha256']
            for root, (_, report) in reports.items()}, producer_workspace_sha256=current_hashes,
        audit_sha256=hashlib.sha256(own).hexdigest(), malformed_control_checks=self_test(),
        source_checks=sources, pair_checks=pairs, artifact_checks=inventory,
        limitations=[
            'Integrity success is not a quality PASS, recovered-layer claim, or interpolation accuracy certificate.',
            'No inference was rerun. Synthetic observations and evaluation-only truth were reconstructed independently of labels.',
            'Native RGB accuracy and layer ownership remain unknown; removal of claims is not demonstrated improvement.',
            'Per-layer-counts.json retains foreground misses and all abstentions; mixed/occluded scopes do not imply unique ownership.',
            'The reciprocal archive does not retain own-fit flags; surviving labels were checked for known count-one support, not independently recomputed raw photometry.',
            'Decoded native source pixels are verified; historical encoded source-file bytes were not recorded.'],
        artifact_sha256={path.name: digest(path) for path in args.out.iterdir() if path.is_file()})
    (args.out / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in result.items() if isinstance(value, (str, int, bool))}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', default=[Path('work/motion-recovery/center-native-v1'),
                                                               Path('work/motion-recovery/center-controlled-v1')])
    parser.add_argument('--baselines', type=Path, nargs='+', default=[Path('work/motion-recovery/grain-aware-native-v1'),
                                                                    Path('work/motion-recovery/grain-aware-controlled-v1')])
    parser.add_argument('--out', type=Path, default=Path('work/boundary/center-integrity-v1'))
    parser.add_argument('--wait-seconds', type=float, default=3600)
    parser.add_argument('--self-test', action='store_true')
    arguments = parser.parse_args()
    print(json.dumps(dict(malformed_control_checks=self_test()))) if arguments.self_test else run(arguments)
