"""Read-only channel geometry audit of frozen certified-null grain covariance."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.screen_grain_conditioning import conditional_operator


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def symmetric_root(matrix):
    eigenvalues, vectors = np.linalg.eigh((matrix+matrix.T)/2)
    if eigenvalues.min() <= 0:
        raise ValueError('positive-definite original precision required')
    return (vectors*np.sqrt(eigenvalues))@vectors.T


def geometry(covariance, root):
    matrix = root@covariance@root
    matrix = (matrix+matrix.T)/2
    values = np.linalg.eigvalsh(matrix)
    trace = float(np.trace(matrix))
    return dict(trace=trace, eigenvalues=values.tolist(),
        normalized_eigenvalues=(values/trace).tolist() if trace > 0 else None,
        condition_number=float(values[-1]/values[0]) if values[0] > 0 else None,
        rank_above_relative_1e_8=int(np.count_nonzero(values > max(0., trace)*1e-8)))


def weighted_summary(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    valid = (weights > 0) & np.isfinite(values)
    values, weights = values[valid], weights[valid]
    if not len(values):
        return None
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    quantiles = {str(q): float(values[order[min(len(order)-1,
        np.searchsorted(cumulative, q*cumulative[-1], side='left'))]]) for q in (.05, .5, .95)}
    return dict(mean=float(np.average(values, weights=weights)), minimum=float(values.min()),
                maximum=float(values.max()), pixel_weighted_quantiles=quantiles)


def floored_precision(covariance, sigma):
    inverse = np.linalg.inv(covariance+sigma*sigma*np.eye(3))
    return inverse*3/np.trace(inverse)


def analyze(model, covariance, precision, available, energy_by_pattern):
    sources = model['source_ids']
    positions = {source_id: i for i, source_id in enumerate(sources)}
    if len(positions) != len(sources) or covariance.shape != (3*len(sources), 3*len(sources)):
        raise ValueError('unique chronological sources and complete time-by-channel covariance required')
    root = symmetric_root(precision)
    rows, raw_matrices, residual_matrices, weights = [], [], [], []
    maximum_trace_error = 0.
    for pattern in model['patterns']:
        observed_times = [positions[source_id] for source_id in pattern['known_source_ids']]
        queries = pattern['query_evaluation']
        if not queries:
            continue
        missing_times = [positions[row['source_id']] for row in queries]
        observed = (3*np.asarray(observed_times)[:, None]+np.arange(3)).ravel()
        query = (3*np.asarray(missing_times)[:, None]+np.arange(3)).ravel()
        operator, residual = conditional_operator(covariance, observed, query, model['config']['ridge_sigma'])
        # A separate H C H^T expression checks the ridge residual algebra.
        transform = np.zeros((len(query), len(covariance)))
        transform[np.arange(len(query)), query] = 1
        transform[:, observed] -= operator
        np.testing.assert_allclose(residual, transform@covariance@transform.T, atol=1e-11, rtol=1e-10)
        for offset, stored in enumerate(queries):
            t, pattern_id = missing_times[offset], pattern['pattern_id']
            raw = covariance[3*t:3*t+3, 3*t:3*t+3]
            block = residual[3*offset:3*offset+3, 3*offset:3*offset+3]
            raw_geometry, residual_geometry = geometry(raw, root), geometry(block, root)
            trace_error = abs(residual_geometry['trace']-stored['modeled_residual_energy'])
            maximum_trace_error = max(maximum_trace_error, trace_error)
            if trace_error > 1e-10*max(1., abs(stored['modeled_residual_energy'])):
                raise ValueError('reconstructed conditional energy differs from frozen model')
            if bool(available[pattern_id, t]) != stored['applied']:
                raise ValueError('accepted query flag differs from frozen array')
            if stored['applied'] and not np.isclose(energy_by_pattern[pattern_id, t],
                    max(stored['modeled_residual_energy'], stored['residual_validation_energy']), atol=1e-12, rtol=1e-12):
                raise ValueError('stored energy differs from frozen modeled/validation maximum')
            if min(np.trace(raw), np.trace(block)) <= 0:
                raise ValueError('positive covariance traces required for channel-shape audit')
            normalized_difference = float(np.linalg.norm(block/np.trace(block)-raw/np.trace(raw)))
            raw_values, raw_vectors = np.linalg.eigh(raw)
            residual_values, residual_vectors = np.linalg.eigh(block)
            angle = float(np.degrees(np.arccos(np.clip(abs(raw_vectors[:, -1]@residual_vectors[:, -1]), 0, 1))))
            row = dict(pattern_id=pattern_id, source_id=stored['source_id'],
                observed_source_ids=pattern['known_source_ids'], query_is_observed=t in observed_times,
                applied=stored['applied'], query_pixels=stored['query_pixels'],
                raw_w_geometry=raw_geometry, residual_w_geometry=residual_geometry,
                raw_channel_eigenvalues=raw_values.tolist(), residual_channel_eigenvalues=residual_values.tolist(),
                normalized_channel_frobenius_difference=normalized_difference,
                principal_channel_angle_degrees=angle,
                modeled_trace_ratio=residual_geometry['trace']/raw_geometry['trace'],
                raw_validation_energy=stored['raw_validation_energy'],
                residual_validation_energy=stored['residual_validation_energy'])
            rows.append(row)
            raw_matrices.append(raw)
            residual_matrices.append(block)
            weights.append(stored['query_pixels'] if stored['applied'] else 0)
    weights = np.asarray(weights, np.int64)
    if int(weights.sum()) != model['predicted_queries'] or weights.sum() == 0:
        raise ValueError('accepted query-pixel denominator differs from frozen prediction count')
    raw_matrices, residual_matrices = np.asarray(raw_matrices), np.asarray(residual_matrices)
    raw_average = np.average(raw_matrices, axis=0, weights=weights)
    residual_average = np.average(residual_matrices, axis=0, weights=weights)
    summary = dict(accepted_pattern_queries=sum(row['applied'] for row in rows),
        accepted_positive_pixel_queries=int(np.count_nonzero(weights)), accepted_query_pixels=int(weights.sum()),
        all_evaluated_pattern_queries=len(rows),
        modeled_energy_reconstruction_maximum_absolute_error=maximum_trace_error,
        original_precision=precision.tolist(),
        weighted_raw_covariance=raw_average.tolist(), weighted_residual_covariance=residual_average.tolist(),
        weighted_raw_w_geometry=geometry(raw_average, root),
        weighted_residual_w_geometry=geometry(residual_average, root),
        weighted_raw_identity_geometry=geometry(raw_average, np.eye(3)),
        weighted_residual_identity_geometry=geometry(residual_average, np.eye(3)),
        weighted_modeled_energy_ratio=float(np.trace(precision@residual_average)/np.trace(precision@raw_average)),
        weighted_validation_energy_ratio=float(np.dot(weights, [row['residual_validation_energy'] for row in rows])
            /np.dot(weights, [row['raw_validation_energy'] for row in rows])))
    for key in ('normalized_channel_frobenius_difference', 'principal_channel_angle_degrees', 'modeled_trace_ratio'):
        summary[key] = weighted_summary([row[key] for row in rows], weights)
    for prefix in ('raw', 'residual'):
        summary[prefix+'_w_condition_number'] = weighted_summary([
            row[prefix+'_w_geometry']['condition_number'] or np.nan for row in rows], weights)
    return summary, rows, dict(raw_covariance=raw_matrices, residual_covariance=residual_matrices,
        accepted_query_pixel_weights=weights, pattern_ids=np.asarray([row['pattern_id'] for row in rows]),
        source_ids=np.asarray([row['source_id'] for row in rows]))


def run(directory, out):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen_path, marker_path = directory/'fit-frozen.json', directory.parent/'all-fits-frozen.json'
    frozen, marker = (json.loads(path.read_text()) for path in (frozen_path, marker_path))
    if digest(frozen_path) != marker['cases'][directory.name]['fit_sha256']:
        raise ValueError('original conditioned fit binding changed')
    inputs = {str(path): digest(path) for path in (frozen_path, marker_path)}
    helper = 'cadence/screen_grain_conditioning.py'
    for path in (ROOT/helper, directory.parent/'producers'/helper):
        if digest(path) != marker['producers'][helper]:
            raise ValueError('conditional covariance producer differs from frozen revision')
        inputs[str(path)] = digest(path)
    for key in ('grain-model', 'grain-model-report'):
        item = frozen['files'][key]
        path = directory/item['path']
        if digest(path) != item['sha256']:
            raise ValueError('frozen grain model changed')
        inputs[str(path)] = item['sha256']
    model = json.loads((directory/frozen['files']['grain-model-report']['path']).read_text())
    metric = frozen['drawings']['a']['independent']['covariance_metric']
    precision = np.asarray(metric['precision'])
    for row in frozen['drawings'].values():
        np.testing.assert_array_equal(row['independent']['covariance_metric']['precision'], precision)
    with np.load(directory/frozen['files']['grain-model']['path'], allow_pickle=False) as archive:
        covariance = archive['covariance']
        available, energies = archive['available_by_pattern'], archive['energy_by_pattern']
    summary, rows, arrays = analyze(model, covariance, precision, available, energies)
    floor = metric['config']['noise_floor_sigma']
    raw = np.asarray(summary['weighted_raw_covariance'])
    residual = np.asarray(summary['weighted_residual_covariance'])
    raw_precision, residual_precision = floored_precision(raw, floor), floored_precision(residual, floor)
    summary['fixed_floor_sensitivity_not_a_fitter_change'] = dict(noise_floor_sigma=floor,
        floor_role=metric['floor_role'], raw_trace_normalized_precision=raw_precision.tolist(),
        residual_trace_normalized_precision=residual_precision.tolist(),
        raw_eigenvalues=np.linalg.eigvalsh(raw_precision).tolist(),
        residual_eigenvalues=np.linalg.eigvalsh(residual_precision).tolist())
    producer_path = Path(__file__).resolve()
    producer_directory = out/'producers'
    producer_directory.mkdir()
    for path in (producer_path, ROOT/helper):
        (producer_directory/path.name).write_bytes(path.read_bytes())
    report = dict(status='complete', input_files=inputs, diagnostic_producer_sha256=digest(producer_path),
        source_scope='archived certified-null calibration covariance and reported geometry-derived query counts only',
        observations_or_fixture_truth_loaded=False, prediction_pixels_loaded=False,
        calibration=dict(training_paths=model['training_paths'], validation_paths=model['validation_paths'],
            covariance_shape=model['covariance_shape'], source_ids=model['source_ids'],
            validation_unit=model['validation_unit'], effective_independent_samples=None),
        summary=summary, rows=rows, limitations=[
            'Per-pattern residual matrices are modeled from the training null covariance, not heldout empirical 3x3 estimates.',
            'Archived heldout validation retains scalar W energies only, so channel orientation cannot be independently validated here.',
            'Calibration uses correlated spatial trajectories; sample counts are not effective independent observations and no confidence interval is asserted.',
            'Covariance transport from certified-null patches to covered artwork remains a stationarity assumption.',
            'These are marginal same-screen query covariances, not the joint covariance along a moving canonical-material trajectory.',
            'The raw empirical grain is nearly singular; W also includes an explicit isotropic model-error floor, so whitened condition numbers do not by themselves prove a bad metric.',
            'The fixed-floor precision comparison is a sensitivity diagnostic, not a proposed likelihood or refit.'])
    np.savez_compressed(out/'query-covariances.npz', **arrays)
    report['query_covariances_sha256'] = digest(out/'query-covariances.npz')
    for path, expected in inputs.items():
        if digest(path) != expected:
            raise ValueError('frozen input changed during read-only audit')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'work/decomposition-v11/conditioned-grain-review/grain')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)
