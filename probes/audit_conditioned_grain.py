"""Read-only source/provenance audit of a frozen conditional-grain treatment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import CompositeObservation
from cadence.occupancy_graph import _fingerprint
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_v8_current_fit_residual import load_imported_fit


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(4*1024*1024):
            h.update(block)
    return h.hexdigest()


def run(source):
    source = Path(source)
    freeze = json.loads((source/'all-fits-frozen.json').read_text())
    for name, expected in freeze['producers'].items():
        if digest(ROOT/name) != expected or digest(source/'producers'/name) != expected:
            raise ValueError('frozen producer mismatch')
    cases = {}
    for name in ('clean', 'grain'):
        path = source/name
        fit_path = path/'fit-frozen.json'
        if digest(fit_path) != freeze['cases'][name]['fit_sha256']:
            raise ValueError('fit freeze binding mismatch')
        fit = json.loads(fit_path.read_text())
        model = json.loads((path/'grain-model.json').read_text())
        for record in fit['files'].values():
            if digest(path/record['path']) != record['sha256']:
                raise ValueError('frozen result file mismatch')
        _, metadata, binding = load_imported_fit(fit['imported_baseline']['directory'], fit_format='full-input')
        w = np.asarray(next(iter(fit['drawings'].values()))['report']['precision'])
        archive = np.load(path/'grain-model.npz')
        covariance, mean = archive['covariance'], archive['mean']
        energy, available, pattern_ids = archive['energy_by_pattern'], archive['available_by_pattern'], archive['pattern_ids']
        ids = model['source_ids']
        source_index = {v: i for i, v in enumerate(ids)}
        temporal = len(ids)
        all_coordinates = np.arange(3*temporal)
        maximum_covariance_error, maximum_energy_error = 0., 0.
        accepted = 0
        operators = {}
        records = []
        for pattern in model['patterns']:
            known = [source_index[v] for v in pattern['known_source_ids']]
            observations = (3*np.asarray(known)[:, None]+np.arange(3)).ravel().astype(int)
            rows = pattern['query_evaluation']
            if not rows:
                continue
            missing = [source_index[r['source_id']] for r in rows]
            if set(known) & set(missing):
                raise ValueError('a query is its own source donor')
            query = (3*np.asarray(missing)[:, None]+np.arange(3)).ravel().astype(int)
            coo = covariance[np.ix_(observations, observations)]
            cqo = covariance[np.ix_(query, observations)]
            operator = np.linalg.solve(coo+model['config']['ridge_sigma']**2*np.eye(len(observations)), cqo.T).T
            # Independent full linear-transform identity, not the block
            # subtraction used by the producer.
            linear = np.eye(3*temporal)[query]
            linear[:, observations] -= operator
            residual = linear@covariance@linear.T
            operators[pattern['pattern_id']] = (observations, query, operator)
            for j, record in enumerate(rows):
                t = source_index[record['source_id']]
                theoretical = max(0., float(np.trace(w@residual[3*j:3*j+3, 3*j:3*j+3])))
                maximum_covariance_error = max(maximum_covariance_error, abs(theoretical-record['modeled_residual_energy']))
                decision = record['raw_validation_energy'] > 0 and record['residual_validation_energy'] <= (
                    1-model['config']['minimum_validation_gain'])*record['raw_validation_energy']
                if decision != record['applied'] or decision != bool(available[pattern['pattern_id'], t]):
                    raise ValueError('validation gate or stored availability mismatch')
                expected = max(theoretical, record['residual_validation_energy']) if decision else max(
                    model['original_noise_energy'], record['raw_validation_energy'])
                maximum_energy_error = max(maximum_energy_error, abs(expected-energy[pattern['pattern_id'], t]))
                accepted += decision
                records.append(dict(pattern=pattern['pattern_id'], source_id=record['source_id'],
                    donor_count=len(known), applied=decision, modeled_energy=theoretical))
        if maximum_covariance_error > 1e-10 or maximum_energy_error > 1e-10:
            raise ValueError('stored ridge covariance/noise energy arithmetic differs')
        # Select only by source evidence: three evenly spaced accepted pattern
        # IDs, and the first query with visible pixels. No artwork labels enter.
        candidates = [r for r in model['patterns'] if any(q['applied'] and q['query_pixels'] for q in r['query_evaluation'])]
        samples = []
        if candidates:
            chosen = [candidates[i] for i in np.unique(np.linspace(0, len(candidates)-1, 3, dtype=int))]
            for pattern in chosen:
                locations = np.flatnonzero(pattern_ids.ravel() == pattern['pattern_id'])
                samples.append(dict(pattern_id=pattern['pattern_id'],
                    source_id=next(q['source_id'] for q in pattern['query_evaluation'] if q['applied'] and q['query_pixels']),
                    locations=locations))
        case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'], screen_shape=tuple(metadata['native_shape']),
                                  local_shape=tuple(metadata['local_shape']))
        selected = []
        for sample in samples:
            obs = CompositeObservation(**vars(case.source_observation(sample['source_id'])))
            dx, dy = obs.local_to_screen[:2, 2].astype(int)
            yy, xx = np.unravel_index(sample['locations'], case.screen_shape)
            eligible = ((xx >= dx) & (xx < dx+case.local_shape[1]) & (yy >= dy)
                & (yy < dy+case.local_shape[0]) & obs.unoccluded[yy, xx])
            locations = sample['locations'][eligible]
            if not len(locations):
                raise ValueError('reported query had no supplied-visible covered pixels')
            for location in locations[np.unique(np.linspace(0, len(locations)-1, 3, dtype=int))]:
                selected.append(dict(pattern_id=sample['pattern_id'], source_id=sample['source_id'],
                                     flat_location=int(location)))
        residuals = np.empty((temporal, len(selected), 3))
        source_hashes_checked = 0
        for t in ids:
            obs = CompositeObservation(**vars(case.source_observation(t)))
            if _fingerprint(obs) != model['sources'][source_index[t]]['sha256']:
                raise ValueError('original source fingerprint differs')
            source_hashes_checked += 1
            if selected:
                positions = np.array([r['flat_location'] for r in selected])
                residuals[source_index[t]] = (obs.image-obs.background).reshape(-1, 3)[positions]
        maximum_prediction_error = 0.
        if selected:
            predictions = archive['predictions']
            for k, record in enumerate(selected):
                observations, query, operator = operators[record['pattern_id']]
                expected = mean[query]+operator@(residuals[:, k].ravel()[observations]-mean[observations])
                t = source_index[record['source_id']]
                offset = int(np.flatnonzero(query == 3*t)[0])
                actual = predictions[t].reshape(-1, 3)[record['flat_location']]
                error = float(np.max(np.abs(actual-expected[offset:offset+3].astype(np.float32))))
                maximum_prediction_error = max(maximum_prediction_error, error)
                record['stored_float32_error'] = error
            del predictions
        if maximum_prediction_error > 2e-6:
            raise ValueError('stored predictions differ from original donor residuals')
        cases[name] = dict(source_hashes_checked=source_hashes_checked, pattern_query_checks=len(records),
            accepted_queries=accepted, maximum_ridge_covariance_error=maximum_covariance_error,
            maximum_stored_energy_error=maximum_energy_error,
            prediction_samples=selected, maximum_stored_prediction_error=maximum_prediction_error,
            independent_theory_formula='H C H^T, H=query selection minus learned donor operator',
            all_query_donor_sets_disjoint=True, source_ids=ids)
        archive.close()
    return dict(status='passed', source=str(source.resolve()), cases=cases,
        producer_bindings_checked=len(freeze['producers']), target_truth_read=False,
        fitted_alpha_read_for_prediction=False, quality_acceptance=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    result = run(args.source)
    result['audit_producer_sha256'] = digest(__file__)
    (args.out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, allow_nan=False), flush=True)
