"""Replay frozen nuisance predictions, then freeze an explicit complexity prior."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.endpoint_complexity_prior import fit_endpoint_complexity_prior
from cadence.screen_grain_conditioning import ConditionedObservation
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_covariance_recovery import all_canonical_scores
from probes.probe_hd_occupancy_graph import calibration_from_summary, write_json
from probes.probe_v11_conditioned_grain import PRODUCERS as BASE_PRODUCERS, OriginalStream
from probes.probe_v8_current_fit_residual import ARRAYS, load_imported_fit, run_case as render_case
from probes.probe_v8_full_input_covariance import _hash_file


PRODUCERS = (*BASE_PRODUCERS, 'cadence/endpoint_complexity_prior.py',
             'eval/test_endpoint_complexity_prior.py', 'probes/probe_v11_endpoint_complexity.py')


def freeze_case(imported, out):
    marker = json.loads((imported.parent/'all-fits-frozen.json').read_text())
    if json.loads((imported.parent/'report.json').read_text())['status'] != 'complete':
        raise ValueError('complete original conditioned run required')
    digest = marker['cases'][imported.name]['fit_sha256']
    if _hash_file(imported/'fit-frozen.json') != digest:
        raise ValueError('conditioned fit binding changed')
    previous = json.loads((imported/'fit-frozen.json').read_text())
    imported_files = {str(imported/'fit-frozen.json'): digest}
    for item in previous['files'].values():
        path = imported/item['path']
        if _hash_file(path) != item['sha256']:
            raise ValueError('frozen conditioned array/model changed')
        imported_files[str(path)] = item['sha256']
    for name, expected in marker['producers'].items():
        if _hash_file(ROOT/name) != expected or _hash_file(imported.parent/'producers'/name) != expected:
            raise ValueError('conditioned replay producer changed')
    baseline, metadata, binding = load_imported_fit(previous['imported_baseline']['directory'], fit_format='full-input')
    imported_files.update(binding['files'])
    calibration = calibration_from_summary(previous['calibration'])
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
    original = OriginalStream(case, binding)
    precision = np.asarray(next(iter(baseline.values())).report['covariance_metric']['precision'])
    with np.load(imported/'grain-model.npz') as archive:
        prediction, pattern_ids, energies = (archive[key] for key in ('predictions', 'pattern_ids', 'energy_by_pattern'))
    out.mkdir()
    drawings, reports, files = {}, {}, {}
    for identity in case.drawing_ids:
        def packets():
            for obs in original(identity):
                yield ConditionedObservation(obs, prediction[obs.source_id],
                    energies[pattern_ids, obs.source_id], precision)
        conditioned = fit_conditioned_drawing(packets, baseline[identity], calibration)
        for prefix, drawing in (('drawing', conditioned.drawing), ('independent', conditioned.baseline)):
            with np.load(imported/f'{prefix}-{identity}.npz') as archive:
                if not all(np.array_equal(archive[key], getattr(drawing, key)) for key in ARRAYS):
                    raise ValueError('original conditioned GLS/occupancy replay differs')
        result = fit_endpoint_complexity_prior(conditioned)
        drawings[identity] = result.drawing
        path = out/f'drawing-{identity}.npz'
        np.savez_compressed(path, **{key: getattr(result.drawing, key) for key in ARRAYS})
        files[identity] = dict(path=path.name, sha256=_hash_file(path))
        path = out/f'diagnostics-{identity}.npz'
        np.savez_compressed(path, **{key: value for key, value in result.diagnostics.items() if isinstance(value, np.ndarray)})
        files[f'diagnostics-{identity}'] = dict(path=path.name, sha256=_hash_file(path))
        reports[identity] = dict(report=result.report, drawing=result.drawing.report,
            conditioned_replay_all_arrays_exact=True,
            baseline_all_arrays_exact=all(np.array_equal(getattr(result.drawing, key), getattr(baseline[identity], key))
                                         for key in ARRAYS))
        print(json.dumps(dict(stage='complexity_candidate_frozen', case=out.name, identity=identity)), flush=True)
    if original.seen != binding['source_hashes']:
        raise ValueError('original all49 source stream was not reproduced')
    frozen = dict(status='frozen_before_target_scoring', imported_conditioned_directory=str(imported),
        imported_files=imported_files, files=files, drawings=reports, source_hashes=original.seen,
        supplied_context=previous['supplied_context'], all49_fit_inputs=True, heldout_source_ids=[],
        nuisance_predictions_unchanged=True, conditioned_replay_all_arrays_exact=True)
    write_json(out/'fit-frozen.json', frozen)
    return case, drawings, frozen, _hash_file(out/'fit-frozen.json')


def run(out, imported, video=False):
    out, imported = Path(out).resolve(), Path(imported).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        target = out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(content)
        producers[name] = hashlib.sha256(content).hexdigest()
    cases = {name: freeze_case(imported/name, out/name) for name in ('clean', 'grain')}
    write_json(out/'all-fits-frozen.json', dict(producers=producers,
        cases={name: dict(fit_sha256=value[3]) for name, value in cases.items()},
        all_candidates_fixed_before_any_oracle_scoring=True))
    reports = {}
    for name, (case, drawings, frozen, digest) in cases.items():
        files = {str(out/name/'fit-frozen.json'): digest, **frozen['imported_files'],
                 **{str(out/name/v['path']): v['sha256'] for v in frozen['files'].values()}}
        binding = dict(directory=str(out/name), format='endpoint-complexity',
            label='CONDITIONED GRAIN + COMPLEXITY PRIOR', files=files,
            source_hashes=frozen['source_hashes'], fitting_source_ids=list(range(49)),
            residual_source_ids=list(range(49)), heldout_source_ids=[], outside_known=True,
            original_fitted_arrays_unchanged=False, supplied_context=frozen['supplied_context'])
        report = render_case(case, drawings, binding, out/name/'review', video=video)
        canonical = all_canonical_scores(case, drawings)
        write_json(out/name/'canonical-evaluation.json', canonical)
        for path, expected in files.items():
            if _hash_file(path) != expected:
                raise ValueError('frozen candidate or imported evidence changed')
        reports[name] = dict(evaluation=report['evaluation']['summaries'],
            signal_leakage=report['evaluation']['signal_leakage'], totals=report['totals'],
            baseline_all_arrays_exact=all(v['baseline_all_arrays_exact'] for v in frozen['drawings'].values()))
        print(json.dumps(dict(case=name, **reports[name])), flush=True)
    if any(_hash_file(ROOT/name) != expected for name, expected in producers.items()):
        raise ValueError('producer changed during the experiment')
    write_json(out/'report.json', dict(status='complete', cases=reports, producers=producers,
        all_candidates_fixed_before_oracle=True, imported_conditioned_directory=str(imported),
        scope='explicit complexity regularizer, not a calibrated noise likelihood or certified opacity'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--imported', type=Path, default=ROOT/'work/decomposition-v11/conditioned-grain-review')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    run(args.out, args.imported, args.video)
