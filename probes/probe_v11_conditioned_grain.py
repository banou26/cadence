"""Native conditional-grain refit, with all candidates frozen before scoring."""
from dataclasses import asdict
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
from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.inverse_drawing import CompositeObservation
from cadence.occupancy_graph import OccupancyConfig
from cadence.screen_grain_conditioning import ScreenGrainConfig, fit_screen_grain
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_covariance_recovery import all_canonical_scores
from probes.probe_hd_drawing import _observation_hash
from probes.probe_hd_occupancy_graph import PRODUCERS as BASE_PRODUCERS, calibration_from_summary, write_json
from probes.probe_v8_current_fit_residual import ARRAYS, load_imported_fit, run_case as render_case
from probes.probe_v8_full_input_covariance import _hash_file


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS,
    'cadence/screen_grain_conditioning.py', 'eval/test_screen_grain_conditioning.py',
    'cadence/conditioned_drawing.py', 'eval/test_conditioned_drawing.py',
    'probes/probe_v11_conditioned_grain.py')))


class OriginalStream:
    def __init__(self, case, binding):
        self.case, self.expected = case, binding['source_hashes']
        self.seen = {}

    def __call__(self, identity=None):
        for source_id in self.case.source_ids:
            if identity is not None and self.case.drawing_id_at_source(source_id) != identity:
                continue
            original = self.case.source_observation(source_id)
            digest = _observation_hash(original)
            if self.expected.get(source_id) != digest:
                raise ValueError('source bytes differ from the complete all49 imported fit')
            self.seen[source_id] = digest
            yield CompositeObservation(**vars(original))


def freeze_case(archive, out):
    baseline, metadata, binding = load_imported_fit(archive, fit_format='full-input')
    previous = json.loads((Path(archive)/metadata['fit_file']).read_text())
    calibration = calibration_from_summary(previous['calibration'])
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
    original = OriginalStream(case, binding)
    precision = np.asarray(next(iter(baseline.values())).report['covariance_metric']['precision'])
    settings, prior = ScreenGrainConfig(), OccupancyConfig()
    out.mkdir()
    print(json.dumps(dict(stage='fit_null_grain_model', case=out.name)), flush=True)
    model = fit_screen_grain(original, case.local_shape, precision=precision,
        original_noise_energy=float(np.trace(precision@calibration.bgr_covariance)),
        outside_known=True, config=settings)
    path = out/'grain-model.npz'
    np.savez(path, predictions=model.predictions, mean=model.mean, covariance=model.covariance,
        pattern_ids=model.pattern_ids, energy_by_pattern=model.energy_by_pattern,
        available_by_pattern=model.available_by_pattern)
    files = {'grain-model': dict(path=path.name, sha256=_hash_file(path))}
    write_json(out/'grain-model.json', model.report)
    files['grain-model-report'] = dict(path='grain-model.json', sha256=_hash_file(out/'grain-model.json'))
    drawings, independent, reports = {}, {}, {}
    for identity in case.drawing_ids:
        def packets():
            for observation in original(identity):
                yield model.predict(observation)
        result = fit_conditioned_drawing(packets, baseline[identity], calibration, config=prior)
        drawings[identity], independent[identity] = result.drawing, result.baseline
        for prefix, drawing in (('drawing', result.drawing), ('independent', result.baseline)):
            for name in ('supported', 'observation_count', 'information_ratio'):
                if not np.array_equal(getattr(drawing, name), getattr(baseline[identity], name)):
                    raise ValueError('conditional refit changed measured support')
            path = out/f'{prefix}-{identity}.npz'
            np.savez_compressed(path, **{name: getattr(drawing, name) for name in ARRAYS})
            files[f'{prefix}-{identity}'] = dict(path=path.name, sha256=_hash_file(path))
        path = out/f'diagnostics-{identity}.npz'
        arrays = {key: value for key, value in result.diagnostics.items()
                  if key != 'state' and isinstance(value, np.ndarray)}
        np.savez_compressed(path, state=result.state, **arrays)
        files[f'diagnostics-{identity}'] = dict(path=path.name, sha256=_hash_file(path))
        reports[identity] = dict(report=result.report, drawing=result.drawing.report,
            independent=result.baseline.report,
            original_arrays_exact=all(np.array_equal(getattr(result.drawing, key), getattr(baseline[identity], key))
                                      for key in ARRAYS))
        print(json.dumps(dict(stage='conditioned_fit_frozen', case=out.name, identity=identity)), flush=True)
    if original.seen != binding['source_hashes']:
        raise ValueError('original source stream was not fully reproduced')
    frozen = dict(status='frozen_before_any_target_scoring', imported_baseline=binding,
        source_hashes=original.seen, files=files, drawings=reports,
        nuisance_config=asdict(settings), occupancy_config=asdict(prior),
        grain_model_report='grain-model.json', calibration=calibration.summary(),
        supplied_context='clean background, visibility, finite outside-known canvas, drawing IDs, integer placement',
        rendering='original observed residual hold, not predicted-noise replacement',
        corrected_samples_clipped=False, heldout_source_ids=[], all49_fit_inputs=True)
    write_json(out/'fit-frozen.json', frozen)
    return case, drawings, independent, frozen, _hash_file(out/'fit-frozen.json')


def run(out, baseline, video=False):
    out, baseline = Path(out).resolve(), Path(baseline).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    started, producers = time.perf_counter(), {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        target = out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(content)
        producers[name] = hashlib.sha256(content).hexdigest()
    candidates = {name: freeze_case(baseline/name, out/name) for name in ('clean', 'grain')}
    write_json(out/'all-fits-frozen.json', dict(producers=producers,
        cases={name: dict(fit_sha256=value[4]) for name, value in candidates.items()},
        all_candidates_fixed_before_any_oracle_scoring=True))
    reports = {}
    for name, (case, drawings, independent, frozen, digest) in candidates.items():
        files = {str(out/name/'fit-frozen.json'): digest,
                 **{str(out/name/v['path']): v['sha256'] for v in frozen['files'].values()},
                 **frozen['imported_baseline']['files']}
        binding = dict(directory=str(out/name), format='conditioned-grain', label='CONDITIONED GRAIN + OCCUPANCY',
            files=files, source_hashes=frozen['source_hashes'], fitting_source_ids=list(range(49)),
            residual_source_ids=list(range(49)), heldout_source_ids=[], outside_known=True,
            original_fitted_arrays_unchanged=False, supplied_context=frozen['supplied_context'])
        report = render_case(case, drawings, binding, out/name/'review', video=video)
        canonical = dict(occupancy=all_canonical_scores(case, drawings),
                         independent=all_canonical_scores(case, independent))
        write_json(out/name/'canonical-evaluation.json', canonical)
        for path, expected in files.items():
            if _hash_file(path) != expected:
                raise ValueError('frozen fitted/input artifact changed')
        reports[name] = dict(evaluation=report['evaluation']['summaries'],
            signal_leakage=report['evaluation']['signal_leakage'], totals=report['totals'],
            original_arrays_exact=all(v['original_arrays_exact'] for v in frozen['drawings'].values()))
        print(json.dumps(dict(case=name, **reports[name])), flush=True)
    if any(_hash_file(ROOT/name) != digest for name, digest in producers.items()):
        raise ValueError('producer changed during the native experiment')
    result = dict(status='complete', cases=reports, producers=producers,
        seconds=time.perf_counter()-started, all_candidates_frozen_before_oracle=True,
        automatic_decomposition=False, predicted_grain_used_as_output_replacement=False)
    write_json(out/'report.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v8/full-input-covariance')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    run(args.out, args.baseline, args.video)
