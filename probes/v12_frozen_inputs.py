"""Import and exactly replay the preserved v11 source-only evidence."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.endpoint_complexity_prior import fit_endpoint_complexity_prior
from cadence.inverse_drawing import _readonly
from cadence.occupancy_graph import _fingerprint
from cadence.screen_grain_conditioning import ConditionedObservation
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_occupancy_graph import calibration_from_summary
from probes.probe_v11_conditioned_grain import OriginalStream
from probes.probe_v8_current_fit_residual import ARRAYS, load_imported_fit
from probes.probe_v8_full_input_covariance import _hash_file


ROOT = Path(__file__).resolve().parents[1]


def checked_run(directory):
    directory = Path(directory).resolve()
    marker_path, report_path = directory/'all-fits-frozen.json', directory/'report.json'
    marker, report = (json.loads(p.read_text()) for p in (marker_path, report_path))
    if report['status'] != 'complete' or not marker['all_candidates_fixed_before_any_oracle_scoring']:
        raise ValueError('completed, pre-evaluation frozen reference required')
    files = {str(p): _hash_file(p) for p in (marker_path, report_path)}
    for name, expected in marker['producers'].items():
        for path in (ROOT/name, directory/'producers'/name):
            if _hash_file(path) != expected:
                raise ValueError('reference producer changed')
            files[str(path)] = expected
    for name, item in marker['cases'].items():
        path = directory/name/'fit-frozen.json'
        if _hash_file(path) != item['fit_sha256']:
            raise ValueError('reference fit binding changed')
        files[str(path)] = item['fit_sha256']
    return marker, files


class FrozenTemporalModel:
    def __init__(self, directory, precision):
        directory = Path(directory)
        self.report = json.loads((directory/'grain-model.json').read_text())
        self.sources = {v['source_id']: (i, v['sha256']) for i, v in enumerate(self.report['sources'])}
        with np.load(directory/'grain-model.npz', allow_pickle=False) as archive:
            for name in ('predictions', 'pattern_ids', 'energy_by_pattern', 'available_by_pattern', 'mean', 'covariance'):
                setattr(self, name, _readonly(archive[name]))
        self.precision = _readonly(precision)

    def predict(self, observation):
        index, expected = self.sources.get(observation.source_id, (None, None))
        if index is None or _fingerprint(observation) != expected:
            raise ValueError('frozen temporal prediction requires original source bytes')
        return ConditionedObservation(observation, self.predictions[index],
            _readonly(self.energy_by_pattern[self.pattern_ids, index]), self.precision)


@dataclass
class ReferenceInputs:
    case: object
    original: OriginalStream
    baseline: dict
    calibration: object
    temporal: FrozenTemporalModel
    conditioned_directory: Path
    reference_directory: Path
    binding: dict
    imported_files: dict
    supplied_context: str


def import_reference(directory):
    directory = Path(directory).resolve()
    _, files = checked_run(directory.parent)
    best = json.loads((directory/'fit-frozen.json').read_text())
    conditioned = Path(best['imported_conditioned_directory'])
    _, temporal_files = checked_run(conditioned.parent)
    files.update(temporal_files)
    previous = json.loads((conditioned/'fit-frozen.json').read_text())
    for parent, record in ((directory, best), (conditioned, previous)):
        for item in record['files'].values():
            path = parent/item['path']
            if _hash_file(path) != item['sha256']:
                raise ValueError('reference drawing, diagnostics or nuisance archive changed')
            files[str(path)] = item['sha256']
    for path, expected in best['imported_files'].items():
        if _hash_file(path) != expected:
            raise ValueError('imported source evidence changed')
        files[path] = expected
    baseline, metadata, binding = load_imported_fit(previous['imported_baseline']['directory'], fit_format='full-input')
    files.update(binding['files'])
    calibration = calibration_from_summary(previous['calibration'])
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
    precision = np.asarray(next(iter(baseline.values())).report['covariance_metric']['precision'])
    return ReferenceInputs(case, OriginalStream(case, binding), baseline, calibration,
        FrozenTemporalModel(conditioned, precision), conditioned, directory, binding, files, best['supplied_context'])


def replay_reference(inputs):
    best = json.loads((inputs.reference_directory/'fit-frozen.json').read_text())
    results = {}
    for identity in inputs.case.drawing_ids:
        def packets():
            for observation in inputs.original(identity):
                yield inputs.temporal.predict(observation)
        conditioned = fit_conditioned_drawing(packets, inputs.baseline[identity], inputs.calibration)
        result = fit_endpoint_complexity_prior(conditioned)
        for path, drawing in (
                (inputs.conditioned_directory/f'independent-{identity}.npz', conditioned.baseline),
                (inputs.conditioned_directory/f'drawing-{identity}.npz', conditioned.drawing),
                (inputs.reference_directory/best['files'][identity]['path'], result.drawing)):
            with np.load(path, allow_pickle=False) as archive:
                if not all(np.array_equal(archive[key], getattr(drawing, key)) for key in ARRAYS):
                    raise ValueError('conditioned independent, occupancy or complexity replay differs')
        results[identity] = result
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('original all49 sources were not reproduced')
    return results


def verify_inputs(inputs):
    for path, expected in inputs.imported_files.items():
        if _hash_file(path) != expected:
            raise ValueError('preserved reference input changed during experiment')
