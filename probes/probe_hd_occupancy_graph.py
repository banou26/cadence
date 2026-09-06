"""Full native supplied-context occupancy-prior review on unchanged all49 inputs.

Both clean/grain fitted candidates freeze before any target scoring. Original
grain is restored through the existing actual fitted-residual hold component;
the residual can contain model errors and is not labeled extracted true grain.
"""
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

from cadence.inverse_drawing import CompositeObservation, _readonly
from cadence.noise_calibration import NoiseCalibration
from cadence.occupancy_graph import OccupancyConfig, fit_occupancy_drawing
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_covariance_recovery import all_canonical_scores
from probes.probe_hd_drawing import _observation_hash
from probes.probe_v8_current_fit_residual import (
    ARRAYS, PRODUCERS as RESIDUAL_PRODUCERS, load_imported_fit, run_case as render_residual_case,
)
from probes.probe_v8_full_input_covariance import (
    FullInputObservations, PRODUCERS as BASE_PRODUCERS, _hash_file,
)


PRODUCERS = tuple(dict.fromkeys((
    *BASE_PRODUCERS, *RESIDUAL_PRODUCERS, 'cadence/occupancy_graph.py',
    'eval/test_occupancy_graph.py', 'probes/probe_hd_occupancy_graph.py',
    'eval/test_hd_occupancy_graph_probe.py',
)))


def write_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def calibration_from_summary(value):
    """Reconstruct the immutable calibrated inputs, preserving provenance fields."""
    keys = ('bgr_covariance', 'bgr_sigma', 'pooled_sigma', 'reliable', 'status',
            'spatial', 'temporal', 'diagnostics')
    arguments = {key: value[key] for key in keys}
    arguments['bgr_covariance'] = _readonly(np.asarray(arguments['bgr_covariance'], np.float64))
    arguments['bgr_sigma'] = _readonly(np.asarray(arguments['bgr_sigma'], np.float64))
    calibration = NoiseCalibration(**arguments)
    if calibration.summary() != value:
        raise ValueError('imported calibration does not reproduce original summary exactly')
    return calibration


class BoundObservations:
    """A repeatable one-art source stream with whole-observation hash checks."""

    def __init__(self, inputs, identity, expected):
        self.inputs, self.identity, self.expected = inputs, identity, expected
        self.seen = {}

    def __call__(self):
        for observation in self.inputs.input_observations(self.identity):
            digest = _observation_hash(observation)
            if self.expected.get(observation.source_id) != digest:
                raise ValueError('original all49 observation changed before occupancy fitting')
            self.seen[observation.source_id] = digest
            yield (observation if isinstance(observation, CompositeObservation)
                   else CompositeObservation(**vars(observation)))


def freeze_case(archive, out, *, config=None):
    """No target RGBA is inspected here; only supplied observation inputs enter fit."""
    settings = OccupancyConfig() if config is None else config
    baseline, metadata, imported = load_imported_fit(archive, fit_format='full-input')
    frozen_path = Path(archive)/metadata['fit_file']
    previous = json.loads(frozen_path.read_text())
    calibration = calibration_from_summary(previous['calibration'])
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
    inputs = FullInputObservations(case)
    out.mkdir()
    selected, summaries, files, seen = {}, {}, {}, {}
    for identity in inputs.drawing_ids:
        stream = BoundObservations(inputs, identity, imported['source_hashes'])
        result = fit_occupancy_drawing(stream, baseline[identity], calibration, config=settings)
        # Even the exact zero-noise bypass must verify all current source bytes.
        if set(stream.seen) != set(baseline[identity].report['source_ids']):
            for _ in stream():
                pass
        if set(stream.seen) != set(baseline[identity].report['source_ids']):
            raise ValueError('occupancy observation coverage differs from original per-art fit')
        seen.update(stream.seen)
        drawing = result.drawing
        for name in ('supported', 'observation_count', 'information_ratio'):
            if not np.array_equal(getattr(drawing, name), getattr(baseline[identity], name)):
                raise ValueError('occupancy prior changed measured support or information')
        selected[identity] = drawing
        path = out/f'drawing-{identity}.npz'
        np.savez_compressed(path, **{name: getattr(drawing, name) for name in ARRAYS})
        files[identity] = dict(path=path.name, sha256=_hash_file(path))
        path = out/f'occupancy-{identity}.npz'
        arrays = {key: value for key, value in result.diagnostics.items()
                  if key != 'state' and isinstance(value, np.ndarray)}
        np.savez_compressed(path, state=result.state, **arrays)
        files[f'diagnostics-{identity}'] = dict(path=path.name, sha256=_hash_file(path))
        summaries[identity] = dict(occupancy=result.report, drawing=drawing.report,
            baseline_float_arrays_exact=all(np.array_equal(getattr(drawing, name), getattr(baseline[identity], name))
                                            for name in ARRAYS))
        print(json.dumps(dict(stage='occupancy_fit_before_oracle', case=out.name,
                              identity=identity, report=result.report)), flush=True)
    if seen != imported['source_hashes']:
        raise ValueError('original all49 source fingerprints were not fully reproduced')
    frozen = dict(status='all_art_candidates_frozen_before_oracle', config=asdict(settings),
        imported_baseline=imported, calibration=calibration.summary(), files=files, drawings=summaries,
        source_hashes=seen, source_ids=sorted(seen), heldout_source_ids=[],
        supplied_context='clean background, visibility, drawing ID, common canvas and exact integer placement',
        grain_restoration='existing actual fitted-source residual hold; not true grain extraction',
        zero_noise_policy='baseline byte-exact bypass', opacity_labels_supplied=False)
    path = out/'fit-frozen.json'
    write_json(path, frozen)
    return case, selected, frozen, _hash_file(path)


def verify_case(out, frozen, digest):
    if _hash_file(out/'fit-frozen.json') != digest:
        raise ValueError('occupancy fit freeze changed after evaluation')
    for file in frozen['files'].values():
        if _hash_file(out/file['path']) != file['sha256']:
            raise ValueError('occupancy candidate arrays changed')
    for path, digest in frozen['imported_baseline']['files'].items():
        if _hash_file(path) != digest:
            raise ValueError('imported baseline changed')


def run(out, baseline, *, video=False):
    out, baseline = Path(out).resolve(), Path(baseline).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    start = time.perf_counter()
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        target = out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(content)
        producers[name] = hashlib.sha256(content).hexdigest()
    candidates = {name: freeze_case(baseline/name, out/name) for name in ('clean', 'grain')}
    write_json(out/'all-fits-frozen.json', dict(
        cases={name: dict(fit_sha256=value[3]) for name, value in candidates.items()},
        producers=producers, all_candidates_fixed_before_any_oracle_scoring=True))
    reports = {}
    for name, (case, drawings, frozen, digest) in candidates.items():
        files = {str(out/name/'fit-frozen.json'): digest,
                 **{str(out/name/row['path']): row['sha256'] for row in frozen['files'].values()},
                 **frozen['imported_baseline']['files']}
        binding = dict(directory=str(out/name), format='occupancy-graph', label='OCCUPANCY GRAPH',
            files=files, source_hashes={int(key): value for key, value in frozen['source_hashes'].items()},
            fitting_source_ids=list(range(49)), residual_source_ids=list(range(49)), heldout_source_ids=[],
            outside_known=True, original_fitted_arrays_unchanged=False,
            supplied_context=frozen['supplied_context'], occupancy_config=frozen['config'])
        report = render_residual_case(case, drawings, binding, out/name/'review', video=video)
        canonical = all_canonical_scores(case, drawings)
        write_json(out/name/'canonical-evaluation.json', canonical)
        verify_case(out/name, frozen, digest)
        reports[name] = dict(evaluation=report['evaluation']['summaries'],
            signal_leakage=report['evaluation']['signal_leakage'], totals=report['totals'],
            canonical=canonical, all_baseline_arrays_exact=all(
                item['baseline_float_arrays_exact'] for item in frozen['drawings'].values()))
        print(json.dumps(dict(case=name, **reports[name])), flush=True)
    if any(_hash_file(ROOT/name) != digest for name, digest in producers.items()):
        raise ValueError('occupancy producer changed during experiment')
    result = dict(status='complete', cases=reports, producer_sha256=producers,
        all_fits_frozen_before_any_oracle=True, video=video, seconds=time.perf_counter()-start,
        scope='experimental conditional occupancy prior, not automatic layer decomposition')
    write_json(out/'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v8/full-input-covariance')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    run(args.out, args.baseline, video=args.video)


if __name__ == '__main__':
    main()
