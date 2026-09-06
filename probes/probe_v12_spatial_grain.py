"""Frozen five-point nuisance experiment; original artwork rules stay fixed."""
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
from cadence.spatial_screen_grain import fit_spatial_screen_grain, merge_spatial_prediction
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v11_endpoint_complexity import PRODUCERS as BASE_PRODUCERS
from probes.probe_v8_current_fit_residual import ARRAYS, run_case as render_case
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, replay_reference, verify_inputs


PRODUCERS = (*BASE_PRODUCERS, 'probes/v12_frozen_inputs.py', 'eval/test_v12_frozen_inputs.py',
    'cadence/spatial_screen_grain.py', 'eval/test_spatial_screen_grain.py', 'probes/probe_v12_spatial_grain.py')


def freeze_case(reference, out):
    inputs = import_reference(reference)
    reproduced = replay_reference(inputs)
    out.mkdir()
    print(json.dumps(dict(stage='original_all_arrays_replayed', case=out.name)), flush=True)
    model = fit_spatial_screen_grain(inputs.original, inputs.case.local_shape,
        precision=inputs.temporal.precision,
        original_noise_energy=inputs.temporal.report['original_noise_energy'], outside_known=True)
    queries = [q for p in model.report['patterns'] for q in p['queries'] if q['spatial_accepted']]
    summary = dict(accepted_queries=model.report['spatial_accepted_pixels'],
        accepted_pattern_queries=len(queries), patterns=len(model.report['patterns']),
        covariance_shape=model.report['covariance_shape'],
        weighted_spatial_energy=sum(q['query_pixels']*q['spatial_validation_energy'] for q in queries),
        weighted_matched_temporal_energy=sum(q['query_pixels']*q['temporal_validation_energy'] for q in queries),
        comparison_is_frozen_v11=False)
    print(json.dumps(dict(stage='source_only_spatial_validation', case=out.name, **summary)), flush=True)
    path = out/'spatial-model.npz'
    np.savez(path, predictions=model.predictions, spatial_accepted=model.spatial_accepted,
        pattern_ids=model.pattern_ids, energy_by_pattern=model.energy_by_pattern,
        mean=model.mean, covariance=model.covariance)
    files = {'spatial-model': dict(path=path.name, sha256=_hash_file(path))}
    write_json(out/'spatial-model.json', model.report)
    files['spatial-model-report'] = dict(path='spatial-model.json', sha256=_hash_file(out/'spatial-model.json'))
    drawings, reports = {}, {}
    for identity in inputs.case.drawing_ids:
        def packets():
            for obs in inputs.original(identity):
                old = inputs.temporal.predict(obs)
                yield merge_spatial_prediction(old, model.predict(obs))
        result = fit_endpoint_complexity_prior(fit_conditioned_drawing(
            packets, inputs.baseline[identity], inputs.calibration))
        drawing = result.drawing
        for key in ('supported', 'observation_count', 'information_ratio'):
            if not np.array_equal(getattr(drawing, key), getattr(reproduced[identity].drawing, key)):
                raise ValueError('spatial conditioning changed original measured support')
        exact = all(np.array_equal(getattr(drawing, key), getattr(reproduced[identity].drawing, key)) for key in ARRAYS)
        if not model.spatial_accepted.any() and not exact:
            raise ValueError('all-rejected spatial predictions did not preserve exact prior output')
        for key, fitted in ((identity, drawing), ('independent-'+identity, result.baseline)):
            path = out/(key+'.npz')
            np.savez_compressed(path, **{field: getattr(fitted, field) for field in ARRAYS})
            files[key] = dict(path=path.name, sha256=_hash_file(path))
        path = out/('diagnostics-'+identity+'.npz')
        np.savez_compressed(path, state=result.state, **{key: value for key, value in result.diagnostics.items()
            if key != 'state' and isinstance(value, np.ndarray)})
        files['diagnostics-'+identity] = dict(path=path.name, sha256=_hash_file(path))
        drawings[identity] = drawing
        reports[identity] = dict(report=result.report, drawing=drawing.report,
            original_best_arrays_exact=exact, unchanged_artwork_prior=True)
        print(json.dumps(dict(stage='candidate_frozen', case=out.name, identity=identity, exact_reference=exact)), flush=True)
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('original all49 source stream changed')
    frozen = dict(status='frozen_before_any_target_scoring', files=files, drawings=reports,
        imported_files=inputs.imported_files, source_hashes=inputs.original.seen,
        imported_conditioned_directory=str(inputs.conditioned_directory),
        imported_reference_directory=str(inputs.reference_directory), supplied_context=inputs.supplied_context,
        conditioned_replay_all_arrays_exact=True, all49_fit_inputs=True, heldout_source_ids=[],
        nuisance_predictions_unchanged=not bool(model.spatial_accepted.any()), spatial_summary=summary,
        unchanged_occupancy_and_complexity_settings=True,
        output_grain='original observed residual hold, not predicted nuisance replacement')
    write_json(out/'fit-frozen.json', frozen)
    verify_inputs(inputs)
    return inputs.case, drawings, frozen, _hash_file(out/'fit-frozen.json')


def run(out, reference, video=False):
    out, reference = Path(out).resolve(), Path(reference).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        producers[name] = hashlib.sha256(content).hexdigest()
    candidates = {name: freeze_case(reference/name, out/name) for name in ('clean', 'grain')}
    write_json(out/'all-fits-frozen.json', dict(producers=producers,
        cases={name: dict(fit_sha256=value[3]) for name, value in candidates.items()},
        all_candidates_fixed_before_any_oracle_scoring=True))
    reports = {}
    for name, (case, drawings, frozen, digest) in candidates.items():
        files = {str(out/name/'fit-frozen.json'): digest, **frozen['imported_files'],
            **{str(out/name/v['path']): v['sha256'] for v in frozen['files'].values()}}
        binding = dict(directory=str(out/name), format='spatial-conditioned-grain',
            label='SPATIAL GRAIN + UNCHANGED ARTWORK PRIOR', files=files,
            source_hashes=frozen['source_hashes'], fitting_source_ids=list(range(49)),
            residual_source_ids=list(range(49)), heldout_source_ids=[], outside_known=True,
            original_fitted_arrays_unchanged=False, supplied_context=frozen['supplied_context'])
        report = render_case(case, drawings, binding, out/name/'review', video=video)
        reports[name] = dict(evaluation=report['evaluation']['summaries'],
            signal_leakage=report['evaluation']['signal_leakage'], totals=report['totals'],
            spatial_summary=frozen['spatial_summary'])
        for path, expected in files.items():
            if _hash_file(path) != expected:
                raise ValueError('frozen candidate or imported evidence changed')
        print(json.dumps(dict(case=name, **reports[name])), flush=True)
    if any(_hash_file(ROOT/name) != expected for name, expected in producers.items()):
        raise ValueError('producer changed during native experiment')
    write_json(out/'report.json', dict(status='complete', cases=reports, producers=producers,
        all_candidates_fixed_before_oracle=True, automatic_decomposition=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    run(args.out, args.reference, args.video)
