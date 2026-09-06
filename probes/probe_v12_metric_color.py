"""Native metric-color-bound experiment over preserved v11 source evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.tiled_metric_color_segment import fit_tiled_metric_color_segment
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v11_endpoint_complexity import PRODUCERS as BASE_PRODUCERS
from probes.probe_v8_current_fit_residual import ARRAYS, run_case as render_case
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, replay_reference, verify_inputs


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS, 'cadence/foreground_cohort.py',
    'cadence/foreground_cohort_clustering.py',
    'probes/v12_frozen_inputs.py', 'eval/test_v12_frozen_inputs.py',
    'cadence/local_color_segment.py', 'eval/test_local_color_segment.py', 'eval/test_local_color_segment_oracle.py',
    'cadence/tiled_color_segment.py', 'eval/test_tiled_color_segment.py',
    'cadence/metric_color_segment.py', 'eval/test_metric_color_segment.py',
    'cadence/tiled_metric_color_segment.py', 'eval/test_tiled_metric_color_segment.py', 'probes/probe_v12_metric_color.py')))


def freeze_case(reference, out):
    inputs = import_reference(reference)
    replayed = replay_reference(inputs)
    out.mkdir()
    print(json.dumps(dict(stage='original_all_arrays_replayed', case=out.name)), flush=True)
    drawings, reports, files = {}, {}, {}
    for identity, original in replayed.items():
        def progress(row):
            if row['tiles'] % 8 == 0:
                print(json.dumps(dict(stage='source_only_local_profiles', case=out.name, identity=identity, **row)), flush=True)
        result = fit_tiled_metric_color_segment(original, progress=progress)
        drawing = result.drawing
        for key in ('supported', 'observation_count', 'information_ratio'):
            if not np.array_equal(getattr(drawing, key), getattr(original.drawing, key)):
                raise ValueError('local palette proposal changed original measured support')
        exact = all(np.array_equal(getattr(drawing, key), getattr(original.drawing, key)) for key in ARRAYS)
        path = out/(identity+'.npz')
        np.savez_compressed(path, **{key: getattr(drawing, key) for key in ARRAYS})
        files[identity] = dict(path=path.name, sha256=_hash_file(path))
        path = out/('diagnostics-'+identity+'.npz')
        np.savez_compressed(path, state=result.state, **{key: value for key, value in result.diagnostics.items()
            if key != 'state' and isinstance(value, np.ndarray)})
        files['diagnostics-'+identity] = dict(path=path.name, sha256=_hash_file(path))
        summary = result.report.get('tiled_local_color_segment', dict(accepted_pixels=0, changed_pixels=0, zero_noise_bypass=True))
        reports[identity] = dict(report=result.report, drawing=drawing.report,
            original_best_arrays_exact=exact, accepted_pixels=summary['accepted_pixels'], changed_pixels=summary['changed_pixels'])
        drawings[identity] = drawing
        print(json.dumps(dict(stage='candidate_frozen', case=out.name, identity=identity,
            accepted=summary['accepted_pixels'], changed=summary['changed_pixels'], exact_reference=exact)), flush=True)
    frozen = dict(status='frozen_before_any_target_scoring', files=files, drawings=reports,
        imported_files=inputs.imported_files, source_hashes=inputs.original.seen,
        imported_conditioned_directory=str(inputs.conditioned_directory),
        imported_reference_directory=str(inputs.reference_directory), supplied_context=inputs.supplied_context,
        conditioned_replay_all_arrays_exact=True, all49_fit_inputs=True, heldout_source_ids=[],
        nuisance_predictions_unchanged=True, incoming_prior_preserved_on_abstention=True,
        output_grain='original observed residual hold, not predicted nuisance replacement',
        local_palette_membership_is_assumed=True, artifact_free_claimed=False)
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
        binding = dict(directory=str(out/name), format='tiled-metric-color-segment',
            label='COVARIANCE-AWARE COLOR PROFILES + PRESERVED PRIOR', files=files,
            source_hashes=frozen['source_hashes'], fitting_source_ids=list(range(49)),
            residual_source_ids=list(range(49)), heldout_source_ids=[], outside_known=True,
            original_fitted_arrays_unchanged=False, supplied_context=frozen['supplied_context'])
        report = render_case(case, drawings, binding, out/name/'review', video=video)
        reports[name] = dict(evaluation=report['evaluation']['summaries'],
            signal_leakage=report['evaluation']['signal_leakage'], totals=report['totals'],
            accepted_pixels=sum(v['accepted_pixels'] for v in frozen['drawings'].values()),
            changed_pixels=sum(v['changed_pixels'] for v in frozen['drawings'].values()))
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
