"""Freeze a source-only conservative subset of an already frozen color fit."""
from copy import deepcopy
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.endpoint_preserving_color import constrain_color_updates
from cadence.inverse_drawing import _readonly
from probes.audit_v12_candidate import verify_pair
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v12_metric_color import PRODUCERS as BASE_PRODUCERS
from probes.probe_v8_current_fit_residual import ARRAYS, run_case as render_case
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, verify_inputs


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS,
    'probes/audit_v12_candidate.py', 'probes/audit_v11_complexity.py',
    'probes/audit_v11_complexity_materials.py', 'probes/audit_v11_conditioned_grain.py',
    'probes/audit_occupancy_graph.py',
    'cadence/endpoint_preserving_color.py', 'eval/test_endpoint_preserving_color.py',
    'probes/probe_v12_endpoint_preserving_color.py', 'eval/test_v12_endpoint_preserving_probe.py')))


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def incoming_state(drawing, archived, proposal_diagnostics, parent_report):
    if 'state' in archived:
        return archived['state']
    if (archived or parent_report.get('active') is not False
            or 'color_segment_accepted' in proposal_diagnostics):
        raise ValueError('missing reference state requires an explicit unmodified zero-noise bypass')
    # The zero-noise conditioned fit keeps its independent state outside the
    # intentionally empty diagnostics archive. This is not inferred opacity.
    expected = np.where(drawing['supported'], 2, -1).astype(np.int8)
    if not np.array_equal(expected, proposal_diagnostics.get('state')):
        raise ValueError('zero-noise independent reference state was not preserved')
    return expected


def freeze_case(parent, reference, out, metadata, old_metadata, checked):
    inputs = import_reference(reference)
    out.mkdir()
    drawings, reports, files = {}, {}, {}
    for identity in ('a', 'b'):
        incoming = arrays(reference/old_metadata['files'][identity]['path'])
        old_diagnostics = arrays(reference/old_metadata['files']['diagnostics-'+identity]['path'])
        proposal = arrays(parent/metadata['files'][identity]['path'])
        diagnostics = arrays(parent/metadata['files']['diagnostics-'+identity]['path'])
        parent_report = metadata['drawings'][identity]['report']
        state = incoming_state(incoming, old_diagnostics, diagnostics, parent_report)
        summary = parent_report.get('tiled_local_color_segment', {})
        result, diagnostics, summary = constrain_color_updates(incoming, state, proposal, diagnostics, summary)
        report = deepcopy(parent_report)
        report['tiled_local_color_segment'] = summary
        drawing_report = deepcopy(metadata['drawings'][identity]['drawing'])
        drawing_report['tiled_local_color_segment'] = deepcopy(summary)
        drawing = replace(inputs.baseline[identity], report=drawing_report,
            **{key: _readonly(result[key]) for key in ARRAYS})
        path = out/(identity+'.npz')
        np.savez_compressed(path, **{key: getattr(drawing, key) for key in ARRAYS})
        files[identity] = dict(path=path.name, sha256=_hash_file(path))
        path = out/('diagnostics-'+identity+'.npz')
        np.savez_compressed(path, **diagnostics)
        files['diagnostics-'+identity] = dict(path=path.name, sha256=_hash_file(path))
        exact = all(np.array_equal(result[key], incoming[key]) for key in ARRAYS)
        reports[identity] = dict(report=report, drawing=drawing_report,
            original_best_arrays_exact=exact, accepted_pixels=summary['accepted_pixels'],
            changed_pixels=summary['changed_pixels'])
        drawings[identity] = drawing
        print(json.dumps(dict(stage='derived_source_only_candidate_frozen', case=out.name,
            identity=identity, accepted=summary['accepted_pixels'], changed=summary['changed_pixels'],
            exact_reference=exact)), flush=True)
    imports = dict(checked, **inputs.imported_files)
    frozen = dict(status='frozen_before_any_target_scoring', files=files, drawings=reports,
        imported_files=imports, source_hashes=metadata['source_hashes'],
        imported_conditioned_directory=str(inputs.conditioned_directory),
        imported_reference_directory=str(reference), imported_color_directory=str(parent),
        supplied_context=metadata['supplied_context'], all49_fit_inputs=True, heldout_source_ids=[],
        nuisance_predictions_unchanged=True, source_statistics_recomputed=False,
        incoming_prior_preserved_on_abstention=True,
        output_grain='unchanged original observed residual hold',
        rule='preserve exact incoming alpha endpoint and its P/state when inside accepted closed union alpha interval',
        local_palette_membership_is_assumed=True, artifact_free_claimed=False,
        policy_declared_before_parent_findings_seen=True,
        motivation='tiny opaque leaks in completed axis-box color trial; no metric trial quality scores used')
    write_json(out/'fit-frozen.json', frozen)
    verify_inputs(inputs)
    return inputs.case, drawings, frozen, _hash_file(out/'fit-frozen.json')


def run(out, parent, reference, video=False):
    out, parent, reference = (Path(value).resolve() for value in (out, parent, reference))
    metadata, old_metadata, checked = verify_pair(parent, reference)
    for directory in (parent, reference):
        checked[str(directory/'all-fits-frozen.json')] = _hash_file(directory/'all-fits-frozen.json')
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        producers[name] = hashlib.sha256(content).hexdigest()
    candidates = {name: freeze_case(parent/name, reference/name, out/name,
        metadata[name], old_metadata[name], checked) for name in ('clean', 'grain')}
    write_json(out/'all-fits-frozen.json', dict(producers=producers,
        cases={name: dict(fit_sha256=value[3]) for name, value in candidates.items()},
        all_candidates_fixed_before_any_oracle_scoring=True))
    print(json.dumps(dict(stage='all_derived_candidates_frozen_before_scoring')), flush=True)
    reports = {}
    for name, (case, drawings, frozen, digest) in candidates.items():
        files = {str(out/name/'fit-frozen.json'): digest, **frozen['imported_files'],
            **{str(out/name/item['path']): item['sha256'] for item in frozen['files'].values()}}
        binding = dict(directory=str(out/name), format='endpoint-preserving-metric-color',
            label='ENDPOINT-PRESERVING COLOR PROFILES', files=files,
            source_hashes=frozen['source_hashes'], fitting_source_ids=list(range(49)),
            residual_source_ids=list(range(49)), heldout_source_ids=[], outside_known=True,
            original_fitted_arrays_unchanged=False, supplied_context=frozen['supplied_context'])
        result = render_case(case, drawings, binding, out/name/'review', video=video)
        reports[name] = dict(evaluation=result['evaluation']['summaries'],
            signal_leakage=result['evaluation']['signal_leakage'], totals=result['totals'],
            accepted_pixels=sum(row['accepted_pixels'] for row in frozen['drawings'].values()),
            changed_pixels=sum(row['changed_pixels'] for row in frozen['drawings'].values()))
        for path, expected in files.items():
            if _hash_file(path) != expected:
                raise ValueError('derived candidate or imported source evidence changed')
        print(json.dumps(dict(case=name, **reports[name])), flush=True)
    if any(_hash_file(ROOT/name) != expected for name, expected in producers.items()):
        raise ValueError('producer changed during derived experiment')
    write_json(out/'report.json', dict(status='complete', cases=reports, producers=producers,
        all_candidates_fixed_before_oracle=True, automatic_decomposition=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--parent', type=Path, default=ROOT/'work/decomposition-v12/metric-color-review')
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    run(args.out, args.parent, args.reference, args.video)
