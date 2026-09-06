"""Source-only replay of accepted color proposals, independent of fit statistics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.integer_drawing import _translation
from probes.audit_v12_candidate import verify_pair
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, verify_inputs


def source_costs(packets, accepted, candidate, independent, precision):
    """Replay only selected canonical texels directly from original RGB packets."""
    yy, xx = np.nonzero(accepted)
    costs = {name: np.zeros(len(xx)) for name in ('candidate', 'independent')}
    energy, count = np.zeros(len(xx)), np.zeros(len(xx), np.int64)
    for packet in packets:
        observation = packet.original
        dx, dy = _translation(observation.local_to_screen)
        sx, sy = xx+dx, yy+dy
        height, width = observation.image.shape[:2]
        inside = np.flatnonzero((sx >= 0) & (sx < width) & (sy >= 0) & (sy < height))
        at = inside[observation.unoccluded[sy[inside], sx[inside]]]
        screen, local = (sy[at], sx[at]), (yy[at], xx[at])
        below = observation.background[screen].astype(float)
        corrected = observation.image[screen].astype(float)-packet.mean[screen].astype(float)
        for name, drawing in (('candidate', candidate), ('independent', independent)):
            predicted = drawing['premultiplied'][local].astype(float)+(1-drawing['alpha'][local].astype(float))[:, None]*below
            residual = predicted-corrected
            costs[name][at] += np.einsum('ni,ij,nj->n', residual, precision, residual)
        energy[at] += packet.noise_energy[screen]
        count[at] += 1
    return dict(costs=costs, energy=energy, count=count)


def check_caps(evidence, accepted, drawing, diagnostics, factor):
    cost, baseline = evidence['costs']['candidate'], evidence['costs']['independent']
    cap = diagnostics['color_segment_source_ceiling'][accepted]
    archived = diagnostics['color_segment_emitted_source_cost'][accepted]
    # Direct residual sums and centered quadratic evaluation have different
    # roundoff. This is a numerical comparison tolerance, not another fit budget.
    tolerance = 2e-6+2e-8*np.maximum.reduce([cost, baseline, cap])
    if not (np.isfinite(cap).all() and np.isfinite(archived).all()):
        raise ValueError('accepted proposals need finite archived costs and caps')
    if not np.array_equal(evidence['count'], drawing['observation_count'][accepted]):
        raise ValueError('accepted source view count differs from original visibility')
    if np.any(np.abs(cost-archived) > tolerance):
        raise ValueError('archived accepted cost differs from direct original RGB replay')
    if np.any(cost > cap+tolerance):
        raise ValueError('accepted proposal exceeds original source cap')
    expected = baseline+factor*evidence['energy']
    if np.any(np.abs(cap-expected) > tolerance):
        raise ValueError('archived source cap differs from original baseline and noise allowance')
    return dict(accepted_pixels=int(accepted.sum()),
        maximum_cost_replay_discrepancy=float(np.max(np.abs(cost-archived), initial=0)),
        maximum_cap_replay_discrepancy=float(np.max(np.abs(cap-expected), initial=0)),
        minimum_source_cap_margin=float(np.min(cap-cost)) if len(cost) else None,
        source_cap_violations=0, original_view_counts_exact=True,
        numerical_tolerance='2e-6 + 2e-8 * max(candidate cost, independent cost, cap)',
        source_cap_scope='original corrected-source weighted SSE; not novel-background accuracy')


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def run(directory, baseline, out):
    if out.exists():
        raise ValueError('fresh audit report required')
    metadata, previous, files = verify_pair(directory, baseline)
    reports = {}
    for name in ('clean', 'grain'):
        inputs = import_reference(baseline/name)
        case_reports = {}
        for identity in ('a', 'b'):
            fit = metadata[name]
            candidate = load_arrays(directory/name/fit['files'][identity]['path'])
            diagnostics = load_arrays(directory/name/fit['files']['diagnostics-'+identity]['path'])
            reference = load_arrays(baseline/name/previous[name]['files'][identity]['path'])
            independent = load_arrays(inputs.conditioned_directory/('independent-'+identity+'.npz'))
            accepted = diagnostics.get('color_segment_accepted', np.zeros(candidate['alpha'].shape, bool))
            for key in ('alpha', 'premultiplied'):
                if not np.array_equal(candidate[key][~accepted], reference[key][~accepted]):
                    raise ValueError('unaccepted proposal changed preserved reference')
            for key in ('supported', 'observation_count', 'information_ratio'):
                if not np.array_equal(candidate[key], reference[key]):
                    raise ValueError('candidate changed original support metadata')
            if not accepted.any():
                case_reports[identity] = dict(accepted_pixels=0, all_arrays_exact_to_reference=True)
                continue
            if np.any(diagnostics['state'][accepted] != 3):
                raise ValueError('accepted profile state is not archived distinctly')
            summary = fit['drawings'][identity]['report']['tiled_local_color_segment']
            packets = (inputs.temporal.predict(observation) for observation in inputs.original(identity))
            evidence = source_costs(packets, accepted, candidate, independent, inputs.temporal.precision)
            case_reports[identity] = check_caps(evidence, accepted, candidate, diagnostics, summary['config']['allowance_factor'])
        verify_inputs(inputs)
        files.update(inputs.imported_files)
        reports[name] = case_reports
    for path, expected in files.items():
        if _hash_file(path) != expected:
            raise ValueError('bound source or candidate changed during cap audit')
    report = dict(status='complete', cases=reports, target_artwork_access=False,
        all_abstentions_exact_to_reference=True, verified_files=files,
        auditor_sha256=_hash_file(__file__))
    write_json(out, report)
    print(json.dumps(dict(status=report['status'], cases=reports)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.run.resolve(), args.baseline.resolve(), args.out.resolve())
