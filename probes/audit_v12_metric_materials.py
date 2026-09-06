"""Post-freeze accepted-material audit; no fitting or oracle-based selection."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_complexity import arrays, fixture, FIELDS
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.audit_v12_candidate import verify_pair


RADIUS_NAMES = ('donor_metric_radius', 'donor_box_metric_radius', 'donor_selected_metric_radius')


def statistics(values):
    values = np.asarray(values, float).ravel()
    if not len(values):
        return dict(count=0, mean=None, quantiles=None, maximum=None)
    if not np.isfinite(values).all():
        raise ValueError('finite accepted values required')
    return dict(count=len(values), mean=float(values.mean()), maximum=float(values.max()),
        quantiles={str(q): float(np.quantile(values, q)) for q in (0, .5, .9, .95, .99, 1)})


def summarize(mask, alpha, previous_alpha, truth_alpha, p, previous_p, truth_p, intervals, thin):
    selected = np.asarray(mask, bool)
    current, previous, actual = alpha[selected], previous_alpha[selected], truth_alpha[selected]
    inside = (intervals[..., 0][selected] <= actual) & (actual <= intervals[..., 1][selected])
    return dict(accepted_texels=int(selected.sum()), alpha_changed=int(np.count_nonzero(current != previous)),
        premultiplied_changed=int(np.count_nonzero(np.any(p[selected] != previous_p[selected], axis=-1))),
        absolute_alpha_step=statistics(abs(current-previous)),
        current_absolute_alpha_error=statistics(abs(current-actual)),
        previous_absolute_alpha_error=statistics(abs(previous-actual)),
        alpha_error_improved=int(np.count_nonzero(abs(current-actual) < abs(previous-actual))),
        alpha_error_worsened=int(np.count_nonzero(abs(current-actual) > abs(previous-actual))),
        maximum_channel_premultiplied_step=statistics(np.max(abs(p[selected]-previous_p[selected]), axis=-1)),
        current_maximum_channel_premultiplied_error=statistics(np.max(abs(p[selected]-truth_p[selected]), axis=-1)),
        previous_maximum_channel_premultiplied_error=statistics(np.max(abs(previous_p[selected]-truth_p[selected]), axis=-1)),
        archived_union_width=statistics(np.ptp(intervals[selected], axis=-1)),
        truth_alpha_inside_prior_conditional_union=int(inside.sum()),
        truth_alpha_inside_prior_conditional_union_fraction=float(inside.mean()) if len(inside) else None,
        marked_thin_texels=int(np.count_nonzero(selected & thin)),
        current_zero_alpha=int(np.count_nonzero(current == 0)),
        current_unit_alpha=int(np.count_nonzero(current == 1)))


def audit_drawing(current, previous, diagnostics, summary, truth_alpha, truth_p, thin):
    shape = current['alpha'].shape
    accepted = diagnostics.get('color_segment_accepted', np.zeros(shape, bool))
    if accepted.dtype != bool or accepted.shape != shape:
        raise ValueError('full canonical accepted domain required')
    if not np.array_equal(accepted, diagnostics['state'] == 3):
        raise ValueError('accepted domain must exactly equal archived state3')
    for field in ('supported', 'observation_count', 'information_ratio'):
        if not np.array_equal(current[field], previous[field]):
            raise ValueError('original support/count/information changed')
    for field in ('alpha', 'premultiplied'):
        if not np.array_equal(current[field][~accepted], previous[field][~accepted]):
            raise ValueError('unaccepted texels differ from the frozen prior')
    if np.any(accepted & ~current['supported']):
        raise ValueError('accepted proposal promoted unsupported texels')
    if int(accepted.sum()) != summary.get('accepted_pixels', 0):
        raise ValueError('accepted report count differs from state array')
    if not accepted.any():
        return dict(accepted_texels=0, all_five_arrays_exact_to_previous=all(
            np.array_equal(current[field], previous[field]) for field in FIELDS)), {}
    alpha, old_alpha, truth_alpha = (np.asarray(value, float)
        for value in (current['alpha'], previous['alpha'], truth_alpha))
    p, old_p, truth_p = (np.asarray(value, float)
        for value in (current['premultiplied'], previous['premultiplied'], truth_p))
    intervals = diagnostics['color_segment_alpha_interval']
    if intervals.shape != (*shape, 2) or not np.isfinite(intervals[accepted]).all():
        raise ValueError('finite accepted union intervals required')
    by_material = {}
    for name, domain in (('transparent', truth_alpha == 0), ('opaque', truth_alpha == 1),
                         ('fractional', (truth_alpha > 0) & (truth_alpha < 1)), ('all', np.ones(shape, bool)),
                         ('marked_thin', thin & (truth_alpha > 0))):
        by_material[name] = summarize(accepted & domain, alpha, old_alpha, truth_alpha,
            p, old_p, truth_p, intervals, thin)
    opaque = accepted & (truth_alpha == 1)
    new_leak = opaque & (old_alpha == 1) & (alpha < 1)
    worse_leak = opaque & (alpha < old_alpha)
    transparent = accepted & (truth_alpha == 0)
    marked = accepted & thin & (truth_alpha > 0)
    risks = dict(newly_leaking_opaque=int(new_leak.sum()),
        newly_leaking_opaque_alpha_deficit=statistics(1-alpha[new_leak]),
        newly_leaking_opaque_worst_255_code_background_coefficient=statistics(255*(1-alpha[new_leak])),
        all_accepted_opaque_alpha_deficit=statistics(1-alpha[opaque]),
        worsened_opaque_leakage=int(worse_leak.sum()), recovered_full_opaque=int(np.count_nonzero(opaque & (old_alpha < 1) & (alpha == 1))),
        newly_erased_opaque=int(np.count_nonzero(opaque & (old_alpha > 0) & (alpha == 0))),
        newly_painted_transparent=int(np.count_nonzero(transparent & (old_alpha == 0) & (alpha > 0))),
        marked_thin_changed=int(np.count_nonzero(marked & ((alpha != old_alpha) | np.any(p != old_p, axis=-1)))),
        marked_thin_newly_erased=int(np.count_nonzero(marked & (old_alpha > 0) & (alpha == 0))),
        marked_thin_newly_leaking_opaque=int(np.count_nonzero(marked & new_leak)))
    ids = np.flatnonzero(accepted)
    records = {row['index']: row for row in summary['accepted']}
    if len(records) != len(summary['accepted']) or set(records) != set(ids):
        raise ValueError('accepted records do not bijectively cover accepted canonical texels')
    donors = np.asarray([records[int(index)]['donors'] for index in ids], np.int64)
    if (donors.shape != (len(ids), 2) or (donors < 0).any() or (donors >= alpha.size).any()
            or (donors == ids[:, None]).any()):
        raise ValueError('valid canonical donor endpoint indices required')
    for key in RADIUS_NAMES:
        if diagnostics[key].shape != shape:
            raise ValueError('full canonical donor radii required')
    if not diagnostics['color_segment_donor'].ravel()[donors].all():
        raise ValueError('accepted endpoint is not an archived source-derived donor')
    endpoint_radii = {key: diagnostics[key].ravel()[donors] for key in RADIUS_NAMES}
    metric, box, selected = (endpoint_radii[key] for key in RADIUS_NAMES)
    if not all(np.isfinite(value).all() for value in (metric, box, selected)):
        raise ValueError('accepted donor endpoint radii must be finite')
    np.testing.assert_array_equal(selected, np.minimum(metric, box))
    expected_norm = np.sqrt(current['observation_count'].ravel()[ids])*selected.max(axis=1)
    stored_norm = np.asarray([records[int(index)]['donor_uncertainty_norm'] for index in ids])
    np.testing.assert_allclose(stored_norm, expected_norm, atol=1e-12, rtol=1e-12)
    record_intervals = np.asarray([records[int(index)]['alpha_interval'] for index in ids])
    np.testing.assert_array_equal(record_intervals, intervals.reshape(-1, 2)[ids])
    if (np.ptp(record_intervals, axis=-1) > summary['config']['maximum_alpha_width']).any():
        raise ValueError('accepted union exceeds frozen alpha-width threshold')
    unique_donors = np.unique(donors)
    endpoint_summary = dict(unique_donor_texels=len(unique_donors), endpoint_usages=int(donors.size),
        metric_tighter_usages=int(np.count_nonzero(metric < box)),
        metric_radius=statistics(metric), box_radius=statistics(box), selected_radius=statistics(selected),
        box_over_selected_nonzero=statistics(box[selected > 0]/selected[selected > 0]),
        zero_selected_radius_usages=int(np.count_nonzero(selected == 0)),
        recipient_uncertainty_norm=statistics(stored_norm),
        unique_donor_metric_radius=statistics(diagnostics['donor_metric_radius'].ravel()[unique_donors]),
        unique_donor_box_radius=statistics(diagnostics['donor_box_metric_radius'].ravel()[unique_donors]))
    archive = dict(canonical_indices=ids, alpha=alpha.ravel()[ids], previous_alpha=old_alpha.ravel()[ids],
        truth_alpha=truth_alpha.ravel()[ids], premultiplied=p.reshape(-1, 3)[ids],
        previous_premultiplied=old_p.reshape(-1, 3)[ids], truth_premultiplied=truth_p.reshape(-1, 3)[ids],
        marked_thin=thin.ravel()[ids], alpha_interval=record_intervals, donors=donors,
        donor_uncertainty_norm=stored_norm, **endpoint_radii)
    return dict(accepted_texels=len(ids), by_truth_material=by_material, risks=risks,
        actual_donor_bounds=endpoint_summary, abstentions_exact_to_previous=True,
        support_count_information_unchanged=True, all_recorded_donor_norms_reproduced=True), archive


def run(directory, baseline, out):
    directory, baseline, out = (Path(path).resolve() for path in (directory, baseline, out))
    if out.exists():
        raise ValueError('fresh audit output required')
    # This precedes fixture construction and every access to supplied truth.
    metadata, previous_metadata, checked = verify_pair(directory, baseline)
    checked[str(directory/'all-fits-frozen.json')] = sha(directory/'all-fits-frozen.json')
    checked[str(baseline/'all-fits-frozen.json')] = sha(baseline/'all-fits-frozen.json')
    out.mkdir(parents=True)
    reports = {}
    for name in ('clean', 'grain'):
        fit, old_fit = metadata[name], previous_metadata[name]
        current, previous = arrays(directory/name, fit, ''), arrays(baseline/name, old_fit, '')
        context_path = Path(fit['imported_conditioned_directory'])/'fit-frozen.json'
        expected = fit['imported_files'].get(str(context_path.resolve()))
        if expected is None or sha(context_path) != expected:
            raise ValueError('context metadata lacks its original frozen binding')
        context = read(context_path)
        if context['source_hashes'] != fit['source_hashes']:
            raise ValueError('candidate and fixture context original source identities differ')
        checked[str(context_path)] = expected
        case = fixture(context)
        reports[name] = {}
        for identity in ('a', 'b'):
            diagnostic_path = directory/name/fit['files']['diagnostics-'+identity]['path']
            with np.load(diagnostic_path, allow_pickle=False) as archive:
                diagnostics = {key: archive[key] for key in archive.files}
            summary = fit['drawings'][identity]['report'].get('tiled_local_color_segment', {})
            report, values = audit_drawing(current[identity], previous[identity], diagnostics, summary,
                case.truth.alpha[identity], case.truth.premultiplied[identity], case.truth.thin_appendage[identity])
            if values:
                path = out/(name+'-'+identity+'-accepted.npz')
                np.savez_compressed(path, **values)
                report['accepted_archive'] = dict(path=path.name, sha256=sha(path))
            reports[name][identity] = report
        print(json.dumps(dict(case=name, accepted={identity: value['accepted_texels']
            for identity, value in reports[name].items()})), flush=True)
    for path, expected in checked.items():
        if sha(path) != expected:
            raise ValueError('frozen candidate or evidence changed during material audit')
    producer = out/'producers'
    producer.mkdir()
    (producer/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(out/'report.json', dict(status='complete', cases=reports, verified_files=checked,
        auditor_sha256=sha(__file__), candidate=str(directory), baseline=str(baseline),
        both_cases_frozen_before_truth_access=True, fitting_or_selection_performed=False,
        source_frames_or_output_frames_rendered=False,
        scope='accepted canonical texels only; unique canonical support, not output-time-weighted video pixels',
        material_definition='supplied truth alpha exactly zero, exactly one, or strictly between',
        thin_definition='fixture-marked one-pixel appendage only, not all thin artwork',
        interval_interpretation='inclusion in the archived finite-palette prior-conditional union; not a statistical confidence interval or complete-color-model guarantee',
        leakage_interpretation='1-alpha is under-layer mixing; 255*(1-alpha) is a worst unit-range background coefficient, not measured rendered error'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v12/metric-color-review')
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.baseline, args.out)
