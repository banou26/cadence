"""Source-only relaxed chroma diagnostic along observed canonical paths."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.integer_drawing import _translation
from probes.audit_v11_complexity import arrays
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.audit_v12_candidate import verify_pair
from probes.audit_v12_metric_materials import statistics
from probes.v12_frozen_inputs import import_reference, verify_inputs


def projected_statistics(background, difference, observed, axis, supported):
    """Unconstrained scalar alpha profile in the fixed orthogonal RGB plane.

The conservative excitation guard is 64*eps64*sum(||B||^2), with a unit lower
scale. It guards floating covariance/projection arithmetic, not independent
noise, uncertain calibration axes, quantization or model error. No clipping of
source samples or the relaxed alpha estimate is performed.
"""
    b, d, mask = np.asarray(background, float), np.asarray(difference, float), np.asarray(observed)
    axis, supported = np.asarray(axis, float), np.asarray(supported)
    if (b.ndim != 3 or b.shape[-1] != 3 or d.shape != b.shape or mask.shape != b.shape[:2]
            or mask.dtype != bool or supported.shape != b.shape[1:2] or supported.dtype != bool
            or axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(axis@axis, 1)
            or not np.isfinite(b[mask]).all() or not np.isfinite(d[mask]).all()):
        raise ValueError('compatible observed B/D paths, unit RGB axis and measured support required')
    projector = np.eye(3)-np.outer(axis, axis)
    count = mask.sum(axis=0)
    bc = np.where(mask[..., None], b, 0)@projector
    dc = np.where(mask[..., None], d, 0)@projector
    mean_b = np.divide(bc.sum(axis=0), count[:, None], out=np.zeros(b.shape[1:]), where=count[:, None] > 0)
    mean_d = np.divide(dc.sum(axis=0), count[:, None], out=np.zeros(b.shape[1:]), where=count[:, None] > 0)
    cb = np.where(mask[..., None], bc-mean_b, 0)
    cd = np.where(mask[..., None], dc-mean_d, 0)
    vb, vd = np.sum(cb*cb, axis=(0, 2)), np.sum(cd*cd, axis=(0, 2))
    covariance = np.sum(cb*cd, axis=(0, 2))
    magnitude = np.sum(np.where(mask[..., None], b, 0)**2, axis=(0, 2))
    roundoff = 64*np.finfo(np.float64).eps*np.maximum(magnitude, 1)
    eligible = supported & (count >= 2) & (vb > roundoff)
    alpha = np.divide(-covariance, vb, out=np.full(count.shape, np.nan), where=eligible)
    residual = np.where(mask[..., None], cd+np.where(eligible, alpha, 0)[None, :, None]*cb, 0)
    residual_energy = np.sum(residual*residual, axis=(0, 2))
    rms = np.sqrt(np.divide(residual_energy, 2*count, out=np.full(count.shape, np.nan), where=count > 0))
    return dict(count=count, supported=supported.copy(), projector=projector,
        mean_chroma_background=mean_b, mean_chroma_difference=mean_d, variance_chroma_background=vb,
        variance_chroma_difference=vd, covariance_chroma=covariance, roundoff_excitation_floor=roundoff,
        eligible=eligible, relaxed_alpha=alpha, fitted_chroma_residual_energy=residual_energy,
        fitted_chroma_residual_rms_per_projected_dimension=rms)


def select_coordinates(error_rows, drawings, controls=512):
    selected, roles = set(), Counter()
    outside = Counter()
    for row in error_rows:
        identity = row['drawing_id']
        height, width = drawings[identity]['alpha'].shape
        for role, key in (('query', 'query_local_xy'), ('held_donor', 'donor_local_xy')):
            x, y = map(int, row[key])
            if not (0 <= x < width and 0 <= y < height):
                outside[role] += 1
                continue
            point = (identity, y, x)
            selected.add(point)
            roles[point, role] += 1
    pool = [(identity, int(index)//drawing['alpha'].shape[1], int(index)%drawing['alpha'].shape[1])
        for identity, drawing in sorted(drawings.items()) for index in np.flatnonzero(drawing['supported'])]
    control_indices = np.linspace(0, len(pool)-1, min(controls, len(pool)), dtype=int)
    fixed = {pool[index] for index in control_indices}
    selected.update(fixed)
    rows = [dict(drawing_id=identity, local_xy=[x, y], query_error_occurrences=roles[(identity, y, x), 'query'],
        held_error_occurrences=roles[(identity, y, x), 'held_donor'], fixed_control=(identity, y, x) in fixed)
        for identity, y, x in sorted(selected)]
    return rows, dict(error_output_pixel_instances=len(error_rows),
        error_query_outside_canvas=outside['query'], error_donor_outside_canvas=outside['held_donor'],
        fixed_controls=len(fixed), unique_selected_canonical_texels=len(rows),
        control_rule='512 equally spaced indices in drawing-ID/row-major supported canonical order; no oracle stratification')


def score_group(mask, values, truth, previous, multiplicity=None):
    active = mask & values['eligible']
    alpha = values['relaxed_alpha']
    result = dict(selected_texels=int(mask.sum()), eligible_texels=int(active.sum()),
        eligible_fraction=float(active.sum()/mask.sum()) if mask.any() else None,
        relaxed_outside_physical_range=int(np.count_nonzero(active & ((alpha < 0) | (alpha > 1)))),
        relaxed_absolute_alpha_error=statistics(abs(alpha[active]-truth[active])),
        current_absolute_alpha_error=statistics(abs(previous[active]-truth[active])),
        improved=int(np.count_nonzero(active & (abs(alpha-truth) < abs(previous-truth)))),
        worsened=int(np.count_nonzero(active & (abs(alpha-truth) > abs(previous-truth)))),
        relaxed_error_above_001=int(np.count_nonzero(active & (abs(alpha-truth) > .01))),
        rms_chroma_background_excitation=statistics(np.sqrt(values['variance_chroma_background'][active]/values['count'][active])),
        chroma_residual_rms=statistics(values['fitted_chroma_residual_rms_per_projected_dimension'][active]))
    if multiplicity is not None:
        result['represented_error_pixel_instances'] = int(multiplicity[mask].sum())
        result['eligible_error_pixel_instances'] = int(multiplicity[active].sum())
    return result


def run(directory, baseline, error_audit, out):
    directory, baseline, error_audit, out = (Path(path).resolve() for path in (directory, baseline, error_audit, out))
    if out.exists():
        raise ValueError('fresh output directory required')
    metadata, _, checked = verify_pair(directory, baseline)
    errors = read(error_audit)
    if (errors['status'] != 'complete' or errors['run_freeze_sha256'] != sha(directory/'all-fits-frozen.json')):
        raise ValueError('completed error audit of this exact frozen candidate required')
    checked[str(error_audit)] = sha(error_audit)
    current = arrays(directory/'grain', metadata['grain'], '')
    rows, selection = select_coordinates(errors['cases']['grain']['error_pixels'], current)
    if selection['error_output_pixel_instances'] != errors['cases']['grain']['totals']['current_bad']:
        raise ValueError('error coordinate denominator differs from completed audit')
    inputs = import_reference(baseline/'grain')
    if inputs.binding['source_hashes'] != {int(k): v for k, v in metadata['grain']['source_hashes'].items()}:
        raise ValueError('source path replay is not bound to candidate original inputs')
    calibration_covariance = np.asarray(inputs.calibration.bgr_covariance)
    eigenvalues, eigenvectors = np.linalg.eigh(calibration_covariance)
    axis = eigenvectors[:, -1]
    if axis[0] < 0:
        axis = -axis
    total, source_count = len(rows), len(inputs.case.source_ids)
    backgrounds = np.full((source_count, total, 3), np.nan)
    differences = np.full_like(backgrounds, np.nan)
    observed = np.zeros((source_count, total), bool)
    supported = np.asarray([current[row['drawing_id']]['supported'][row['local_xy'][1], row['local_xy'][0]] for row in rows])
    source_ids = []
    for t, observation in enumerate(inputs.original()):
        packet = inputs.temporal.predict(observation)
        dx, dy = _translation(observation.local_to_screen)
        selected = np.asarray([i for i, row in enumerate(rows) if row['drawing_id'] == observation.drawing_id], int)
        xy = np.asarray([rows[i]['local_xy'] for i in selected])+[dx, dy]
        height, width = observation.image.shape[:2]
        visible = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        in_view = np.flatnonzero(visible)
        visible[in_view] &= observation.unoccluded[xy[in_view, 1], xy[in_view, 0]]
        at, screen = selected[visible], xy[visible]
        b = observation.background[screen[:, 1], screen[:, 0]].astype(float)
        d = observation.image[screen[:, 1], screen[:, 0]].astype(float)-b-packet.mean[screen[:, 1], screen[:, 0]].astype(float)
        backgrounds[t, at], differences[t, at], observed[t, at] = b, d, True
        source_ids.append(observation.source_id)
    values = projected_statistics(backgrounds, differences, observed, axis, supported)
    expected_count = np.asarray([current[row['drawing_id']]['observation_count'][row['local_xy'][1], row['local_xy'][0]] for row in rows])
    np.testing.assert_array_equal(values['count'], expected_count)
    verify_inputs(inputs)
    checked.update(inputs.imported_files)
    out.mkdir(parents=True)
    np.savez_compressed(out/'source-diagnostic.npz', **values)
    write(out/'coordinates.json', rows)
    freeze = dict(status='diagnostic_frozen_before_alpha_truth_comparison',
        selected_coordinate_sha256=sha(out/'coordinates.json'), diagnostic_sha256=sha(out/'source-diagnostic.npz'),
        producer_sha256=sha(__file__), source_ids=source_ids, all49_original_source_hashes=inputs.original.seen,
        original_calibration_covariance=calibration_covariance.tolist(), original_calibration_eigenvalues=eigenvalues.tolist(),
        fixed_leading_grain_axis=axis.tolist(), projector=values['projector'].tolist(), selection=selection,
        selected_by='already completed output-error coordinates plus fixed supported-coordinate controls',
        axis_chosen_from='original frozen training noise covariance only', floor_changed=False,
        alpha_constraint_applied=False, source_clipped=False, moving_path_covariance_assumed=False,
        independent_sample_count=None, verified_files=checked)
    write(out/'diagnostic-frozen.json', freeze)
    # No alpha truth is consumed until the source diagnostic and manifest exist.
    truth = np.asarray([inputs.case.truth.alpha[row['drawing_id']][row['local_xy'][1], row['local_xy'][0]] for row in rows])
    previous = np.asarray([current[row['drawing_id']]['alpha'][row['local_xy'][1], row['local_xy'][0]] for row in rows])
    query = np.asarray([row['query_error_occurrences'] for row in rows])
    donor = np.asarray([row['held_error_occurrences'] for row in rows])
    controls = np.asarray([row['fixed_control'] for row in rows])
    reports = dict(query_error_coordinates=score_group(query > 0, values, truth, previous, query),
        held_error_coordinates=score_group(donor > 0, values, truth, previous, donor),
        any_error_coordinates=score_group((query+donor) > 0, values, truth, previous),
        fixed_controls=score_group(controls, values, truth, previous))
    for material, domain in (('transparent', truth == 0), ('opaque', truth == 1), ('fractional', (truth > 0) & (truth < 1))):
        reports['error_'+material] = score_group(((query+donor) > 0) & domain, values, truth, previous)
    np.savez_compressed(out/'postfreeze-alpha-truth.npz', truth_alpha=truth, current_alpha=previous,
        query_error_occurrences=query, held_error_occurrences=donor, fixed_controls=controls)
    for path, expected in checked.items():
        if sha(path) != expected:
            raise ValueError('bound original evidence changed during diagnostic')
    write(out/'report.json', dict(status='complete', frozen_diagnostic_sha256=sha(out/'diagnostic-frozen.json'),
        selection=selection, groups=reports, postfreeze_truth_sha256=sha(out/'postfreeze-alpha-truth.npz'),
        limitations=['Error-selected coordinates are selection-biased and do not estimate scene-wide success.',
            'Positive excitation above arithmetic roundoff is not a noise-aware confidence certificate.',
            'Unmeasured independent chroma noise, compression, color shifts or a misestimated grain axis can bias this unconstrained profile.',
            'The original nuisance subtraction and supplied B, visibility and canonical registration must be correct.',
            'Temporal correlation along moving artwork is not whitened or assumed independent.',
            'This diagnostic does not recover foreground RGB, solve physical constraints or establish that lowering an isotropic floor is safe.']))
    print(json.dumps(dict(selection=selection, groups=reports), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--errors', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-audit/pixel-audit.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.baseline, args.errors, args.out)
