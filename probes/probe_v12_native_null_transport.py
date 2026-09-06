"""Source-only native matched-null coverage and corrected-path dependence audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.integer_drawing import _translation
from cadence.screen_grain_conditioning import conditional_operator
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v12_metric_color import PRODUCERS as BASE_PRODUCERS
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, verify_inputs


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS,
    'cadence/endpoint_noise_diagnostic.py', 'eval/test_endpoint_noise_diagnostic.py',
    'probes/probe_v12_moving_null_paths.py', 'eval/test_v12_moving_null_paths.py',
    'probes/probe_v12_native_null_transport.py', 'eval/test_v12_native_null_transport.py')))
SETTINGS = dict(grid_fractions=[[1, 4, 1, 3], [3, 4, 2, 3]], minimum_views=12,
    anchor_grid_step=8, spatial_footprint_radius=3, maximum_paths=512,
    target_paths_per_group=256, group_rule='alternating selected complete spatially disjoint paths')


def null_valid(points, source, local_shape):
    points = np.asarray(points)
    height, width = source['visible'].shape
    x, y = points[:, 0], points[:, 1]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    local = points-source['translation']
    covered = ((local[:, 0] >= 0) & (local[:, 0] < local_shape[1])
        & (local[:, 1] >= 0) & (local[:, 1] < local_shape[0]))
    valid = inside & ~covered
    at = np.flatnonzero(valid)
    valid[at] &= source['visible'][y[at], x[at]]
    return valid


def choose_disjoint_paths(paths, valid, screen_shape, *, radius=3, maximum=512):
    """Disjoint radius-r spatial footprints over ALL queried screen positions."""
    blocked = np.zeros(screen_shape, bool)
    chosen = []
    height, width = screen_shape
    for k in np.flatnonzero(valid):
        points = paths[k]
        if blocked[points[:, 1], points[:, 0]].any():
            continue
        chosen.append(int(k))
        # Blocking twice the footprint radius ensures two radius-r footprints
        # cannot overlap, including at different source times along their paths.
        for x, y in points:
            blocked[max(0, y-2*radius):min(height, y+2*radius+1),
                    max(0, x-2*radius):min(width, x+2*radius+1)] = True
        if len(chosen) >= maximum:
            break
    return np.asarray(chosen, np.int64)


def sequence_summary(values, precision, backgrounds):
    """Whole-path moments, not an IID likelihood or a confidence interval."""
    paths, times, _ = values.shape
    if not paths:
        return dict(paths=0, status='unobserved')
    gray = values.mean(axis=-1)
    mean_gray = gray.mean(axis=0)
    centered = gray-mean_gray
    covariance = centered.T@centered/paths
    per_time_energy = np.einsum('kti,ij,ktj->t', values, precision, values)/paths
    path_mean = values.mean(axis=1)
    gain = times*np.einsum('ki,ij,kj->k', path_mean, precision, path_mean)
    centered_b = backgrounds-backgrounds.mean(axis=0)
    vb = float(np.einsum('ti,ij,tj->', centered_b, precision, centered_b))
    projection = np.einsum('ti,ij,ktj->k', centered_b, precision, values)
    advantages = gain-vb-2*projection
    distribution = lambda x: dict(mean=float(np.mean(x)), minimum=float(np.min(x)), maximum=float(np.max(x)))
    return dict(status='observed_complete_sequences', paths=paths,
        gray_mean=mean_gray.tolist(), gray_covariance=covariance.tolist(),
        gray_definition='arithmetic BGR mean in code units',
        per_time_weighted_second_moment=per_time_energy.tolist(),
        summed_marginal_energy=float(per_time_energy.sum()),
        full_path_fitted_mean_gain=distribution(gain),
        zero_cross_time_second_moment_surrogate_gain=float(per_time_energy.sum()/times),
        transparent_null_opaque_advantage=distribution(advantages),
        background_excitation=vb, independent_path_count=None,
        gaussian_or_probability_bound=False, opacity_decision=None)


def prepare_probe(identity, point, sources, inputs):
    x, y = point
    baseline = inputs.baseline[identity]
    record = dict(identity=identity, canonical_xy=[x, y], original_support=bool(baseline.supported[y, x]),
        original_view_count=int(baseline.observation_count[y, x]))
    if not baseline.supported[y, x] or baseline.observation_count[y, x] < SETTINGS['minimum_views']:
        return None, dict(record, status='insufficient_original_support')
    selected, centers, backgrounds, rows, energy = [], [], [], [], []
    all_ids = list(inputs.temporal.report['source_ids'])
    indices = {source_id: i for i, source_id in enumerate(all_ids)}
    patterns = {int(row['pattern_id']): row for row in inputs.temporal.report['patterns']}
    ridge = inputs.temporal.report['config']['ridge_sigma']
    for source_id, source in sources.items():
        if source['identity'] != identity:
            continue
        center = np.array(point)+source['translation']
        sh, sw = source['visible'].shape
        if not (0 <= center[0] < sw and 0 <= center[1] < sh) or not source['visible'][center[1], center[0]]:
            continue
        index = indices[source_id]
        pattern_id = int(inputs.temporal.pattern_ids[center[1], center[0]])
        expected = [j for j in all_ids if null_valid(center[None], sources[j], inputs.case.local_shape)[0]]
        donors = patterns[pattern_id]['known_source_ids']
        if donors != expected:
            raise ValueError('frozen conditional donor mask differs from original geometry and visibility')
        available = bool(inputs.temporal.available_by_pattern[pattern_id, index])
        if available:
            observed = (3*np.asarray([indices[j] for j in donors])[:, None]+np.arange(3)).ravel()
            query = np.arange(3*index, 3*index+3)
            operator, _ = conditional_operator(inputs.temporal.covariance, observed, query, ridge)
            mean_query, mean_observed = inputs.temporal.mean[query], inputs.temporal.mean[observed]
        else:
            donors, operator = [], np.zeros((3, 0))
            mean_query, mean_observed = np.zeros(3), np.zeros(0)
        rows.append(dict(source_id=source_id, pattern_id=pattern_id, available=available,
            donor_ids=donors, operator=operator, mean_query=mean_query, mean_observed=mean_observed))
        selected.append(source_id)
        centers.append(center)
        backgrounds.append(source['probe_backgrounds'][tuple(point)])
        energy.append(float(inputs.temporal.energy_by_pattern[pattern_id, index]))
    if len(selected) != baseline.observation_count[y, x]:
        raise ValueError('probe original source coverage does not reproduce frozen count')
    centers = np.asarray(centers)
    height, width = inputs.case.screen_shape
    ay, ax = np.mgrid[0:height:SETTINGS['anchor_grid_step'], 0:width:SETTINGS['anchor_grid_step']]
    anchors = np.stack((ax.ravel(), ay.ravel()), axis=-1)
    offsets = anchors-centers[0]
    paths = offsets[:, None]+centers[None]
    query_valid, donor_valid = np.ones(len(paths), bool), np.ones(len(paths), bool)
    for t, row in enumerate(rows):
        query_valid &= null_valid(paths[:, t], sources[row['source_id']], inputs.case.local_shape)
        for source_id in row['donor_ids']:
            donor_valid &= null_valid(paths[:, t], sources[source_id], inputs.case.local_shape)
    complete = query_valid & donor_valid
    chosen = choose_disjoint_paths(paths, complete, inputs.case.screen_shape,
        radius=SETTINGS['spatial_footprint_radius'], maximum=SETTINGS['maximum_paths'])
    group = np.arange(len(chosen)) % 2
    record.update(status='prepared' if len(chosen) else 'no_complete_disjoint_paths', source_ids=selected,
        candidate_paths=len(paths), query_null_complete_paths=int(query_valid.sum()),
        query_and_donor_null_complete_paths=int(complete.sum()),
        selected_disjoint_paths=len(chosen), group_counts=[int((group == i).sum()) for i in range(2)],
        at_least_256_total_paths=bool(len(chosen) >= 256),
        at_least_256_paths_in_each_group=bool(len(chosen) >= 512),
        original_conditioning_available=[row['available'] for row in rows],
        original_conditional_marginal_energy=energy,
        conditioning_source_ids=[row['donor_ids'] for row in rows],
        conditioned_donor_masks_reproduced_from_geometry=True)
    control = dict(paths=paths[chosen], group=group, rows=rows, backgrounds=np.asarray(backgrounds),
        raw=np.zeros((len(chosen), len(rows), 3)), corrected=np.zeros((len(chosen), len(rows), 3)),
        query_screen_xy=centers, query_original_images=np.zeros((len(rows), 3)),
        query_corrected_images=np.zeros((len(rows), 3)), query_nuisance_predictions=np.zeros((len(rows), 3)))
    for t, row in enumerate(rows):
        control['corrected'][:, t] = -row['mean_query']+row['operator']@row['mean_observed']
    return control, record


def run(reference, out):
    reference, out = Path(reference).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError('fresh source-only diagnostic directory required')
    inputs = import_reference(reference)
    out.mkdir(parents=True)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        producers[name] = hashlib.sha256(content).hexdigest()
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    height, width = inputs.case.local_shape
    points = [(int((width-1)*xn//xd), int((height-1)*yn//yd)) for xn, xd, yn, yd in SETTINGS['grid_fractions']]
    design_path = out/'design-frozen.json'
    write_json(design_path, dict(settings=SETTINGS, points_xy=points,
        identities=['a', 'b'], producers=producers, imported_files=inputs.imported_files,
        original_source_hashes=inputs.binding['source_hashes'],
        conditioning_source_fingerprints=inputs.temporal.report['sources'],
        candidate_or_target_error_access=False, source_statistics_only=True))
    design_hash = _hash_file(design_path)
    sources = {}
    for obs in inputs.original():
        translation = np.array(_translation(obs.local_to_screen))
        b = {}
        for point in points:
            sx, sy = np.array(point)+translation
            if 0 <= sx < obs.image.shape[1] and 0 <= sy < obs.image.shape[0]:
                b[point] = obs.background[sy, sx].astype(float)
        sources[obs.source_id] = dict(identity=obs.drawing_id, translation=translation,
            visible=obs.unoccluded.copy(), probe_backgrounds=b)
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('all original source fingerprints must reproduce before path extraction')
    controls, reports = {}, {}
    for identity in ('a', 'b'):
        for index, point in enumerate(points):
            key = identity+'-'+str(index)
            controls[key], reports[key] = prepare_probe(identity, point, sources, inputs)
            print(json.dumps(dict(stage='source_only_path_availability', probe=key, **reports[key])), flush=True)
    for obs in inputs.original():
        for key, control in controls.items():
            if control is None:
                continue
            for t, row in enumerate(control['rows']):
                if obs.source_id != row['source_id'] and obs.source_id not in row['donor_ids']:
                    continue
                points = control['paths'][:, t]
                if not null_valid(points, sources[obs.source_id], inputs.case.local_shape).all():
                    raise ValueError('non-null sample reached residual extraction')
                x, y = points[:, 0], points[:, 1]
                residual = obs.image[y, x].astype(float)-obs.background[y, x].astype(float)
                if obs.source_id == row['source_id']:
                    control['raw'][:, t] = residual
                    control['corrected'][:, t] += residual
                    qx, qy = control['query_screen_xy'][t]
                    index = inputs.temporal.sources[obs.source_id][0]
                    original = obs.image[qy, qx].astype(float)
                    prediction = inputs.temporal.predictions[index, qy, qx].astype(float)
                    control['query_original_images'][t] = original
                    control['query_nuisance_predictions'][t] = prediction
                    control['query_corrected_images'][t] = original-prediction
                else:
                    offset = row['donor_ids'].index(obs.source_id)
                    block = row['operator'][:, 3*offset:3*offset+3]
                    control['corrected'][:, t] -= residual@block.T
    files = {}
    for key, control in controls.items():
        if control is None:
            continue
        path = out/(key+'-sequences.npz')
        np.savez_compressed(path, screen_paths_xy=control['paths'], groups=control['group'],
            source_ids=np.asarray(reports[key]['source_ids']), raw=control['raw'], corrected=control['corrected'],
            target_backgrounds=control['backgrounds'],
            **{name: control[name] for name in ('query_screen_xy', 'query_original_images',
                'query_corrected_images', 'query_nuisance_predictions')})
        files[key] = dict(path=path.name, sha256=_hash_file(path))
    sequence_path = out/'sequences-frozen.json'
    write_json(sequence_path, dict(files=files, reports=reports, design_sha256=design_hash,
        source_hashes=inputs.original.seen, source_only=True, candidate_fits_changed=False))
    sequence_hash = _hash_file(sequence_path)
    for key, control in controls.items():
        if control is None:
            continue
        reports[key]['groups'] = {str(group): {kind: sequence_summary(control[kind][control['group'] == group],
            inputs.temporal.precision, control['backgrounds']) for kind in ('raw', 'corrected')} for group in (0, 1)}
    verify_inputs(inputs)
    if any(_hash_file(ROOT/name) != value or _hash_file(out/'producers'/name) != value for name, value in producers.items()):
        raise ValueError('diagnostic producer changed during source extraction')
    if any(_hash_file(out/value['path']) != value['sha256'] for value in files.values()):
        raise ValueError('frozen complete sequences changed during measurement')
    if _hash_file(design_path) != design_hash or _hash_file(sequence_path) != sequence_hash:
        raise ValueError('frozen source-only design or sequence binding changed')
    report = dict(status='complete', probes=reports, files=files, producers=producers,
        design_file=design_path.name, design_sha256=design_hash,
        sequences_file=sequence_path.name, sequences_sha256=sequence_hash,
        settings=SETTINGS, imported_files=inputs.imported_files, source_hashes=inputs.original.seen,
        target_artwork_or_quality_access=False, covered_residuals_used_as_noise=False,
        fixed_screen_covariance_used_as_path_covariance=False,
        original_fixed_screen_operator_reapplied_at_translated_null_locations=True,
        observed_query_images_archived_separately=True, observed_query_residuals_used_for_null_covariance=False,
        source_fit_changed=False, opacity_decision=None, gaussian_confidence_claimed=False,
        limitations=['Spatially disjoint footprints are not independent noise samples.',
            'Covariance transport from exterior controls to covered material remains an assumption.',
            'Conditioning operators and global calibration are frozen full-source preprocessing, not cross-fitted here.',
            'Greedy disjoint path counts are availability of this fixed sampling design, not a maximum packing proof.',
            'No temporal precision, source-cost gate or drawing update is fitted or promoted.'])
    write_json(out/'report.json', report)
    print(json.dumps(dict(stage='matched_null_diagnostic_complete', probes=len(reports))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review/grain')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.out)
