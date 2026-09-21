"""Fixed spatial source-null validation, separate from all native candidates.

Every full patch is certified from original-only geometry before residual RGB
is sampled. Training moments use a guarded, disjoint spatial band. Available
held-time neighbors and jointly hidden neighbor times are reported separately.
"""
import argparse
import gc
from pathlib import Path
import time

import cv2
import numpy as np

from probes.probe_v15_multiscene import source_only
from probes.run_bucket_regression import _frozen_suite
from probes.run_segment_regression import load_noise_study, read_case_noise
from probes.spatial_noise_diagnostic import (OFFSETS, RADII, PatchGaussian,
    fit_patch_covariance, radius_nodes, validate_patch_split, wrong_location_permutation)
from probes.v15_scene_pipeline import SceneStream
from probes.validate_screen_noise import (ROOT, SCENES, array_hash, bind, fixed_patterns,
    inside, load_input_packet, prepare_geometry, read, sha, write)


POLICY = dict(schema='guarded_spatial_original_null_validation_v1', source_count=49,
    radii=list(RADII), stencil=OFFSETS.tolist(), full_covariance_weight=.95,
    within_time_shrinkage_weight=.05, ridge_sigma_code=.25,
    maximum_training_patches=4096, maximum_validation_patches=512,
    minimum_training_patches=1024, minimum_validation_patches=128,
    minimum_axis_gap_pixels=7, whole_footprints_disjoint=True,
    patch_selection='evenly spaced eligible positions in archived coordinate order',
    eligibility='all13 sites known visible exterior at every original source',
    negative_control='fixed half-cohort cyclic donor permutation; collision means unavailable',
    masks='all59 temporal masks from the completed original-null study',
    temporal_control='matched center marginal and previous frozen full-temporal model',
    covariance_fit_training_only=True, old_compact_moments_read=False,
    fixture_noise_settings_read=False, model_selection=False, native_candidate=False,
    independent_sample_or_uncertainty_claim=False)
PROTOCOL = 'work/regression/source-diagnostics/spatial-noise-validation-v1/PROTOCOL.md'
PRODUCERS = ('probes/validate_spatial_noise.py', 'eval/test_spatial_noise_validation.py',
    'probes/spatial_noise_diagnostic.py', 'eval/test_spatial_noise_diagnostic.py',
    'probes/run_segment_regression.py', 'probes/run_bucket_regression.py',
    'probes/diagnose_profile_contexts.py', PROTOCOL)
METRICS = ('mse', 'nll', 'mean_only_mse', 'mahalanobis_per_scalar')
GROUPS = ('joint', 'leave_one', 'contiguous', 'parity')


def potential_patches(centers, screen_shape):
    centers = np.asarray(centers)
    if (centers.dtype != np.int64 or centers.ndim != 2 or centers.shape[1] != 2
            or not len(centers) or len(np.unique(centers, axis=0)) != len(centers)):
        raise ValueError('distinct nonempty int64 archived centers required')
    height, width = screen_shape
    if np.any(centers < 0) or np.any(centers >= [width, height]):
        raise ValueError('archived center lies outside screen')
    patches = centers[:, None]+OFFSETS
    low, high = centers.min(0), centers.max(0)
    eligible = np.all((patches >= low) & (patches <= high), axis=(1, 2))
    return patches[eligible], np.flatnonzero(eligible).astype(np.int64)


def known_exterior(observation, xy, local_shape, outside_known):
    """Use only supplied geometry and foreground visibility, never target art."""
    matrix = np.asarray(observation.local_to_screen)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('fixed diagnostic requires integer source translations')
    xy = np.asarray(xy)
    height, width = observation.unoccluded.shape
    if (xy.dtype != np.int64 or xy.ndim not in (2, 3) or xy.shape[-1] != 2 or np.any(xy < 0)
            or np.any(xy >= [width, height]) or type(outside_known) is not bool):
        raise ValueError('in-screen int64 sample coordinates and explicit outside contract required')
    local = xy-matrix[:2, 2].astype(np.int64)
    covered = np.all((local >= 0) & (local < [local_shape[1], local_shape[0]]), axis=-1)
    return outside_known & ~covered & observation.unoccluded[xy[..., 1], xy[..., 0]]


def originals(facade, expected_hashes):
    stream = SceneStream(facade)
    if list(stream.source_ids) != list(range(49)):
        raise ValueError('all49 chronological sources required')
    for observation in stream():
        if stream.expected[observation.source_id] != expected_hashes[str(observation.source_id)]:
            raise ValueError('original source fingerprint changed')
        yield observation


def certify_split(facade, fit, geometry):
    potential, indices, eligible = {}, {}, {}
    for split in ('training', 'validation'):
        potential[split], indices[split] = potential_patches(geometry[split+'_xy'], facade.screen_shape)
        eligible[split] = np.ones(len(potential[split]), bool)
    for observation in originals(facade, fit['source_hashes']):
        outside = fit['outside_known'][observation.drawing_id]
        for split in potential:
            if not known_exterior(observation, geometry[split+'_xy'], facade.local_shape, outside).all():
                raise ValueError('archived complete-null center disagrees with actual original geometry')
            eligible[split] &= known_exterior(observation, potential[split], facade.local_shape, outside).all(1)
    arrays = {'source_ids': geometry['source_ids']}
    metadata = {}
    for split in potential:
        rows = np.flatnonzero(eligible[split])
        limit = POLICY['maximum_'+split+'_patches']
        selected = rows[np.linspace(0, len(rows)-1, min(limit, len(rows))).astype(np.int64)] if len(rows) else rows
        patches = potential[split][selected]
        arrays[split+'_xy'] = patches
        arrays[split+'_archived_rows'] = indices[split][selected]
        metadata[split] = dict(archived_centers=len(geometry[split+'_xy']),
            in_band_patches=len(potential[split]), complete_null_patches=len(rows), selected_patches=len(patches),
            xy_sha256=array_hash(patches), archived_rows_sha256=array_hash(arrays[split+'_archived_rows']),
            source_counts_sha256=array_hash(np.full((len(patches), 13), 49, np.int64)))
    validate_patch_split(arrays['training_xy'], arrays['validation_xy'])
    metadata['original_axis_gap_pixels'] = geometry['metadata']['minimum_axis_gap_pixels']
    if metadata['original_axis_gap_pixels'] < POLICY['minimum_axis_gap_pixels']:
        raise ValueError('guarded archive bands lack their original separation')
    return arrays, metadata


def sample_null_patches(facade, fit, split):
    values = {name: np.empty((len(split[name+'_xy']), 13, 49, 3), np.float32)
        for name in ('training', 'validation')}
    for observation in originals(facade, fit['source_hashes']):
        for name, target in values.items():
            xy = split[name+'_xy']
            if not known_exterior(observation, xy, facade.local_shape,
                    fit['outside_known'][observation.drawing_id]).all():
                raise ValueError('frozen patch lost original-null visibility')
            # Only these certified-null pixels enter subtraction or the model.
            target[:, :, observation.source_id] = (observation.image[xy[..., 1], xy[..., 0]]
                -observation.background[xy[..., 1], xy[..., 0]])
    if any(not np.isfinite(value).all() for value in values.values()):
        raise ValueError('original-null residuals are not finite')
    return values


def score_case(training, validation, validation_xy, previous):
    training, validation, validation_xy = map(np.asarray, (training, validation, validation_xy))
    if (training.ndim != 4 or training.shape[1:] != (13, 49, 3) or len(training) < 2
            or validation.ndim != 4 or validation.shape[1:] != (13, 49, 3) or len(validation) < 2
            or validation_xy.shape != (len(validation), 13, 2)):
        raise ValueError('aligned complete training/validation patches and coordinates required')
    patterns = fixed_patterns(np.arange(49, dtype=np.int64))
    permutation = wrong_location_permutation(validation_xy)
    parameters, models = {}, {}
    for radius in RADII:
        nodes = radius_nodes(radius)
        parameters['radius'+str(radius)] = fit_patch_covariance(training[:, nodes])
        current = parameters['radius'+str(radius)]
        model = PatchGaussian(current['mean'], current['covariance'], sites=5, times=49)
        data = validation[:, nodes]
        for mode in ('observed_neighbors', 'shared_occlusion'):
            models['radius'+str(radius)+'_'+mode] = model, data, mode
            if permutation is not None:
                wrong = data.copy(); wrong[:, 1:] = data[permutation, 1:]
                models['radius'+str(radius)+'_wrong_'+mode] = model, wrong, mode
    current = parameters['radius1']
    parameters['matched_temporal'] = dict(mean=current['mean'][:147], covariance=current['covariance'][:147, :147])
    temporal = PatchGaussian(**parameters['matched_temporal'], sites=1, times=49)
    prior = PatchGaussian(previous.mean, previous.covariance, sites=1, times=49)
    models['matched_temporal'] = temporal, validation[:, :1], 'temporal'
    models['previous_temporal'] = prior, validation[:, :1], 'temporal'
    scores = {}
    for name, (model, data, mode) in models.items():
        rows = [model.score(data, pattern['query_times'], donor_mode=mode) for pattern in patterns]
        for metric in METRICS:
            scores[name+'_'+metric] = np.asarray([row[metric] for row in rows])
    groups = {group: {name: {metric: float(scores[name+'_'+metric][
        [i for i, pattern in enumerate(patterns) if pattern['group'] == group]].mean())
        for metric in METRICS} for name in models} for group in GROUPS}
    rows = [{key: value for key, value in pattern.items() if key not in ('query_times', 'observed_times')}
        for pattern in patterns]
    return parameters, scores, dict(groups=groups, patterns=rows,
        wrong_location_control_available=permutation is not None,
        permutation_sha256=None if permutation is None else array_hash(permutation),
        scored_validation_patches=len(validation), full_time_holdout_claim_for_observed_neighbors=False)


def verify_outputs(output, reports):
    checked = {}
    for key, item in sorted(reports.items()):
        path = bind(checked, inside(output, item['path']), item['sha256'])
        report = read(path)
        if report.get('case') != key or report.get('status') != item['status'] or report.get('groups') != item.get('groups'):
            raise ValueError('spatial result report differs from case registry')
        expected = {'split.npz'}
        if report['status'] == 'complete':
            expected |= {'source-patches.npz', 'models.npz', 'scores.npz'}
        elif report['status'] != 'unavailable':
            raise ValueError('unknown diagnostic case status')
        if set(report.get('files', {})) != expected:
            raise ValueError('spatial output artifact registry differs')
        for name, digest in report['files'].items():
            bind(checked, inside(path.parent, name), digest)
    return checked


def run(args):
    from eval.regression_fixture import make_regression_case

    started = time.monotonic()
    output, evidence = args.out.resolve(), args.evidence.resolve()
    if output.exists():
        raise ValueError('fresh spatial diagnostic directory required')
    cv2.setNumThreads(1)
    marker, cases, checked = _frozen_suite(args.base.resolve())
    noise_models, noise_bindings = load_noise_study(args.temporal.resolve(), cases)
    for path, digest in noise_bindings.items():
        bind(checked, path, digest)
    top = read(bind(checked, evidence/'report.json'))
    bind(checked, evidence/'protocol.json')
    if top.get('status') != 'complete' or set(top.get('cases', {})) != set(cases) or len(cases) != 12:
        raise ValueError('all12 original-null and native source cases required')
    geometries, archives = {}, {}
    for key, (base_path, fit) in sorted(cases.items()):
        item = top['cases'][key]
        report = read(bind(checked, inside(evidence, item['path']), item['sha256']))
        if (report.get('status') != 'complete' or report.get('case') != key
                or report.get('source_hashes') != fit['source_hashes']
                or report.get('all_originals_verified') != 49
                or report.get('source_residuals_read_only_at_certified_null') is not True
                or report.get('covered_source_residuals_read') is not False
                or report.get('query_truth_or_output_access') is not False):
            raise ValueError('original-null archive lacks bound source-only provenance')
        artifact = report['compact_null_evidence']
        archives[key] = bind(checked, inside(evidence, artifact['path']), artifact['sha256'])
        geometries[key] = prepare_geometry(load_input_packet(archives[key], include_residuals=False))
    for scene in SCENES:
        for field in ('source_ids', 'training_xy', 'validation_xy'):
            if array_hash(geometries[scene+'-clean'][field]) != array_hash(geometries[scene+'-grain'][field]):
                raise ValueError('original clean/grain coordinate cohorts differ')
    producers = {name: sha(bind(checked, ROOT/name)) for name in sorted(set(PRODUCERS) | set(marker['producers']))}
    output.mkdir(parents=True)
    write(output/'protocol-frozen.json', dict(policy=POLICY, producers=producers,
        original_input_bindings=checked, source_hashes={key: fit['source_hashes'] for key, (_, fit) in cases.items()},
        all_twelve_inputs_and_policy_bound_before_any_new_fit=True, native_candidate=False))
    protocol_hash = sha(output/'protocol-frozen.json')
    splits, split_metadata, split_files = {}, {}, {}
    for key, (_, fit) in sorted(cases.items()):
        facade = source_only(make_regression_case(**fit['fixture_kwargs']))
        splits[key], split_metadata[key] = certify_split(facade, fit, geometries[key])
        directory = output/key; directory.mkdir()
        path = directory/'split.npz'; np.savez_compressed(path, **splits[key])
        split_files[str(path)] = sha(path)
        print(key+': original-only patch geometry certified', flush=True)
    for scene in SCENES:
        for name in splits[scene+'-clean']:
            if array_hash(splits[scene+'-clean'][name]) != array_hash(splits[scene+'-grain'][name]):
                raise ValueError('actual original clean/grain patch geometry differs')
    write(output/'all-splits-frozen.json', dict(split_metadata=split_metadata, split_files=split_files,
        all_twelve_complete_footprints_certified_before_any_new_fit=True, protocol_sha256=protocol_hash))
    split_hash = sha(output/'all-splits-frozen.json')
    reports = {}
    for key, (_, fit) in sorted(cases.items()):
        directory = output/key
        summary = dict(case=key, source_hashes=fit['source_hashes'], split=split_metadata[key],
            input_archive_sha256=sha(archives[key]), previous_temporal_model=noise_models[key],
            old_compact_moments_read=False, train_only_covariance=True, model_selection=False,
            source_residuals_read_only_at_certified_null=True, covered_source_residuals_read=False,
            query_truth_or_output_access=False, native_candidate=False)
        if any(len(splits[key][name+'_xy']) < POLICY['minimum_'+name+'_patches'] for name in ('training', 'validation')):
            summary.update(status='unavailable', reason='insufficient complete-null guarded patches')
        else:
            facade = source_only(make_regression_case(**fit['fixture_kwargs']))
            samples = sample_null_patches(facade, fit, splits[key])
            np.savez_compressed(directory/'source-patches.npz', **samples)
            parameters, scores, scored = score_case(samples['training'], samples['validation'],
                splits[key]['validation_xy'], read_case_noise(noise_models[key]))
            np.savez_compressed(directory/'models.npz', **{model+'_'+name: value
                for model, values in parameters.items() for name, value in values.items()})
            np.savez_compressed(directory/'scores.npz', **scores)
            summary.update(status='complete', **scored)
            del samples, parameters, scores
            gc.collect()
        summary['files'] = {path.name: sha(path) for path in directory.iterdir() if path.is_file()}
        write(directory/'report.json', summary)
        reports[key] = dict(path=key+'/report.json', sha256=sha(directory/'report.json'),
            status=summary['status'], groups=summary.get('groups'))
        print(key+': fixed spatial diagnostic '+summary['status'], flush=True)
    if sha(output/'protocol-frozen.json') != protocol_hash or sha(output/'all-splits-frozen.json') != split_hash:
        raise ValueError('prospective protocol or all12 split freeze changed')
    for path, digest in {**checked, **split_files}.items():
        if sha(path) != digest:
            raise ValueError('bound diagnostic input or source split changed: '+path)
    outputs = verify_outputs(output, reports)
    aggregate = {}
    for condition in ('clean', 'grain'):
        complete = [row['groups'] for key, row in reports.items() if key.endswith('-'+condition) and row['status'] == 'complete']
        aggregate[condition] = None
        if complete:
            names = sorted(set.union(*(set(row['joint']) for row in complete)))
            aggregate[condition] = {group: {name: dict(cases=sum(name in row[group] for row in complete),
                **{metric: float(np.mean([row[group][name][metric] for row in complete if name in row[group]]))
                    for metric in METRICS}) for name in names} for group in GROUPS}
    write(output/'report.json', dict(status='complete', cases=reports, policy=POLICY,
        equal_case_equal_mask_group_means=aggregate, protocol_sha256=protocol_hash, all_splits_sha256=split_hash,
        input_and_producer_bindings=checked, verified_output_bindings=outputs,
        original_sources_bound=588, no_native_output_or_noise_bound_claim=True,
        elapsed_seconds=time.monotonic()-started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT/'work/regression/runs/v16-context-v2-gates')
    parser.add_argument('--temporal', type=Path, default=ROOT/'work/regression/source-diagnostics/screen-noise-validation-v1/results')
    parser.add_argument('--evidence', type=Path, default=ROOT/'work/regression/v19-diagnostics/independent-grain-v1/results')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
