"""Compare full moving-path and per-view noise metrics; never select a drawing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.trajectory_drawing import fit_trajectory_pixel


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def verified_bundle(directory):
    directory = Path(directory).resolve()
    report = json.loads((directory/'report.json').read_text())
    if report['status'] != 'complete':
        raise ValueError('completed source-only bundle required')
    bound = {str(directory/'report.json'): _hash(directory/'report.json')}
    for path_key, hash_key in (('design_file', 'design_sha256'), ('sequences_file', 'sequences_sha256')):
        bound[str(directory/report[path_key])] = report[hash_key]
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('bundle freeze binding changed')
    design = json.loads((directory/report['design_file']).read_text())
    sequences = json.loads((directory/report['sequences_file']).read_text())
    if (sequences['design_sha256'] != report['design_sha256']
            or sequences['files'] != report['files']
            or sequences['source_hashes'] != report['source_hashes']
            or design['original_source_hashes'] != report['source_hashes']
            or design['producers'] != report['producers']
            or design['imported_files'] != report['imported_files']):
        raise ValueError('inconsistent source-only bundle manifests')
    if (report['covered_residuals_used_as_noise'] or report['source_fit_changed']
            or report['fixed_screen_covariance_used_as_path_covariance']
            or report['observed_query_residuals_used_for_null_covariance']):
        raise ValueError('unmatched or contaminated native path controls')
    for name, expected in report['producers'].items():
        bound[str(ROOT/name)] = expected
        bound[str(directory/'producers'/name)] = expected
    bound.update(report['imported_files'])
    for row in report['files'].values():
        bound[str(directory/row['path'])] = row['sha256']
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('native path input or producer changed: '+path)
    return report, bound


def _stats(values):
    values = np.asarray(values, float)
    return dict(minimum=float(values.min()), mean=float(values.mean()),
                median=float(np.median(values)), maximum=float(values.max()))


def _fit_row(fit):
    return dict(alpha=fit.alpha, premultiplied=fit.premultiplied.tolist(),
        continuous_cost=fit.source_cost, transparent_cost=fit.transparent_cost,
        opaque_cost=fit.opaque_cost, null_profile_gain=fit.transparent_cost-fit.source_cost,
        optimality_gap=fit.optimality_gap, opaque_optimality_gap=fit.opaque_optimality_gap)


def compare_metrics(bundle, *, minimum_group_paths=256, maximum_validation_fits=32):
    """Fix metric on group0 and check complete group1 paths, without shuffling.

    Full and block-diagonal metrics share every per-view BGR block. Their only
    difference is cross-time dependence. Both use the same declared .25-code
    floor and zero mean. Uncentered control second moments intentionally retain
    persistent offsets as uncertainty; this does not estimate/remove the query's
    realized noise. The Gaussian score is a model-comparison surrogate, not a
    probability bound or a claim of independent controls.
    """
    for value in (minimum_group_paths, maximum_validation_fits):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError('integer group and validation limits of at least two required')
    residuals = np.asarray(bundle['corrected'], float)
    groups = np.asarray(bundle['groups'])
    background = np.asarray(bundle['target_backgrounds'], float)
    image = np.asarray(bundle['query_corrected_images'], float)
    ids = np.asarray(bundle['source_ids'])
    if (residuals.ndim != 3 or residuals.shape[2:] != (3,) or len(residuals) < 2
            or residuals.shape[1:] != background.shape or image.shape != background.shape
            or not 2 <= len(background) <= 64 or not np.isfinite(residuals).all()
            or not np.isfinite(background).all() or not np.isfinite(image).all()
            or np.any(background < 0) or np.any(background > 255)
            or groups.shape != (len(residuals),) or not np.isin(groups, [0, 1]).all()
            or ids.shape != (len(background),) or not np.issubdtype(ids.dtype, np.integer)
            or np.any(np.diff(ids) <= 0)):
        raise ValueError('complete finite original-source paths with two fixed groups required')
    train_ids, validation_ids = np.flatnonzero(groups == 0), np.flatnonzero(groups == 1)
    report = dict(source_ids=ids.tolist(), training_paths=len(train_ids), validation_paths=len(validation_ids),
        minimum_group_paths=minimum_group_paths, original_target_drawings_changed=False,
        original_source_pixels_changed=False, opacity_decision=None, independent_path_count=None,
        model_floor_sigma=.25, calibration_unit='whole original-null moving paths with frozen matching conditioner',
        limitations=['Source/model bindings and outside-canvas query/donor validity are a verified-caller contract.',
            'Spatial non-overlap does not prove independent samples or nuisance stationarity.',
            'Zero-mean uncentered second-moment model is not realized grain extraction.',
            'The full-path likelihood and fitted costs have no old endpoint-cap interpretation.',
            'No old endpoint or color prior is applied; raw alpha differences are not promoted artwork.'])
    if min(len(train_ids), len(validation_ids)) < minimum_group_paths:
        report['status'] = 'insufficient_complete_group_paths'
        return report, {}
    train = residuals[train_ids].reshape(len(train_ids), -1)
    validation = residuals[validation_ids].reshape(len(validation_ids), -1)
    full = train.T @ train / len(train)
    diagonal = np.zeros_like(full)
    for source in range(len(background)):
        block = slice(3*source, 3*source+3)
        diagonal[block, block] = full[block, block]
    sampled_ids = validation_ids[np.linspace(0, len(validation_ids)-1,
        min(len(validation_ids), maximum_validation_fits), dtype=np.int64)]
    output = {'full_second_moment': full, 'block_diagonal_second_moment': diagonal,
              'validation_fit_path_indices': sampled_ids, 'training_path_indices': train_ids,
              'validation_path_indices': validation_ids}
    report.update(status='source_only_metric_diagnostic', validation_fits=len(sampled_ids),
        gaussian_score_definition='mean(e.T inverse(C+floor^2 I) e) + logdet(C+floor^2 I)',
        temporal_offdiagonal_frobenius=float(np.linalg.norm(full-diagonal)), metrics={})
    for name, covariance in (('full', full), ('block_diagonal', diagonal)):
        effective = covariance + .25**2*np.eye(len(covariance))
        precision = np.linalg.inv(effective)
        sign, logdet = np.linalg.slogdet(effective)
        if sign <= 0:
            raise ValueError('nonpositive regularized covariance')
        train_costs = np.einsum('ki,ij,kj->k', train, precision, train)
        validation_costs = np.einsum('ki,ij,kj->k', validation, precision, validation)
        query = fit_trajectory_pixel(image, background, covariance)
        null = [fit_trajectory_pixel(background+residuals[index], background, covariance)
                for index in sampled_ids]
        gains = [fit.transparent_cost-fit.source_cost for fit in null]
        report['metrics'][name] = dict(query=_fit_row(query), training_null_cost=_stats(train_costs),
            validation_null_cost=_stats(validation_costs), training_gaussian_score=float(train_costs.mean()+logdet),
            validation_gaussian_score=float(validation_costs.mean()+logdet),
            validation_null_alpha=_stats([fit.alpha for fit in null]),
            validation_null_profile_gain=_stats(gains),
            maximum_null_fit_gap=max(fit.optimality_gap for fit in null),
            query_gain_above_sampled_null_max=bool(query.transparent_cost-query.source_cost > max(gains)),
            empirical_max_is_confidence_bound=False)
        output[name+'_validation_null_alpha'] = np.array([fit.alpha for fit in null])
        output[name+'_validation_null_profile_gain'] = np.array(gains)
    return report, output


def run(directory, out):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    metadata, bound = verified_bundle(directory)
    out.mkdir(parents=True, exist_ok=False)
    producers = {}
    for name in ('cadence/trajectory_drawing.py', 'eval/test_trajectory_drawing.py',
                 'probes/probe_v13_trajectory_metric.py', 'eval/test_v13_trajectory_metric.py'):
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT/name).read_bytes())
        producers[name] = _hash(destination)
    _write(out/'design-frozen.json', dict(input_directory=str(directory), imported_files=bound,
        producers=producers, minimum_group_paths=256, maximum_validation_fits=32,
        target_quality_access=False, covariance_mean_policy='zero mean; uncentered train second moment',
        model_floor_sigma=.25, drawing_or_renderer_updates=False))
    design_hash = _hash(out/'design-frozen.json')
    reports, files = {}, {}
    for key, row in metadata['files'].items():
        with np.load(directory/row['path'], allow_pickle=False) as archive:
            bundle = {name: archive[name] for name in archive.files}
        source_row = metadata['probes'][key]
        if (bundle['source_ids'].tolist() != source_row['source_ids']
                or [int(np.count_nonzero(bundle['groups'] == i)) for i in (0, 1)] != source_row['group_counts']
                or not np.array_equal(bundle['query_original_images']-bundle['query_nuisance_predictions'],
                                       bundle['query_corrected_images'])):
            raise ValueError('sequence observations disagree with source-only report')
        report, arrays = compare_metrics(bundle)
        reports[key] = dict(report, identity=source_row['identity'], canonical_xy=source_row['canonical_xy'])
        if arrays:
            path = out/(key+'-metric.npz')
            np.savez_compressed(path, **arrays)
            files[key] = dict(path=path.name, sha256=_hash(path))
        print(json.dumps(dict(probe=key, **reports[key]), allow_nan=False), flush=True)
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('input changed during metric diagnostic')
    for name, expected in producers.items():
        if _hash(ROOT/name) != expected or _hash(out/'producers'/name) != expected:
            raise ValueError('metric producer changed during run')
    if _hash(out/'design-frozen.json') != design_hash:
        raise ValueError('metric design changed')
    _write(out/'report.json', dict(status='complete', probes=reports, files=files,
        producers=producers, imported_files=bound, design_sha256=design_hash,
        new_native_drawings=False, new_video=False, target_artwork_or_quality_access=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)
