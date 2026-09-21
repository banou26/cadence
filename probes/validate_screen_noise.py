"""Fresh train-only source-null covariance checks, never a native candidate.

The archived disjoint coordinate lists choose training and validation before
any new fit. Old mean/covariance/precision fields are not read. Both fixed
models use one coherent covariance for conditional mean and logscore.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from probes.joint_screen_gls import ScreenNoiseModel


ROOT = Path(__file__).resolve().parents[1]
SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
POLICY = dict(schema='disjoint_original_null_covariance_validation_v1',
    full_covariance_weight=.95, time_block_shrinkage_weight=.05, ridge_sigma_code=.25,
    minimum_training_paths=256, minimum_validation_paths=128, minimum_spatial_axis_gap_pixels=7,
    covariance_normalization='population training covariance, divided by training trajectory count',
    split='archived geometry-only training_xy and validation_xy, never RGB-selected',
    patterns=['unconditional_all', 'every_leave_one_time', 'contiguous_seven_time_blocks', 'both_parities'],
    archive_mean_covariance_precision_read=False, covariance_refit_from_training_only=True,
    source_count=49, model_selection=False, native_output_modified=False,
    independent_sample_count_claimed=False, fixture_noise_settings_read=False)
PROTOCOL = 'work/regression/source-diagnostics/screen-noise-validation-v1/PROTOCOL.md'
PRODUCERS = ('probes/validate_screen_noise.py', 'eval/test_screen_noise_validation.py',
    'probes/joint_screen_gls.py', 'eval/test_joint_screen_gls.py', PROTOCOL)
INPUT_FIELDS = ('screen_xy', 'known_bits', 'source_ids', 'training_xy', 'validation_xy', 'null_residuals')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode()); digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def bind(checked, path, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    if expected is not None and actual != expected or str(path) in checked and checked[str(path)] != actual:
        raise ValueError('input binding differs: '+str(path))
    checked[str(path)] = actual
    return path


def inside(folder, filename):
    path = (Path(folder)/filename).resolve()
    if not path.is_relative_to(Path(folder).resolve()):
        raise ValueError('archive path escapes its evidence directory')
    return path


def verify_output_bindings(output, reports):
    """Recheck the completed case reports and every generated numerical artifact."""
    checked = {}
    for key, entry in sorted(reports.items()):
        report_path = bind(checked, inside(output, entry['path']), entry['sha256'])
        summary = read(report_path)
        if (summary.get('case') != key or summary.get('status') != entry['status']
                or summary.get('groups') != entry.get('groups')):
            raise ValueError('generated case summary differs from final registry')
        expected = {'split.npz'}
        if summary['status'] == 'complete':
            expected |= {'fresh-models.npz', 'validation-scores.npz'}
        elif summary['status'] != 'unavailable':
            raise ValueError('generated case has unexpected completion status')
        if set(summary.get('files', {})) != expected:
            raise ValueError('generated numerical artifact registry differs')
        for name, digest in summary['files'].items():
            bind(checked, inside(report_path.parent, name), digest)
    return checked


def _coordinates(value, name):
    value = np.asarray(value)
    if value.dtype != np.int64 or value.ndim != 2 or value.shape[1] != 2 or (value < 0).any():
        raise ValueError(name+' must be nonnegative int64 screen coordinates')
    if len(np.unique(value, axis=0)) != len(value):
        raise ValueError(name+' contains duplicate trajectories')
    return value


def _coordinate_keys(value):
    keys = np.empty(len(value), dtype=[('y', np.int64), ('x', np.int64)])
    keys['y'], keys['x'] = value[:, 1], value[:, 0]
    return keys


def _locate(all_xy, selected):
    keys, query = _coordinate_keys(all_xy), _coordinate_keys(selected)
    order = np.argsort(keys, kind='stable')
    rows = np.searchsorted(keys[order], query)
    if (rows >= len(keys)).any() or not np.array_equal(keys[order][rows], query):
        raise ValueError('split coordinate is absent from original-null archive')
    return order[rows].astype(np.int64)


def load_input_packet(path, *, include_residuals=True):
    """Load the explicit original-data allowlist, never old fitted moments."""
    with np.load(path, allow_pickle=False) as source:
        return {name: source[name] for name in INPUT_FIELDS
            if include_residuals or name != 'null_residuals'}


def prepare_geometry(packet):
    """Validate the frozen spatial split before interpreting any residual RGB."""
    xy = _coordinates(packet['screen_xy'], 'screen_xy')
    train_xy = _coordinates(packet['training_xy'], 'training_xy')
    valid_xy = _coordinates(packet['validation_xy'], 'validation_xy')
    ids, known = np.asarray(packet['source_ids']), np.asarray(packet['known_bits'])
    if ids.dtype != np.int64 or not np.array_equal(ids, np.arange(49)):
        raise ValueError('all49 chronological original source IDs required')
    if known.dtype != np.uint64 or known.shape != (len(xy),) or (known >> np.uint64(49)).any():
        raise ValueError('one valid uint64 original-null mask per stored coordinate required')
    training, validation = _locate(xy, train_xy), _locate(xy, valid_xy)
    if np.intersect1d(training, validation).size:
        raise ValueError('training and validation share a screen trajectory')
    complete = np.uint64((1 << 49)-1)
    if not np.all(known[training] == complete) or not np.all(known[validation] == complete):
        raise ValueError('every selected trajectory must be certified original-null at all49 times')
    gap = None
    if len(training) and len(validation):
        gap = max(0, int(np.max(np.maximum(valid_xy.min(0)-train_xy.max(0), train_xy.min(0)-valid_xy.max(0)))))
        if gap < POLICY['minimum_spatial_axis_gap_pixels']:
            raise ValueError('archived spatial bands lack the declared seven-pixel separation')
    return dict(training_rows=training, validation_rows=validation,
        training_xy=train_xy, validation_xy=valid_xy, source_ids=ids,
        metadata=dict(source_count=49, archived_screen_paths=len(xy),
            training_paths=len(training), validation_paths=len(validation),
            training_source_occurrences=49*len(training), validation_source_occurrences=49*len(validation),
            source_ids_sha256=array_hash(ids), training_xy_sha256=array_hash(train_xy),
            validation_xy_sha256=array_hash(valid_xy), training_rows_sha256=array_hash(training),
            validation_rows_sha256=array_hash(validation),
            training_source_counts_sha256=array_hash(np.full(len(training), 49, np.int64)),
            validation_source_counts_sha256=array_hash(np.full(len(validation), 49, np.int64)),
            minimum_axis_gap_pixels=gap, complete_original_null_trajectories=True,
            spatially_disjoint=True, statistically_independent_samples_claimed=False))


def prepare_split(packet):
    result = prepare_geometry(packet)
    values = np.asarray(packet['null_residuals'])
    if values.dtype != np.float32 or values.shape != (49, result['metadata']['archived_screen_paths'], 3):
        raise ValueError('float32 all49 original-null trajectory data required')
    for name in ('training', 'validation'):
        result[name] = values[:, result[name+'_rows']].transpose(1, 0, 2).astype(np.float64)
        if not np.isfinite(result[name]).all():
            raise ValueError('selected original-null residuals must be finite')
    return result


def fit_covariances(training):
    """Fit fresh m/C on supplied training paths; no validation argument exists."""
    training = np.asarray(training)
    if (training.ndim != 3 or training.shape[-1] != 3 or len(training) < 2 or training.shape[1] < 2
            or training.dtype.kind not in 'fiu' or not np.isfinite(training).all()):
        raise ValueError('at least two finite real K,T,3 training trajectories required')
    data = training.astype(np.float64).reshape(len(training), -1)
    mean = data.mean(0)
    centered = data-mean
    covariance = centered.T@centered/len(data)
    covariance = (covariance+covariance.T)/2
    block = np.zeros_like(covariance)
    for t in range(training.shape[1]):
        section = slice(3*t, 3*t+3)
        block[section, section] = covariance[section, section]
    ridge = POLICY['ridge_sigma_code']**2*np.eye(len(mean))
    full = POLICY['full_covariance_weight']*covariance+POLICY['time_block_shrinkage_weight']*block+ridge
    diagonal = block+ridge
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError('fresh training moments exceeded finite arithmetic')
    models = dict(full=ScreenNoiseModel(mean, full), block=ScreenNoiseModel(mean, diagonal))
    return models, dict(mean=mean, empirical_covariance=covariance,
        time_block_covariance=block, full_covariance=full, block_covariance=diagonal)


def fixed_patterns(source_ids):
    """All source-time masks are fixed without observations or covariance values."""
    ids = np.asarray(source_ids)
    if (ids.dtype != np.int64 or ids.ndim != 1 or len(ids) < 2
            or (ids < 0).any() or not np.all(ids[1:] > ids[:-1])):
        raise ValueError('chronological source IDs required for fixed patterns')
    times = np.arange(len(ids), dtype=np.int64)
    rows = [('joint', 'unconditional_all', times)]
    rows += [('leave_one', 'leave_source_'+str(int(sid)), np.array([t], np.int64)) for t, sid in enumerate(ids)]
    rows += [('contiguous', 'block_'+str(start), times[start:start+7]) for start in range(0, len(ids), 7)]
    rows += [('parity', 'held_parity_'+str(parity), times[ids % 2 == parity]) for parity in (0, 1)]
    return [dict(group=group, name=name, query_times=query,
        observed_times=np.setdiff1d(times, query), query_source_ids=ids[query].tolist(),
        observed_source_ids=ids[np.setdiff1d(times, query)].tolist()) for group, name, query in rows if len(query)]


def score_validation(models, validation, patterns):
    """All-path conditional MSE/logscore under each coherent supplied model."""
    values = np.asarray(validation)
    if (values.ndim != 3 or values.shape[-1] != 3 or not len(values)
            or values.dtype.kind not in 'fiu' or not np.isfinite(values).all()):
        raise ValueError('finite nonempty K,T,3 validation trajectories required')
    values = values.astype(np.float64)
    if not np.isfinite(values).all() or set(models) != {'full', 'block'} or not patterns:
        raise ValueError('finite float64 data and both fixed models with scoring patterns required')
    data = values.reshape(len(values), -1)
    arrays, rows = {}, []
    for name, model in models.items():
        if len(model.mean) != data.shape[1]:
            raise ValueError('model and validation source dimensions differ')
        nll, mse, baseline, mahalanobis = [], [], [], []
        for pattern in patterns:
            conditional = model.pattern(pattern['observed_times'], pattern['query_times'])
            o, q = conditional['observed'], conditional['query']
            prediction = model.mean[q]+(data[:, o]-model.mean[o])@conditional['gain'].T
            residual = data[:, q]-prediction
            squared = np.sum((residual@conditional['precision'])*residual, axis=1)
            cholesky = np.linalg.cholesky(conditional['covariance'])
            logdet = 2*np.log(np.diag(cholesky)).sum()
            score = .5*(len(q)*np.log(2*np.pi)+logdet+squared)/len(q)
            error = np.mean(residual**2, axis=1)
            raw_error = np.mean((data[:, q]-model.mean[q])**2, axis=1)
            if (not np.isfinite(score).all() or not np.isfinite(error).all()
                    or not np.isfinite(raw_error).all() or (squared < 0).any()):
                raise ValueError('conditional validation score exceeded finite nonnegative arithmetic')
            nll.append(score); mse.append(error); baseline.append(raw_error); mahalanobis.append(squared/len(q))
        for suffix, value in (('nll', nll), ('mse', mse), ('mean_only_mse', baseline), ('mahalanobis_per_scalar', mahalanobis)):
            arrays[name+'_'+suffix] = np.asarray(value)
    for i, pattern in enumerate(patterns):
        row = {key: value for key, value in pattern.items() if key not in ('query_times', 'observed_times')}
        row.update(scored_scalar_channels=3*len(pattern['query_times']), validation_paths=len(values), models={})
        for name in models:
            row['models'][name] = {metric: float(np.mean(arrays[name+'_'+metric][i]))
                for metric in ('nll', 'mse', 'mean_only_mse', 'mahalanobis_per_scalar')}
        row['full_minus_block'] = {metric: row['models']['full'][metric]-row['models']['block'][metric] for metric in ('nll', 'mse')}
        rows.append(row)
    return arrays, rows


def run(args):
    start = time.monotonic(); evidence = args.evidence.resolve(); output = args.out.resolve()
    if output.exists():
        raise ValueError('fresh validation output directory required')
    checked = {}; top_path = bind(checked, evidence/'report.json'); top = read(top_path)
    keys = {scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain')}
    if top.get('status') != 'complete' or set(top.get('cases', {})) != keys:
        raise ValueError('all twelve completed original-null evidence archives required')
    bind(checked, evidence/'protocol.json')
    cases = {}
    for key, item in sorted(top['cases'].items()):
        path = bind(checked, inside(evidence, item['path']), item['sha256']); case = read(path)
        if (case.get('status') != 'complete' or case.get('case') != key or case.get('all_originals_verified') != 49
                or case.get('source_residuals_read_only_at_certified_null') is not True
                or case.get('covered_source_residuals_read') is not False or case.get('query_truth_or_output_access') is not False
                or set(case.get('source_hashes', {})) != {str(t) for t in range(49)}):
            raise ValueError('case lacks complete source-only original-null provenance')
        artifact = case['compact_null_evidence']
        archive = bind(checked, inside(evidence, artifact['path']), artifact['sha256'])
        cases[key] = (archive, case['source_hashes'])
    geometries = {key: prepare_geometry(load_input_packet(archive, include_residuals=False))
        for key, (archive, _) in sorted(cases.items())}
    for scene in SCENES:
        for field in ('training_xy', 'validation_xy', 'source_ids'):
            clean, grain = (geometries[scene+'-'+condition][field] for condition in ('clean', 'grain'))
            if clean.dtype != grain.dtype or clean.shape != grain.shape or clean.tobytes() != grain.tobytes():
                raise ValueError('clean/grain frozen coordinate split differs')
    producer_hashes = {name: sha(bind(checked, ROOT/name)) for name in PRODUCERS}
    output.mkdir(parents=True)
    write(output/'protocol-frozen.json', dict(policy=POLICY, producers=producer_hashes, input_files=checked,
        all_twelve_inputs_bound_before_any_new_fit=True, all_twelve_splits_validated_before_any_new_fit=True,
        source_hashes={key: value[1] for key, value in cases.items()},
        split_metadata={key: value['metadata'] for key, value in geometries.items()},
        source_only=True, native_candidate=False, old_covariance_read=False))
    protocol_hash = sha(output/'protocol-frozen.json')
    reports = {}
    for key, (archive, source_hashes) in sorted(cases.items()):
        bind(checked, archive)
        packet = load_input_packet(archive)
        split = prepare_split(packet)
        if split['metadata'] != geometries[key]['metadata']:
            raise ValueError('frozen prefit geometry changed')
        directory = output/key; directory.mkdir()
        np.savez_compressed(directory/'split.npz', **{name: split[name] for name in
            ('training_rows', 'validation_rows', 'training_xy', 'validation_xy', 'source_ids')})
        summary = dict(case=key, input_archive_sha256=sha(archive), source_hashes=source_hashes,
            split=split['metadata'], archived_covariance_used=False, model_selection=False,
            bound_justification_claimed=False, native_output_modified=False)
        if (len(split['training']) < POLICY['minimum_training_paths']
                or len(split['validation']) < POLICY['minimum_validation_paths']):
            summary.update(status='unavailable', reason='insufficient frozen training or validation trajectories')
        else:
            models, parameters = fit_covariances(split['training'])
            np.savez_compressed(directory/'fresh-models.npz', **parameters)
            patterns = fixed_patterns(split['source_ids'])
            arrays, scores = score_validation(models, split['validation'], patterns)
            np.savez_compressed(directory/'validation-scores.npz', **arrays)
            groups = {}
            for group in ('joint', 'leave_one', 'contiguous', 'parity'):
                selected = [row for row in scores if row['group'] == group]
                groups[group] = {name: {metric: float(np.mean([row['models'][name][metric] for row in selected]))
                    for metric in ('nll', 'mse')} for name in models}
            summary.update(status='complete', patterns=scores, groups=groups,
                fitted_training_paths=len(split['training']), scored_validation_paths=len(split['validation']))
        summary['files'] = {path.name: sha(path) for path in directory.iterdir() if path.is_file()}
        write(directory/'report.json', summary)
        reports[key] = dict(path=key+'/report.json', sha256=sha(directory/'report.json'), status=summary['status'], groups=summary.get('groups'))
        print(json.dumps(dict(case=key, status=summary['status'], training_paths=len(split['training']),
            validation_paths=len(split['validation']))), flush=True)
        del packet, split
    if sha(output/'protocol-frozen.json') != protocol_hash:
        raise ValueError('prospective validation protocol changed')
    for path, digest in checked.items():
        if sha(path) != digest:
            raise ValueError('source evidence or validation producer changed: '+path)
    output_bindings = verify_output_bindings(output, reports)
    complete = [row['groups'] for row in reports.values() if row['status'] == 'complete']
    aggregate = {group: {model: {metric: float(np.mean([row[group][model][metric] for row in complete]))
        for metric in ('nll', 'mse')} for model in ('full', 'block')}
        for group in ('joint', 'leave_one', 'contiguous', 'parity')} if complete else None
    write(output/'report.json', dict(status='complete', cases=reports, policy=POLICY,
        equal_case_group_means=aggregate, completed_cases=len(complete), protocol_sha256=protocol_hash,
        input_and_producer_bindings=checked, original_sources_bound=12*49,
        verified_output_bindings=output_bindings,
        archived_covariance_used=False, no_native_output_or_noise_bound_claim=True,
        elapsed_seconds=time.monotonic()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=ROOT/'work/regression/v19-diagnostics/independent-grain-v1/results')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
