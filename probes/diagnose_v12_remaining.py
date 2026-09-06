"""Post-fit grain-availability and alpha-conditioning diagnosis, not a fitter."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_complexity import arrays, fixture
from probes.audit_v11_conditioned_grain import read, sha, write
from probes.probe_hd_drawing import _observation_hash


def key(identity, xy):
    return f'{identity}:{int(xy[0])}:{int(xy[1])}'


def distribution(values):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    return dict(count=int(len(values)), finite=int(len(finite)),
        minimum=float(finite.min()) if len(finite) else None,
        median=float(np.median(finite)) if len(finite) else None,
        maximum=float(finite.max()) if len(finite) else None)


def quadratic(values, precision):
    return np.einsum('...i,ij,...j->...', values, precision, values)


def summarize(records, precision):
    b = np.asarray([r['background'] for r in records], float)
    grain = np.asarray([r['oracle_grain'] for r in records], float)
    predicted = np.asarray([r['predicted_mean'] for r in records], float)
    noise = grain-predicted
    centered_b = b-b.mean(axis=0)
    centered_noise = noise-noise.mean(axis=0)
    excitation = float(quadratic(centered_b, precision).sum())
    correlation = float(np.einsum('ni,ij,nj->', centered_b, precision, centered_noise))
    availability = sum(r['prediction_available'] for r in records)
    raw_energy = float(quadratic(grain, precision).sum())
    residual_energy = float(quadratic(noise, precision).sum())
    budget_energy = float(sum(r['declared_energy'] for r in records))
    return dict(views=len(records), accepted_views=availability, unavailable_views=len(records)-availability,
        availability='all_accepted' if availability == len(records) else 'all_unavailable' if availability == 0 else 'mixed',
        background_min=b.min(axis=0).tolist(), background_max=b.max(axis=0).tolist(),
        background_max_channel_span=float(np.ptp(b, axis=0).max()),
        background_weighted_excitation=excitation,
        excitation_over_declared_energy=excitation/budget_energy if budget_energy > 0 else None,
        original_grain_energy=raw_energy, corrected_grain_energy=residual_energy,
        corrected_over_original_energy=residual_energy/raw_energy if raw_energy > 0 else None,
        corrected_over_declared_energy=residual_energy/budget_energy if budget_energy > 0 else None,
        original_grain_bgr_rms=np.sqrt(np.mean(grain*grain, axis=0)).tolist(),
        corrected_grain_bgr_rms=np.sqrt(np.mean(noise*noise, axis=0)).tolist(),
        corrected_grain_bgr_mean=noise.mean(axis=0).tolist(),
        declared_noise_energy=budget_energy,
        centered_background_residual_cross_term=correlation,
        unconstrained_alpha_shift_from_residual=-correlation/excitation if excitation > 0 else None)


def aggregate(points):
    return dict(points=len(points), availability=dict(Counter(p['availability'] for p in points)),
        views=distribution([p['views'] for p in points]),
        accepted_source_equations=sum(p['accepted_views'] for p in points),
        unavailable_source_equations=sum(p['unavailable_views'] for p in points),
        background_span=distribution([p['background_max_channel_span'] for p in points]),
        background_excitation=distribution([p['background_weighted_excitation'] for p in points]),
        excitation_over_declared_energy=distribution([p['excitation_over_declared_energy'] or 0 for p in points]),
        corrected_over_declared_energy=distribution([p['corrected_over_declared_energy'] or 0 for p in points]),
        corrected_over_original_energy=distribution([p['corrected_over_original_energy'] or 0 for p in points]),
        corrected_actual_energy=sum(p['corrected_grain_energy'] for p in points),
        original_actual_energy=sum(p['original_grain_energy'] for p in points),
        declared_energy=sum(p['declared_noise_energy'] for p in points))


def run(args):
    if args.out.exists():
        raise ValueError('fresh output directory required')
    marker = read(args.run/'all-fits-frozen.json')
    assert marker['all_candidates_fixed_before_any_oracle_scoring']
    material_path = args.audit/'material-audit.json'
    material = read(material_path)
    assert material['freeze_sha256'] == sha(args.run/'all-fits-frozen.json')
    fit = read(args.run/'grain/fit-frozen.json')
    conditioned = read(args.conditioned/'grain/fit-frozen.json')
    assert fit['source_hashes'] == conditioned['source_hashes']
    bindings = {}
    for path, expected in material['candidate_files_verified'].items():
        assert sha(path) == expected
        bindings[path] = expected
    for item in conditioned['files'].values():
        path = args.conditioned/'grain'/item['path']
        assert sha(path) == item['sha256']
        bindings[str(path)] = item['sha256']
    for name, expected in marker['producers'].items():
        assert sha(ROOT/name) == expected
        assert sha(args.run/'producers'/name) == expected
        bindings[str(ROOT/name)] = expected
    args.out.mkdir(parents=True)
    current = arrays(args.run/'grain', fit, '')
    independent = arrays(args.conditioned/'grain', conditioned, 'independent-')
    model_path = args.conditioned/'grain'/conditioned['files']['grain-model']['path']
    with np.load(model_path, allow_pickle=False) as archive:
        predictions = archive['predictions']
        patterns, availability = archive['pattern_ids'], archive['available_by_pattern']
        energy = archive['energy_by_pattern']
    model_report = read(args.conditioned/'grain'/conditioned['files']['grain-model-report']['path'])
    assert model_report['source_ids'] == list(range(49))
    precision = np.asarray(conditioned['drawings']['a']['report']['precision'])
    case = fixture(conditioned)
    error_rows = material['error_pixels']
    query_keys = {key(row['drawing_id'], row['query_local_xy']) for row in error_rows}
    donor_keys = {key(row['drawing_id'], row['donor_local_xy']) for row in error_rows
                  if 0 <= row['donor_local_xy'][0] < case.local_shape[1] and 0 <= row['donor_local_xy'][1] < case.local_shape[0]}
    points = {name: dict(identity=name.split(':')[0], xy=list(map(int, name.split(':')[1:])), sources=[])
              for name in sorted(query_keys | donor_keys)}
    controls = []
    for identity in ('a', 'b'):
        eligible = current[identity]['supported'].copy()
        for name in query_keys:
            if name.startswith(identity+':'):
                _, x, y = name.split(':')
                eligible[int(y), int(x)] = False
        indices = np.flatnonzero(eligible)
        for index in indices[np.linspace(0, len(indices)-1, 256, dtype=int)]:
            y, x = np.unravel_index(index, case.local_shape)
            name = key(identity, (x, y))
            controls.append(name)
            points.setdefault(name, dict(identity=identity, xy=[int(x), int(y)], sources=[]))
    grouped = {identity: [name for name in points if name.startswith(identity+':')] for identity in ('a', 'b')}
    front_p, front_a = case.truth._occluder
    for source_id in range(49):
        source = case.source_observation(source_id)
        assert _observation_hash(source) == fit['source_hashes'][str(source_id)]
        identity = source.drawing_id
        names = grouped[identity]
        local = np.asarray([points[name]['xy'] for name in names], int)
        screen = local+case.source_local_to_screen(source_id)[:2, 2].astype(int)
        for name, (lx, ly), (sx, sy) in zip(names, local, screen, strict=True):
            if not (0 <= sx < case.screen_shape[1] and 0 <= sy < case.screen_shape[0] and source.unoccluded[sy, sx]):
                continue
            background = source.background[sy, sx]
            oracle = case.truth.premultiplied[identity][ly, lx]+(1-case.truth.alpha[identity][ly, lx])*background
            oracle = front_p[sy, sx]+(1-front_a[sy, sx])*oracle
            pattern = int(patterns[sy, sx])
            points[name]['sources'].append(dict(source_id=source_id, screen_xy=[int(sx), int(sy)],
                background=background.tolist(), oracle_grain=(source.image[sy, sx].astype(float)-oracle).tolist(),
                predicted_mean=predictions[source_id, sy, sx].tolist(),
                prediction_available=bool(availability[pattern, source_id]), pattern_id=pattern,
                declared_energy=float(energy[pattern, source_id])))
    del predictions
    diagnostic_keys = ('state', 'noise_energy_sum', 'continuous_sse', 'endpoint_sse', 'raw_endpoint_excess',
        'allowance', 'effective_endpoint_allowance', 'complexity_charge', 'admissible')
    diagnostics = {}
    for identity in ('a', 'b'):
        with np.load(args.run/'grain'/fit['files']['diagnostics-'+identity]['path']) as archive:
            diagnostics[identity] = {k: archive[k] for k in diagnostic_keys}
    for name, point in points.items():
        identity, (x, y) = point['identity'], point['xy']
        assert len(point['sources']) == int(current[identity]['observation_count'][y, x])
        point.update(summarize(point['sources'], precision))
        alpha = float(case.truth.alpha[identity][y, x])
        point.update(oracle_alpha=alpha, oracle_material='transparent' if alpha == 0 else 'opaque' if alpha == 1 else 'fractional',
            current_alpha=float(current[identity]['alpha'][y, x]), independent_alpha=float(independent[identity]['alpha'][y, x]),
            current_premultiplied=current[identity]['premultiplied'][y, x].tolist(),
            independent_premultiplied=independent[identity]['premultiplied'][y, x].tolist(),
            oracle_premultiplied=case.truth.premultiplied[identity][y, x].tolist(),
            diagnostics={k: value[y, x].tolist() for k, value in diagnostics[identity].items()})
        assert np.isclose(point['declared_noise_energy'], point['diagnostics']['noise_energy_sum'], rtol=1e-12, atol=1e-12)
    class_summaries = {category: aggregate([points[key(row['drawing_id'], row['query_local_xy'])]
                      for row in error_rows if row['query_material'] == category])
                      for category in ('transparent', 'opaque', 'fractional')}
    selected = {}
    for category in class_summaries:
        selected[category] = sorted((row for row in error_rows if row['query_material'] == category),
                                    key=lambda row: row['max_error'], reverse=True)[:5]
    user = read(args.user_audit/'diagnosis.json')
    for region_name, region in user['records'].items():
        x, y, w, h = region['screenshot_region_xywh']
        selected[region_name+'_remnants'] = sorted((row for row in error_rows
            if row['output_index'] == region['output_index'] and x <= row['screen_xy'][0] < x+w
            and y <= row['screen_xy'][1] < y+h), key=lambda row: row['max_error'], reverse=True)
    representatives = {group: [dict(error=row,
        query=points[key(row['drawing_id'], row['query_local_xy'])],
        donor=points.get(key(row['drawing_id'], row['donor_local_xy']))) for row in rows]
        for group, rows in selected.items()}
    summary = dict(status='complete', producer_sha256=sha(__file__), verified_files=bindings,
        material_audit_sha256=sha(material_path), source_fingerprints_all49_verified=True,
        precision=precision.tolist(), pixel_frame_classes=class_summaries,
        unique_error_queries=aggregate([points[name] for name in sorted(query_keys)]),
        evenly_spaced_supported_nonerror_controls=aggregate([points[name] for name in controls]),
        representative_groups=representatives,
        canonical_points={name: {k: v for k, v in point.items() if k != 'sources'} for name, point in points.items()},
        interpretation=dict(
            scope='post-freeze diagnosis only; no equations, model, donor, threshold or candidate changed',
            controls='256 equally spaced supported canonical non-error locations per drawing, selected after freeze for diagnosis',
            counts='source equations/trajectories, not independent samples; error class summaries count repeated output pixel-frames',
            excitation='sum (B-meanB)^T W (B-meanB), code-squared units using original GLS metric',
            alpha_shift='-sum (B-meanB)^T W (realized grain-prediction) / excitation; unconstrained scalar normal-equation bias, not a refit',
            energy_ratio='realized marginal quadratic energies, not a time-whitened or probabilistic certificate',
            available='source-only held-background validation accepted the pattern at that source; not true grain correctness',
            oracle='used only to measure realized prediction residual and classify frozen canonical material'))
    write(args.out/'report.json', summary)
    print(json.dumps({k: summary[k] for k in ('pixel_frame_classes', 'unique_error_queries', 'evenly_spaced_supported_nonerror_controls')}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--conditioned', type=Path, default=ROOT/'work/decomposition-v11/conditioned-grain-review')
    parser.add_argument('--audit', type=Path, default=ROOT/'work/decomposition-v11/complexity-independent-audit')
    parser.add_argument('--user-audit', type=Path, default=ROOT/'work/decomposition-v11/user-defect-audit')
    parser.add_argument('--out', type=Path, default=ROOT/'work/decomposition-v12/remaining-diagnosis')
    run(parser.parse_args())

