"""Source-bound, fixed-screen paired diagnostics; never a renderer or gate.

Witness geometry for all twelve cases is frozen before local fits or nuisance
scores. Only original observations cross the fixture facade. Prior artwork,
query truth and error maps are not inputs to this probe.
"""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.audit_regression import bind_hash
from probes.diagnose_profile_contexts import _frozen_suite
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.v15_scene_pipeline import observation_hash


SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
POLICY = dict(schema='paired_original_diagnostic_v1', witnesses_per_pair=128,
    source_pairs='all adjacent same-art source IDs with nonzero integer movement',
    selection='row-major evenly spaced visible finite-canvas intersection',
    context='union of exact target BGR context source IDs at both canonical texels',
    control_search_offsets=512, maximum_controls=16,
    control_background='recipient original B, not translated control B',
    control_hypotheses=dict(opaque=dict(alpha=1., premultiplied_bgr=[128.]*3),
        fractional=dict(alpha=.5, premultiplied_bgr=[64.]*3)),
    output_modified=False, hypothesis_winner_selected=False)
PRODUCERS = ('probes/probe_paired_sources.py', 'probes/paired_source_diagnostic.py',
    'probes/paired_source_grain.py', 'eval/test_paired_source_probe.py',
    'eval/test_paired_source_diagnostic.py', 'eval/test_paired_source_grain.py',
    'eval/test_v19_paired_controls.py', 'probes/source_context_diagnostic.py',
    'probes/diagnose_profile_contexts.py', 'probes/run_regression.py',
    'probes/audit_regression.py', 'probes/regression_profile_stage.py',
    'tools/layered.py')


def write(path, value):
    """Publish a new diagnostic document without replacing earlier evidence."""
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def save_arrays(path, **values):
    """Write a new finite packet archive and return its file binding."""
    path = Path(path)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **values)
    return dict(path=path.name, sha256=sha(path))


def integer_translation(matrix):
    """Require the declared whole-pixel translation geometry without rounding."""
    matrix = np.asarray(matrix)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('finite integer translation required')
    return matrix[:2, 2].astype(np.int64)


def canvas_mask(screen_shape, local_shape, translation):
    """Return finite-canvas coverage, including viewport truncation."""
    h, w = screen_shape
    lh, lw = local_shape
    dx, dy = map(int, translation)
    mask = np.zeros((h, w), bool)
    x0, x1, y0, y1 = max(0, dx), min(w, dx+lw), max(0, dy), min(h, dy+lh)
    if x0 < x1 and y0 < y1:
        mask[y0:y1, x0:x1] = True
    return mask


def select_witnesses(previous, current, local_shape, *, maximum=128):
    """Select positions from geometry/visibility only; do not read image colors."""
    if (type(maximum) is not int or maximum < 1
            or previous.unoccluded.dtype != bool or current.unoccluded.dtype != bool
            or previous.unoccluded.shape != current.unoccluded.shape):
        raise ValueError('matching boolean visibility and positive sample count required')
    p, q = integer_translation(previous.local_to_screen), integer_translation(current.local_to_screen)
    if current.source_id != previous.source_id+1:
        raise ValueError('adjacent chronological sources required')
    if previous.drawing_id != current.drawing_id or np.array_equal(p, q):
        return np.empty((0, 2), np.int64), 0
    shape = current.unoccluded.shape
    eligible = (previous.unoccluded & current.unoccluded
        & canvas_mask(shape, local_shape, p) & canvas_mask(shape, local_shape, q))
    flat = np.flatnonzero(eligible)
    count = len(flat)
    if count > maximum:
        flat = flat[np.linspace(0, count-1, maximum, dtype=np.int64)]
    y, x = np.unravel_index(flat, shape)
    return np.column_stack((x, y)).astype(np.int64), count


def plan_case(case, meta, output):
    """Fingerprint originals and freeze one deterministic witness registry."""
    ids = np.asarray(case.source_ids, np.int64)
    if not np.array_equal(ids, np.arange(49)):
        raise ValueError('standing pack requires all49 chronological source observations')
    hashes, translations, identities, rows = {}, [], [], []
    selected, source_indices, target_indices, canonicals = [], [], [], []
    previous = None
    for index in ids:
        obs = case.source_observation(int(index))
        digest = observation_hash(obs)
        if (obs.source_id != index or digest != meta['source_hashes'][str(index)]
                or obs.unoccluded.shape != tuple(case.screen_shape)):
            raise ValueError('original source or screen geometry changed')
        hashes[str(index)] = digest
        translation = integer_translation(obs.local_to_screen)
        translations.append(translation)
        identities.append(obs.drawing_id)
        if previous is not None:
            xy, population = select_witnesses(previous, obs, case.local_shape,
                maximum=POLICY['witnesses_per_pair'])
            rows.append(dict(source_id=int(index)-1, target_id=int(index),
                same_art=previous.drawing_id == obs.drawing_id,
                relative_translation=(translation-translations[-2]).tolist(),
                eligible_screen_pixels=population, selected=len(xy)))
            selected.extend(xy)
            source_indices.extend([int(index)-1]*len(xy))
            target_indices.extend([int(index)]*len(xy))
            canonicals.extend(np.stack((xy-translation, xy-translations[-2]), axis=1))
        previous = obs
    arrays = dict(source_ids=ids, drawing_ids=np.asarray(identities),
        translations=np.asarray(translations), screen_xy=np.asarray(selected, np.int64).reshape(-1, 2),
        canonical_xy=np.asarray(canonicals, np.int64).reshape(-1, 2, 2),
        source_indices=np.asarray(source_indices, np.int64), target_indices=np.asarray(target_indices, np.int64))
    binding = save_arrays(output/'witnesses.npz', **arrays)
    report = dict(status='geometry_frozen_before_local_fit', case=meta['key'],
        policy=POLICY, source_hashes=hashes, local_shape=list(case.local_shape),
        screen_shape=list(case.screen_shape), pairs=rows, witnesses=len(selected),
        registry=binding, selection_uses_artwork_or_quality=False)
    write(output/'plan.json', report)
    return report


def extract_sources(case, meta, registry):
    """Reconstruct selected B/I and certified null residuals from hashed originals.

    Covered or occluded RGB is never stored in the nuisance residual stack.
    Original visibility, including drawing identity, is independent of later
    correction availability and remains the input to context exclusion.
    """
    canonical = registry['canonical_xy']
    translations = registry['translations']
    xy = canonical[:, :, None, :]+translations[None, None, :, :]
    n, _, times, _ = xy.shape
    b, image = np.zeros((n, 2, times, 3)), np.zeros((n, 2, times, 3))
    visible = np.zeros((n, 2, times), bool)
    h, w = case.screen_shape
    residuals = np.zeros((times, h, w, 3), np.float32)
    known_bits = np.zeros((h, w), np.uint64)
    identity = registry['drawing_ids'][registry['target_indices']]
    hashes = {}
    for column, source_id in enumerate(registry['source_ids']):
        obs = case.source_observation(int(source_id))
        digest = observation_hash(obs)
        if (digest != meta['source_hashes'][str(source_id)]
                or not np.array_equal(integer_translation(obs.local_to_screen), translations[column])
                or obs.drawing_id != registry['drawing_ids'][column]):
            raise ValueError('source packet differs from frozen geometry or original RGB')
        hashes[str(source_id)] = digest
        sx, sy = xy[:, :, column, 0], xy[:, :, column, 1]
        inside = ((sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
            & (identity == obs.drawing_id)[:, None])
        point, side = np.nonzero(inside)
        valid = obs.unoccluded[sy[point, side], sx[point, side]]
        point, side = point[valid], side[valid]
        px, py = sx[point, side], sy[point, side]
        visible[point, side, column] = True
        b[point, side, column] = obs.background[py, px]
        image[point, side, column] = obs.image[py, px]
        null = obs.unoccluded & ~canvas_mask((h, w), case.local_shape, translations[column])
        residuals[column, null] = obs.image[null]-obs.background[null]
        known_bits |= null.astype(np.uint64) << int(column)
    return dict(background=b, original=image, visible=visible, screen_paths=xy,
        null_residuals=residuals, known_bits=known_bits, source_hashes=hashes)


def load_registry(directory, plan):
    """Load only a hash-matching frozen geometry archive."""
    path = directory/plan['registry']['path']
    if sha(path) != plan['registry']['sha256']:
        raise ValueError('witness registry changed after freeze')
    with np.load(path, allow_pickle=False) as packet:
        return {name: packet[name] for name in packet.files}


def metric_and_clean(meta, checked):
    """Read source-calibrated metric metadata, never fitted artwork arrays."""
    from probes.run_regression import zero_noise_contract
    cache_path = Path(meta['upstream_cache']['current'])
    cache = read(cache_path)
    bind_hash(checked, cache_path, sha(cache_path))
    calibration_item = cache['files']['calibration']
    calibration_path = cache_path.parent/calibration_item['path']
    bind_hash(checked, calibration_path, calibration_item['sha256'])
    calibration = read(calibration_path)
    # This archived empirical metric is fixed, not cross-fitted with the new bands.
    from cadence.noise_calibration import NoiseCalibration
    from cadence.covariance_integer_drawing import CovarianceIntegerConfig, _precision
    values = dict(calibration)
    for key in ('bgr_covariance', 'bgr_sigma'):
        values[key] = np.asarray(values[key], np.float64)
    model = NoiseCalibration(**{key: values[key] for key in NoiseCalibration.__dataclass_fields__})
    precision, _ = _precision(model, CovarianceIntegerConfig())
    return precision, zero_noise_contract(meta, calibration), calibration


def diagnostic_summary(result):
    """Count fixed hypothesis comparisons without choosing an update or winner."""
    counts = Counter()
    for point in result['points']:
        if point['status'] != 'available':
            continue
        combos = point['combinations']
        for name in ('FO', 'OF', 'FF'):
            difference = combos[name]['difference_from_OO']
            allowance = combos[name]['difference_arithmetic_allowance']
            direction = 'lower' if difference < -allowance else 'higher' if difference > allowance else 'unresolved'
            counts[name+'_paired_loss_'+direction+'_than_OO'] += 1
        donor = point['sides']['donor']['fits']
        allowances = [2*np.sqrt(value['endpoint_sse'])*value['endpoint_prediction_metric_radius']
            +value['endpoint_prediction_metric_radius']**2 for value in donor.values()]
        better = donor['profile']['endpoint_sse'] < donor['opaque']['endpoint_sse']-sum(allowances)
        worse = combos['OF']['difference_from_OO'] > combos['OF']['difference_arithmetic_allowance']
        counts['donor_endpoint_better_but_OF_paired_worse'] += int(better and worse)
    return dict(**result['summary'], fixed_comparisons=dict(counts),
        statistical_confidence_claimed=False, winner_selected=False)


def _score_control_batch(registry, background, visible, excluded, precision, witnesses,
                         null_values, mean, available):
    from probes.paired_source_diagnostic import analyze_paired_sources
    count = len(witnesses)
    losses = np.zeros((2, 2, count, 4))
    allowances = np.zeros_like(losses)
    valid = np.zeros((2, 2, count), bool)
    alphas = np.zeros((2, 2, count, 2))
    summaries = {}
    combo_order = ('OO', 'FO', 'OF', 'FF')
    for h, (name, hypothesis) in enumerate(POLICY['control_hypotheses'].items()):
        # The original B design stays attached to every transported null trajectory.
        clean = np.asarray(hypothesis['premultiplied_bgr'])+(1-hypothesis['alpha'])*background[witnesses]
        for mode, label in enumerate(('raw', 'conditioned')):
            data = clean+null_values-(mean if mode else 0)
            result = analyze_paired_sources(background[witnesses], data, visible[witnesses], precision,
                source_ids=registry['source_ids'], drawing_ids=registry['drawing_ids'],
                source_indices=registry['source_indices'][witnesses],
                target_indices=registry['target_indices'][witnesses], held_excluded=excluded[witnesses],
                correction_available=available if mode else np.ones(available.shape, bool))
            summaries[name+'-'+label] = diagnostic_summary(result)
            for index, point in enumerate(result['points']):
                if point['status'] != 'available':
                    continue
                valid[h, mode, index] = True
                for c, combo in enumerate(combo_order):
                    losses[h, mode, index, c] = point['combinations'][combo]['paired_sse']
                    allowances[h, mode, index, c] = point['combinations'][combo]['arithmetic_allowance']
                alphas[h, mode, index] = [point['sides'][side]['fits']['profile']['alpha'] for side in ('query', 'donor')]
    return dict(losses=losses, allowances=allowances, available=valid, profile_alpha=alphas), summaries


def analyze_case(case, meta, directory, registry, checked):
    """Evaluate raw and fold-conditioned pairs plus separately labeled null controls."""
    from probes.paired_source_diagnostic import analyze_paired_sources, compute_held_exclusion
    from probes.paired_source_grain import PairedSourceGrain
    start = time.monotonic()
    packet = extract_sources(case, meta, registry)
    precision, clean, calibration = metric_and_clean(meta, checked)
    b, original, visible = packet['background'], packet['original'], packet['visible']
    n = len(b)
    args = dict(source_ids=registry['source_ids'], drawing_ids=registry['drawing_ids'],
        source_indices=registry['source_indices'], target_indices=registry['target_indices'])
    exclusions = compute_held_exclusion(b, visible, **args)
    excluded = exclusions['held_excluded']
    source_binding = save_arrays(directory/'source-packets.npz', **registry,
        background=b, original=original, visible=visible, held_excluded=excluded,
        source_evidence_available=exclusions['source_evidence_available'], precision=precision)
    raw = analyze_paired_sources(b, original, visible, precision, held_excluded=excluded,
        correction_available=np.ones(visible.shape, bool), **args)
    raw['input_semantics'] = 'uncorrected original-source proxy; not clean output error'
    write(directory/'raw-pairs.json', raw)
    provenance = json.dumps(dict(condition=meta['condition'], calibration_status=calibration['status'],
        confirmed_zero_covariance=clean, source_hashes=meta['source_hashes']), sort_keys=True)
    model = PairedSourceGrain(packet['null_residuals'], packet['known_bits'],
        source_ids=registry['source_ids'], translations=registry['translations'], precision=precision,
        zero_noise_confirmed=clean, zero_noise_provenance=provenance if clean else None)
    model_binding = save_arrays(directory/'nuisance-calibration.npz', mean=model.mean,
        covariance=model.covariance, training_xy=model.training_xy, validation_xy=model.validation_xy,
        known_bits=packet['known_bits'], precision=precision)
    write(directory/'nuisance-calibration.json', model.calibration_report)
    means, correction = np.zeros_like(original), np.zeros_like(visible)
    donor_bits, reasons = np.zeros(visible.shape, np.uint64), np.zeros(visible.shape, np.int8)
    modeled_energy, modeled_available = np.zeros(n), np.zeros(n, bool)
    controls, operators, control_summaries = [], {}, {}
    control_chunk_files, queue = [], []

    def flush_controls():
        if not queue:
            return
        witnesses = np.concatenate([np.full(len(item['offsets_xy']), index, np.int64) for index, item in queue])
        offsets = np.concatenate([item['offsets_xy'] for _, item in queue])
        values, mu, available = (np.concatenate([item[name] for _, item in queue])
            for name in ('null_values', 'mean', 'available'))
        scored, summaries = _score_control_batch(registry, b, visible, excluded, precision,
            witnesses, values, mu, available)
        for name, summary in summaries.items():
            target = control_summaries.setdefault(name, dict(pairs=0, available=0, unavailable=0,
                fitted_local_profiles=0, unavailable_reasons=Counter(), fixed_comparisons=Counter()))
            for field in ('pairs', 'available', 'unavailable', 'fitted_local_profiles'):
                target[field] += summary[field]
            for field in ('unavailable_reasons', 'fixed_comparisons'):
                target[field].update(summary[field])
        binding = save_arrays(directory/('controls-%04d.npz' % len(control_chunk_files)),
            witness_indices=witnesses, offsets_xy=offsets, null_values=values, mean=mu,
            correction_available=available, **scored)
        control_chunk_files.append(binding)
        queue.clear()

    for index in range(n):
        if not exclusions['source_evidence_available'][index]:
            controls.append(dict(witness_index=index, status='source_evidence_unavailable', matched_controls=0))
            continue
        held = registry['source_ids'][excluded[index]].tolist()
        predicted = model.predict_paths(packet['screen_paths'][index], visible[index], held_source_ids=held)
        means[index], correction[index] = predicted['mean'], predicted['available']
        donor_bits[index], reasons[index] = predicted['donor_bits'], predicted['reasons']
        operators.update(predicted['operator_reports'])
        innovation = model.paired_innovation_model(predicted,
            first=(0, int(registry['target_indices'][index])), second=(1, int(registry['source_indices'][index])))
        if innovation['available']:
            modeled_energy[index], modeled_available[index] = innovation['weighted_energy'], True
        # Control fitting is unavailable on the same rank-deficient B design.
        # This skip depends on input geometry/contrast, never on a loss preference.
        if raw['points'][index]['status'] != 'available':
            controls.append(dict(witness_index=index, status='local_fit_unavailable', matched_controls=0))
            continue
        control = model.matched_controls(packet['screen_paths'][index], visible[index],
            held_source_ids=held, packet=predicted)
        controls.append(dict(witness_index=index, **{name: control[name] for name in
            ('status', 'geometry_candidate_count', 'candidates_tested', 'matched_controls',
             'complete_corrected_controls')}))
        if control['matched_controls']:
            queue.append((index, control))
        if sum(len(item['offsets_xy']) for _, item in queue) >= 512:
            flush_controls()
        if index % 256 == 0:
            print(json.dumps(dict(case=meta['key'], stage='paired_grain', witness=index, witnesses=n)), flush=True)
    flush_controls()
    conditioned = analyze_paired_sources(b, original-means, visible, precision,
        held_excluded=excluded, correction_available=correction, **args)
    conditioned['input_semantics'] = 'fold-restricted conditional means; remaining innovation and fixed empirical metric are not heldout truth'
    write(directory/'conditioned-pairs.json', conditioned)
    correction_binding = save_arrays(directory/'fold-corrections.npz', mean=means, available=correction,
        donor_bits=donor_bits, reasons=reasons, modeled_pair_energy=modeled_energy,
        modeled_pair_available=modeled_available)
    write(directory/'operators.json', dict(operators=operators, covered_residuals_read=False))
    write(directory/'matched-controls.json', dict(witnesses=controls, score_summaries=control_summaries,
        control_files=control_chunk_files, original_background_design_preserved=True,
        hypothesis_order=list(POLICY['control_hypotheses']), modes=['raw', 'conditioned'],
        combinations=['OO', 'FO', 'OF', 'FF'], validity_masks_required=True,
        stationarity_assumed=True, independent_sample_count=None, output_modified=False))
    result = dict(status='complete', case=meta['key'], witnesses=n,
        raw=diagnostic_summary(raw), conditioned=diagnostic_summary(conditioned),
        grain_calibration_status=model.calibration_report['status'], clean_confirmed=clean,
        original_sources_verified=len(packet['source_hashes']),
        source_packets=source_binding, nuisance_calibration=model_binding, correction=correction_binding,
        control_statuses=dict(Counter(row['status'] for row in controls)),
        matched_controls=sum(row['matched_controls'] for row in controls),
        control_score_summaries=control_summaries, control_chunks=control_chunk_files,
        output_modified=False, source_truth_or_error_map_access=False,
        elapsed_seconds=time.monotonic()-start)
    result['files'] = {path.name: sha(path) for path in directory.iterdir() if path.is_file()}
    write(directory/'report.json', result)
    return result


def run(args):
    """Freeze the entire geometry sample before evaluating any paired fit."""
    from eval.regression_fixture import make_regression_case
    start = time.monotonic()
    marker, cases, checked = _frozen_suite(args.run.resolve())
    expected = {scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain')}
    if set(cases) != expected:
        raise ValueError('all twelve standing cases required')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    producers = {}
    for name in PRODUCERS:
        path = ROOT/name
        digest = sha(path)
        bind_hash(checked, path, digest)
        snapshot = out/'producers'/name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open('xb') as stream:
            stream.write(path.read_bytes())
        bind_hash(checked, snapshot, digest)
        producers[name] = digest
    write(out/'inputs-frozen.json', dict(source_run=str(args.run.resolve()), policy=POLICY,
        source_fit_marker_sha256=sha(args.run/'all-fits-frozen.json'), producers=producers,
        no_query_truth_or_error_map_reads=True, numerical_candidate_modified=False))
    bind_hash(checked, out/'inputs-frozen.json', sha(out/'inputs-frozen.json'))
    plans = {}
    for key, (_, meta) in sorted(cases.items()):
        directory = out/key
        directory.mkdir()
        case = source_only(make_regression_case(**meta['fixture_kwargs']))
        plan = plan_case(case, meta, directory)
        plans[key] = dict(path=key+'/plan.json', sha256=sha(directory/'plan.json'),
            witnesses=plan['witnesses'], source_hashes=plan['source_hashes'])
        bind_hash(checked, directory/'plan.json', plans[key]['sha256'])
        bind_hash(checked, directory/plan['registry']['path'], plan['registry']['sha256'])
        print(json.dumps(dict(case=key, stage='geometry_frozen', witnesses=plan['witnesses'])), flush=True)
        del case
        gc.collect()
    for scene in SCENES:
        clean = read(out/(scene+'-clean')/'plan.json')
        grain = read(out/(scene+'-grain')/'plan.json')
        left, right = load_registry(out/(scene+'-clean'), clean), load_registry(out/(scene+'-grain'), grain)
        if set(left) != set(right) or any(not np.array_equal(left[k], right[k]) for k in left):
            raise ValueError('clean/grain source geometry selected different witnesses')
    write(out/'witnesses-frozen.json', dict(status='complete', cases=plans,
        all_twelve_witness_sets_fixed_before_fitting=True, policy=POLICY))
    bind_hash(checked, out/'witnesses-frozen.json', sha(out/'witnesses-frozen.json'))
    if args.plan_only:
        for path, digest in checked.items():
            if sha(path) != digest:
                raise ValueError('producer or source binding changed')
        write(out/'report.json', dict(status='geometry_only_complete', cases=plans,
            bound_files=checked, elapsed_seconds=time.monotonic()-start,
            local_fits_evaluated=False, original_source_hashes_verified=588))
        return
    results = {}
    for key, (_, meta) in sorted(cases.items()):
        directory = out/key
        plan_path = directory/'plan.json'
        if sha(plan_path) != plans[key]['sha256']:
            raise ValueError('case plan changed after global witness freeze')
        plan = read(plan_path)
        registry = load_registry(directory, plan)
        case = source_only(make_regression_case(**meta['fixture_kwargs']))
        result = analyze_case(case, meta, directory, registry, checked)
        results[key] = dict(path=key+'/report.json', sha256=sha(directory/'report.json'),
            witnesses=result['witnesses'], raw=result['raw'], conditioned=result['conditioned'],
            matched_controls=result['matched_controls'], grain_calibration_status=result['grain_calibration_status'])
        for name, digest in result['files'].items():
            bind_hash(checked, directory/name, digest)
        bind_hash(checked, directory/'report.json', results[key]['sha256'])
        print(json.dumps(dict(case=key, stage='complete', raw=result['raw']['available'],
            conditioned=result['conditioned']['available'], controls=result['matched_controls'])), flush=True)
        del case, registry
        gc.collect()
    for path, digest in checked.items():
        if sha(path) != digest:
            raise ValueError('bound source or producer changed during diagnostic: '+path)
    write(out/'report.json', dict(status='complete', cases=results, policy=POLICY,
        bound_files=checked, producers=producers, source_run=str(args.run.resolve()),
        original_source_hashes_verified=588, original_source_extraction_hashes_verified=588,
        witnesses=sum(row['witnesses'] for row in results.values()),
        local_fits_evaluated=True, output_modified=False, elapsed_seconds=time.monotonic()-start,
        limitation='Original-pair local hypothesis diagnosis, not full-pipeline cross-validation, a native candidate, or an artifact-free certificate'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    run(parser.parse_args())
