"""Frozen small controls for source-context RGB transfer, not RGBA recovery."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.contextual_color_transfer import register_context_observations, transfer_context
from cadence.inverse_drawing import CompositeObservation
from eval.color_line_fixture import make_color_line_case
from probes.probe_color_line_recovery import (aggregate_scores,
    covariance_adapter, fit_partition, novel_backgrounds, region_score)


PRODUCERS = ('probes/probe_color_line_recovery.py', 'eval/color_line_fixture.py',
    'cadence/integer_drawing.py', 'cadence/inverse_drawing.py', 'cadence/drawing_recovery.py',
    'cadence/sampling_operator.py', 'cadence/inverse_observability.py', 'cadence/noise_calibration.py',
    'cadence/covariance_integer_drawing.py', 'cadence/contextual_color_transfer.py',
    'probes/probe_contextual_color_transfer.py')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(array.dtype.str.encode() + str(array.shape).encode() + array.tobytes()).hexdigest()


def local_query(observation, shape):
    dx, dy = observation.local_to_screen[:2, 2].astype(int)
    h, w = observation.image.shape[:2]
    x0, x1, y0, y1 = max(0, -dx), min(shape[1], w-dx), max(0, -dy), min(shape[0], h-dy)
    background, visible = np.zeros((*shape, 3), np.float32), np.zeros(shape, bool)
    if x0 < x1 and y0 < y1:
        background[y0:y1, x0:x1] = observation.background[y0+dy:y1+dy, x0+dx:x1+dx]
        visible[y0:y1, x0:x1] = observation.unoccluded[y0+dy:y1+dy, x0+dx:x1+dx]
    return background, visible


def freeze_predictions(training, queries, out):
    """Only training measurements and supplied query contexts reach this API."""
    drawing, fit = fit_partition(training, adapter=covariance_adapter)
    evidence = register_context_observations(
        (CompositeObservation(**vars(o)) for o in training.observations), training.local_shape)
    frozen, arrays, predictions = [], {}, {}
    for name, (background, visible) in queries.items():
        gls = drawing.premultiplied + (1-drawing.alpha[..., None]) * background
        results = dict(gls=dict(image=gls, available=drawing.supported))
        for method, alpha in (('context_gls_alpha', drawing.alpha), ('context_minimax_alpha', None)):
            results[method] = transfer_context(evidence, background, alpha=alpha)
        predictions[name] = results
        for method, result in results.items():
            prefix = name + '__' + method
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    arrays[prefix + '__' + key] = value
            frozen.append(dict(query=name, method=method,
                image_sha256=array_hash(result['image']), available_sha256=array_hash(result['available']),
                background_sha256=array_hash(background), visible_sha256=array_hash(visible)))
    path = out / 'predictions.npz'
    np.savez_compressed(path, **arrays)
    document = dict(status='frozen_before_truth_scoring', fit=fit, predictions=frozen,
                    prediction_file=path.name, prediction_sha256=file_hash(path),
                    matte_support_unchanged=True, context_availability_is_not_matte_identifiability=True,
                    donor_selection='supplied backgrounds only; all singletons and same-art source pairs')
    (out / 'frozen.json').write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    return predictions, document


def run_case(case, out):
    out.mkdir()
    shape = case.training.local_shape
    queries = {f'heldout_{o.source_id}': local_query(o, shape) for o in case.heldout.observations}
    queries.update({f'novel_{name}': (b, np.ones(shape, bool)) for name, b in novel_backgrounds(shape).items()})
    predictions, frozen = freeze_predictions(case.training, queries, out)
    freeze_hash = file_hash(out / 'frozen.json')
    # Evaluation-only actual residuals, after all source choices and pixels freeze.
    donor_noise = {}
    for observation in case.training.observations:
        clean = case.truth.clean_at_source(observation.source_id)
        residual = observation.image.astype(np.float64) - clean
        dx, dy = observation.local_to_screen[:2, 2].astype(int)
        h, w = clean.shape[:2]
        x0, x1, y0, y1 = max(0, -dx), min(shape[1], w-dx), max(0, -dy), min(shape[0], h-dy)
        local = np.zeros((*shape, 3), np.float64)
        if x0 < x1 and y0 < y1:
            local[y0:y1, x0:x1] = residual[y0+dy:y1+dy, x0+dx:x1+dx]
        donor_noise[observation.source_id] = local
    scores = {}
    for name, (background, visible) in queries.items():
        reference = case.truth.premultiplied + (1-case.truth.alpha[..., None]) * background
        scores[name] = {}
        for method, prediction in predictions[name].items():
            row = region_score(reference, prediction['image'], prediction['available'], visible, 4.)
            if method != 'gls':
                known = visible & prediction['available']
                bound = prediction['alpha_only_bound'][known]
                row.update(alpha_only_bound_maximum=float(bound.max()) if bound.size else None,
                           alpha_only_bound_over4=int((bound > 4).sum()),
                           clipped_pixels=prediction['clipped_pixels'])
                noise = np.zeros((*shape, 3), np.float64)
                for source_id, residual in donor_noise.items():
                    weight = (prediction['first_weight'] * (prediction['first_source'] == source_id)
                        + (1-prediction['first_weight']) * (prediction['second_source'] == source_id))
                    noise += weight[..., None] * residual
                policy_reference = np.clip(reference.astype(np.float64) + noise, 0, 255).astype(np.float32)
                row['same_donor_noise_reference'] = region_score(policy_reference, prediction['image'],
                    prediction['available'], visible, 4.)
            scores[name][method] = row
    summaries = {group: {method: aggregate_scores([
        methods[method] for name, methods in scores.items() if name.startswith(group)])
        for method in ('gls', 'context_gls_alpha', 'context_minimax_alpha')}
        for group in ('heldout', 'novel')}
    policy_summaries = {group: {method: aggregate_scores([
        methods[method]['same_donor_noise_reference'] for name, methods in scores.items() if name.startswith(group)])
        for method in ('context_gls_alpha', 'context_minimax_alpha')}
        for group in ('heldout', 'novel')}
    if file_hash(out / 'frozen.json') != freeze_hash or file_hash(out / frozen['prediction_file']) != frozen['prediction_sha256']:
        raise RuntimeError('candidate artifacts changed during truth evaluation')
    report = dict(status='complete', case=case.name, summaries=summaries,
                  same_donor_noise_summaries=policy_summaries, queries=scores,
                  frozen_file='frozen.json', frozen_sha256=freeze_hash,
                  limitations=['Contexts, visibility, integer geometry and drawing identity remain supplied.',
                    'Context availability means an observed same-art pixel, not recovered matte support.',
                    'Source noise is convexly mixed and is not restored unchanged.',
                    'Evaluation-only same-donor-noise reference isolates signal error from transported source noise.',
                    'An alpha-only bound omits noise, context, visibility and registration errors.',
                    'The finite two-source pool is not the whole background convex hull.',
                    'No time interpolation, offscreen exposure selection or grain restoration is tested here.'])
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    producers = {}
    for name in PRODUCERS:
        source = ROOT / name
        target = args.out / 'producer' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        producers[name] = file_hash(source)
    results = []
    for noise, background in (('none', 'varying'), ('shared_bgr', 'varying'), ('independent_bgr', 'varying'),
                              ('none', 'weak'), ('shared_bgr', 'weak'), ('none', 'constant')):
        case = make_color_line_case(noise=noise, background=background)
        result = run_case(case, args.out / case.name)
        results.append(result)
        print(json.dumps(dict(case=case.name, summaries=result['summaries'])), flush=True)
    if any(file_hash(ROOT / name) != digest for name, digest in producers.items()):
        raise RuntimeError('producer changed during run')
    report = dict(status='complete', scope='small same-art context transfer component', producers=producers,
                  cases=results, seconds=time.perf_counter()-start)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
