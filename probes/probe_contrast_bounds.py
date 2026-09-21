"""Reproducible analytic V20 controls; no fixture truth or native fitting imports."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from probes.contrast_physical_model import PhysicalContrastModel
from probes.contrast_render_check import check_rendered_change


PRODUCERS = (
    'probes/contrast_bounds_protocol.md',
    'probes/probe_contrast_bounds.py',
    'probes/contrast_physical_model.py',
    'probes/contrast_linear_bounds.py',
    'probes/contrast_render_check.py',
    'eval/test_contrast_physical_model.py',
    'eval/test_contrast_linear_bounds.py',
    'eval/test_contrast_render_check.py',
    'eval/test_contrast_bound_controls.py',
    'probes/audit_contrast_controls.py',
    'eval/test_contrast_control_audit.py',
)


def _three(value):
    return np.full(3, value, np.float64)


def _model(keys, nuisance_bounds=None):
    return PhysicalContrastModel(keys, nuisance_bounds=nuisance_bounds,
        bound_provenance='analytic supplied inclusive bounds, not estimated from video')


def _observe(model, key, bg, value, error=0., nuisance=None):
    model.observe(key, _three(bg), _three(value), error_bound=_three(error),
                  nuisance_loadings=nuisance)


def _witness(model, values, nuisance=None):
    vector = model.witness({key: [p, p, p, alpha] for key, (p, alpha) in values.items()},
                           {key: _three(v) for key, v in (nuisance or {}).items()})
    if not model.contains(vector):
        raise AssertionError('analytic truth witness violates exact supplied constraints')
    return vector


def _record(records, name, model, expression, expected, *, witness=None, change=None):
    result = model.bounds(expression)
    if result['status'] != 'bounded' or not result['finite_interval']:
        raise AssertionError(name + ': expected finite bounded program')
    low, high = result['lower'], result['upper']
    expected_low, expected_high = map(Fraction, expected)
    for lo, hi in zip(low, high):
        if not Fraction.from_float(float(lo)) <= expected_low <= expected_high <= Fraction.from_float(float(hi)):
            raise AssertionError(name + ': outer bound misses analytic feasible endpoint')
        if max(abs(float(expected_low)-lo), abs(hi-float(expected_high))) > 1e-7:
            raise AssertionError(name + ': interval unexpectedly loose for this analytic program')
    item = dict(name=name, kind='physical_bounds', lower=low.tolist(), upper=high.tolist(),
        expected_lower=str(expected_low), expected_upper=str(expected_high),
        max_width=float(np.max(high-low)), numerically_feasible=result['numerically_feasible'],
        supplied_witness_verified=model.contains(witness) if witness is not None else False,
        observations=model.observation_count, bound_justification_verified=False,
        program=model.audit_snapshot(expression, witness), bound_result=result)
    if change is not None:
        source, old, new, expected_acceptance = change
        checked = check_rendered_change(_three(source), _three(old), _three(new), low, high)
        accepted = bool(checked.accepted)
        if accepted != expected_acceptance:
            raise AssertionError(name + ': unexpected rendered change decision')
        item['proposal'] = dict(source=source, old_difference=old,
            proposed_difference=new, accepted=accepted,
            renderer='float32(clip(float64(source)+float64(D),0,255))')
    records.append(item)
    return low, high


def run_controls():
    """Run the predeclared known-answer families without native or oracle inputs."""
    records = []
    a, b = ('art-0', 'a'), ('art-0', 'b')
    model = _model([a])
    _observe(model, a, 64, 96)
    witness = _witness(model, {a: (64, .5)})
    donor = model.composite(a, _three(64))
    query = model.composite(a, _three(128))
    _record(records, 'constant_background_observed_composite', model, donor,
        (96, 96), witness=witness)
    _record(records, 'constant_background_unseen_contrast', model,
        model.contrast(query, donor), (0, Fraction(10176, 191)), witness=witness,
        change=(96, 0, 32, False))

    model = _model([a])
    _observe(model, a, 0, 32)
    _observe(model, a, 128, 96)
    witness = _witness(model, {a: (32, .5)})
    contrast = model.contrast(model.composite(a, _three(64)), model.composite(a, _three(32)))
    _record(records, 'diverse_absolute_sources', model, contrast, (16, 16),
        witness=witness, change=(80, 0, 16, True))

    for independent, residual in ((False, 0.), (True, 0.), (False, 1.)):
        names = ('query_grain', 'donor_grain') if independent else ('shared_grain',)
        model = _model([a, b], {name: (_three(-4), _three(4)) for name in names})
        for key, value, noise in ((a, 120, names[0]), (b, 100, names[-1])):
            for bg in (0, 64):
                _observe(model, key, bg, value, error=residual, nuisance={noise: 1.})
        witness = _witness(model, {a: (120, 1), b: (100, 1)}, {name: 0 for name in names})
        query, donor = model.composite(a, _three(0)), model.composite(b, _three(0))
        name = ('independent_grain' if independent else 'shared_grain') + ('_residual' if residual else '')
        if not independent and not residual:
            qlo, qhi = _record(records, 'shared_grain_query_marginal', model, query,
                (116, 124), witness=witness)
            dlo, dhi = _record(records, 'shared_grain_donor_marginal', model, donor,
                (96, 104), witness=witness)
            product_interval = [float(np.min(qlo-dhi)), float(np.max(qhi-dlo))]
        expected = (12, 28) if independent else (18, 22) if residual else (20, 20)
        # A 35-code proposal is safe for shared [18,22], not independent [12,28].
        _record(records, name+'_contrast', model, model.contrast(query, donor), expected,
            witness=witness, change=(100, 0, 35, not independent))
        if not independent and not residual:
            records[-1]['separate_endpoint_product_interval'] = product_interval

    keys = [('art-0', str(i)) for i in range(4)]
    model = _model(keys)
    expressions = [model.composite(key, _three(0)) for key in keys]
    for query, donor in ((2, 0), (3, 1)):
        model.constrain(model.contrast(expressions[query], expressions[donor]),
                        _three(2), error_bound=_three(0))
    witness = _witness(model, {key: (100+i, 1) for i, key in enumerate(keys)})
    midpoint = model.contrast(expressions[1], expressions[0])
    _record(records, 'even_source_offset', model, model.contrast(expressions[2], expressions[0]),
        (2, 2), witness=witness)
    _record(records, 'odd_midpoint_unlinked', model, midpoint, (-253, 253), witness=witness,
        change=(100, 0, 1, False))
    _observe(model, keys[0], 0, 100)
    _record(records, 'odd_midpoint_one_absolute_anchor', model, midpoint,
        (-100, 153), witness=witness, change=(100, 0, 1, False))
    _observe(model, keys[1], 0, 101)
    _record(records, 'odd_midpoint_both_parities_anchored', model, midpoint,
        (1, 1), witness=witness, change=(100, 0, 1, True))

    redraw = ('art-1', 'a')
    model = _model([a, redraw])
    _observe(model, a, 0, 100)
    witness = _witness(model, {a: (100, 1), redraw: (120, 1)})
    expression = model.contrast(model.composite(redraw, _three(0)), model.composite(a, _three(0)))
    _record(records, 'redraw_identity_not_merged', model, expression, (-100, 155),
        witness=witness, change=(100, 0, 20, False))

    model = _model([a, b])
    _observe(model, a, 0, 100)
    witness = _witness(model, {a: (100, 1), b: (120, 1)})
    expression = model.contrast(model.composite(b, _three(0)), model.composite(a, _three(0)))
    _record(records, 'cropped_query_without_observation', model, expression,
        (-100, 155), witness=witness, change=(100, 0, 20, False))
    _observe(model, b, 0, 120)
    _record(records, 'cropped_query_later_same_art_visible', model, expression,
        (20, 20), witness=witness, change=(100, 0, 20, True))

    model = _model([a])
    _observe(model, a, 0, 80)
    _observe(model, a, 0, 81)
    result = model.bounds(model.composite(a, _three(0)))
    if result['lower'] is not None or result['upper'] is not None:
        raise AssertionError('inconsistent observations must not produce an interval')
    records.append(dict(name='inconsistent_observations', kind='solver_failure', status=result['status'],
        numerically_feasible=result['numerically_feasible'], interval_available=False,
        program=model.audit_snapshot(model.composite(a, _three(0))), bound_result=result))

    # This deliberately false supplied noise bound is mathematically consistent.
    # Acceptance under it proves nothing about a truth that the bound excludes.
    model = _model([a, b])
    for key in (a, b):
        _observe(model, key, 0, 100)
    witness = _witness(model, {a: (100, 1), b: (100, 1)})
    expression = model.contrast(model.composite(a, _three(0)), model.composite(b, _three(0)))
    _record(records, 'wrong_supplied_bound_is_not_a_certificate', model, expression,
        (0, 0), witness=witness, change=(80, 4, 0, True))
    actual = model.witness({a: [104, 104, 104, 1], b: [100, 100, 100, 1]})
    if model.contains(actual):
        raise AssertionError('deliberately misspecified bound must exclude this truth')
    records[-1].update(actual_truth_in_supplied_family=False,
                       excluded_witness=actual.tolist(),
                       actual_rendered_error_old=0., actual_rendered_error_new=4.)

    checked = check_rendered_change(_three(200), _three(100), _three(30), _three(60), _three(60))
    if bool(checked.accepted):
        raise AssertionError('clipping counterexample accepted')
    records.append(dict(name='clipping_counterexample', kind='render_interval_only', accepted=False,
        lower=[60.]*3, upper=[60.]*3,
        proposal=dict(source=200., old_difference=100., proposed_difference=30., accepted=False,
                      renderer='float32(clip(float64(source)+float64(D),0,255))'),
        unclipped_errors=[40, 30], rendered_errors=[0, 25]))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=False)
    producers = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in PRODUCERS}
    freeze = dict(schema='v20-analytic-contrast-v1', producers=producers,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        native_candidate=False, source_inputs=[], supplied_bounds_only=True)
    (args.output/'inputs-frozen.json').write_text(json.dumps(freeze, indent=2)+'\n')
    start = time.monotonic()
    records = run_controls()
    for name, digest in producers.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('producer changed during controls: '+name)
    report = dict(**freeze, controls=records, control_count=len(records),
        elapsed_seconds=time.monotonic()-start, all_analytic_expectations_passed=True,
        native_rendering_changed=False, justified_video_noise_bounds=False)
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False,
        default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value.item())+'\n')
    print(json.dumps(dict(control_count=len(records), passed=True,
        elapsed_seconds=report['elapsed_seconds'], report=str(args.output/'report.json'))), flush=True)


if __name__ == '__main__':
    main()
