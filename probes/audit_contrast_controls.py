"""Independent rational audit of analytic contrast-bound artifacts.

Only standard-library arithmetic, JSON and hashes are used. The audit proves
conditional outer-bound soundness and checks explicit witnesses. It does not
prove optimality, analytic extrema, real noise bounds or native output quality.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[1]
RENDERER = 'float32(clip(float64(source)+float64(D),0,255))'
REQUIRED_PRODUCERS = {
    'probes/contrast_bounds_protocol.md', 'probes/probe_contrast_bounds.py',
    'probes/contrast_physical_model.py', 'probes/contrast_linear_bounds.py',
    'probes/contrast_render_check.py', 'probes/audit_contrast_controls.py',
    'eval/test_contrast_physical_model.py', 'eval/test_contrast_linear_bounds.py',
    'eval/test_contrast_render_check.py', 'eval/test_contrast_bound_controls.py',
    'eval/test_contrast_control_audit.py',
}
EXPECTED_CONTROLS = {
    'constant_background_observed_composite': 'physical_bounds',
    'constant_background_unseen_contrast': 'physical_bounds',
    'diverse_absolute_sources': 'physical_bounds',
    'shared_grain_query_marginal': 'physical_bounds',
    'shared_grain_donor_marginal': 'physical_bounds',
    'shared_grain_contrast': 'physical_bounds',
    'independent_grain_contrast': 'physical_bounds',
    'shared_grain_residual_contrast': 'physical_bounds',
    'even_source_offset': 'physical_bounds',
    'odd_midpoint_unlinked': 'physical_bounds',
    'odd_midpoint_one_absolute_anchor': 'physical_bounds',
    'odd_midpoint_both_parities_anchored': 'physical_bounds',
    'redraw_identity_not_merged': 'physical_bounds',
    'cropped_query_without_observation': 'physical_bounds',
    'cropped_query_later_same_art_visible': 'physical_bounds',
    'inconsistent_observations': 'solver_failure',
    'wrong_supplied_bound_is_not_a_certificate': 'physical_bounds',
    'clipping_counterexample': 'render_interval_only',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    _require(type(value) in (int, float), 'finite real JSON number required')
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError('finite binary64 value required') from error
    _require(math.isfinite(value), 'finite binary64 value required')
    return value


def _rational(value):
    _require(type(value) is str and value.strip(), 'exact rational string required')
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError('valid exact rational string required') from error


def _vector(value, size, convert=_number):
    _require(type(value) is list and len(value) == size, 'vector dimensions differ')
    return tuple(convert(item) for item in value)


def _exact(value):
    return Fraction.from_float(value)


def _dot(first, second):
    return sum((a*b for a, b in zip(first, second)), Fraction())


def _support(coefficients, lower, upper):
    return sum((c*(hi if c >= 0 else lo) for c, lo, hi in zip(coefficients, lower, upper)), Fraction())


def _program(value):
    _require(type(value) is dict and type(value.get('lower')) is list, 'program and box required')
    size = len(value['lower'])
    _require(size > 0, 'nonempty variable box required')
    lower = tuple(map(_exact, _vector(value['lower'], size)))
    upper = tuple(map(_exact, _vector(value.get('upper'), size)))
    _require(all(lo <= hi for lo, hi in zip(lower, upper)), 'reversed variable box')
    _require(type(value.get('matrix')) is list, 'compiled matrix required')
    count = len(value['matrix'])
    matrix = tuple(tuple(map(_exact, _vector(row, size))) for row in value['matrix'])
    rhs = tuple(map(_exact, _vector(value.get('rhs'), count)))
    _require(type(value.get('exact_matrix')) is list and len(value['exact_matrix']) == count,
             'original matrix dimensions differ')
    original = tuple(_vector(row, size, _rational) for row in value['exact_matrix'])
    original_rhs = _vector(value.get('exact_rhs'), count, _rational)
    _require(type(value.get('expression_coefficients')) is list
             and len(value['expression_coefficients']) == 3, 'three expression rows required')
    expression = tuple(_vector(row, size, _rational) for row in value['expression_coefficients'])
    offsets = _vector(value.get('expression_offsets'), 3, _rational)
    for compiled, exact, b, original_b in zip(matrix, original, rhs, original_rhs):
        _require(b >= original_b+_support(tuple(c-e for c, e in zip(compiled, exact)), lower, upper),
                 'compiled row fails exact box-relaxation proof')
    return dict(size=size, lower=lower, upper=upper, matrix=matrix, rhs=rhs,
        original=original, original_rhs=original_rhs, expression=expression, offsets=offsets)


def _contains(program, witness):
    point = tuple(map(_exact, _vector(witness, program['size'])))
    return (all(lo <= x <= hi for lo, x, hi in zip(program['lower'], point, program['upper']))
            and all(_dot(row, point) <= rhs for row, rhs in zip(program['original'], program['original_rhs'])))


def _render(source, difference):
    value = max(0., min(255., source+difference))
    return struct.unpack('!f', struct.pack('!f', value))[0]


def _bgr(value):
    return _vector(value, 3) if type(value) is list else (_number(value),)*3


def _proposal(control, lower, upper):
    proposal = control.get('proposal')
    if proposal is None:
        return None
    _require(type(proposal) is dict and proposal.get('renderer') == RENDERER,
             'explicit analytic source+D renderer required')
    source = _bgr(proposal.get('source'))
    old = tuple(_render(s, d) for s, d in zip(source, _bgr(proposal.get('old_difference'))))
    new = tuple(_render(s, d) for s, d in zip(source, _bgr(proposal.get('proposed_difference'))))
    rendered_lower = tuple(_render(s, lo) for s, lo in zip(source, lower))
    rendered_upper = tuple(_render(s, hi) for s, hi in zip(source, upper))
    allowed = []
    for before, after, lo, hi in zip(old, new, rendered_lower, rendered_upper):
        midpoint = (_exact(before)+_exact(after))/2
        allowed.append(before == after or (after > before and _exact(lo) >= midpoint)
                       or (after < before and _exact(hi) <= midpoint))
    accepted = all(allowed)
    _require(type(proposal.get('accepted')) is bool and proposal['accepted'] == accepted,
             'proposal acceptance differs from exact rendered-interval check')
    if 'accepted' in control:
        _require(type(control['accepted']) is bool and control['accepted'] == accepted,
                 'control acceptance differs from proposal')
    return dict(old=list(old), new=list(new), true_lower=list(rendered_lower), true_upper=list(rendered_upper),
        per_component_nonworsening=allowed, accepted=accepted, changed=old != new,
        renderer=RENDERER, native_renderer_replayed=False)


def _bound_certificates(program, result):
    _require(result.get('status') == 'bounded' and result.get('finite_interval') is True,
             'successful control requires finite complete bounds')
    _require(result.get('verified_nonempty') is False
             and result.get('conditional_on_supplied_set') is True
             and result.get('bound_justification_verified') is False,
             'conditional bound scope must not claim nonemptiness or noise justification')
    _require(result.get('certificate_scope') == 'compiled_float64_outer_polytope_and_objectives'
             and result.get('outer_interval_scope') == 'original_exact_physical_expression',
             'bound certificate scope differs')
    compiled_lower = _vector(result.get('compiled_lower'), 3)
    compiled_upper = _vector(result.get('compiled_upper'), 3)
    lower, upper = _vector(result.get('lower'), 3), _vector(result.get('upper'), 3)
    objectives = tuple(tuple(_exact(_number(float(c))) for c in row) for row in program['expression'])
    offsets = tuple(_exact(_number(float(c))) for c in program['offsets'])
    certificates = result.get('certificates')
    _require(type(certificates) is list and len(certificates) == 6, 'six dual support certificates required')
    seen, exact_endpoints = set(), {}
    for certificate in certificates:
        _require(type(certificate) is dict, 'dual certificate object required')
        channel, direction = certificate.get('objective_index'), certificate.get('direction')
        _require(type(channel) is int and 0 <= channel < 3 and direction in ('lower', 'upper'),
                 'invalid certificate objective or direction')
        key = channel, direction
        _require(key not in seen, 'duplicate support certificate')
        seen.add(key)
        sign = -1 if direction == 'lower' else 1
        weights = tuple(map(_exact, _vector(certificate.get('dual_weights'), len(program['rhs']))))
        _require(all(weight >= 0 for weight in weights), 'dual weights must be nonnegative')
        residual = tuple(sign*c-sum((row[j]*y for row, y in zip(program['matrix'], weights)), Fraction())
                         for j, c in enumerate(objectives[channel]))
        bound = sign*offsets[channel]+_dot(weights, program['rhs'])+_support(residual, program['lower'], program['upper'])
        endpoint = sign*bound
        _require(_vector(certificate.get('exact_stationarity_residual'), program['size'], _rational) == residual,
                 'stationarity residual differs')
        _require(_rational(certificate.get('exact_support_upper')) == bound
                 and _rational(certificate.get('exact_interval_endpoint')) == endpoint,
                 'exact dual support or endpoint differs')
        emitted = compiled_lower[channel] if direction == 'lower' else compiled_upper[channel]
        _require(_exact(emitted) <= endpoint if direction == 'lower' else _exact(emitted) >= endpoint,
                 'compiled endpoint rounded inward')
        exact_endpoints[key] = endpoint
    _require(all(exact_endpoints[i, 'lower'] <= exact_endpoints[i, 'upper'] for i in range(3)),
             'contradictory exact support bounds')
    corrections = result.get('objective_roundoff_certificates')
    _require(type(corrections) is list and len(corrections) == 3, 'three objective corrections required')
    correction_channels = set()
    for correction in corrections:
        _require(type(correction) is dict, 'objective correction object required')
        channel = correction.get('channel')
        _require(type(channel) is int and 0 <= channel < 3 and channel not in correction_channels,
                 'invalid or repeated objective correction channel')
        correction_channels.add(channel)
        residual = tuple(e-c for e, c in zip(program['expression'][channel], objectives[channel]))
        offset_error = program['offsets'][channel]-offsets[channel]
        lo_error = offset_error-_support(tuple(-c for c in residual), program['lower'], program['upper'])
        hi_error = offset_error+_support(residual, program['lower'], program['upper'])
        exact_lower, exact_upper = _exact(compiled_lower[channel])+lo_error, _exact(compiled_upper[channel])+hi_error
        _require(_vector(correction.get('exact_coefficient_residual'), program['size'], _rational) == residual,
                 'objective coefficient residual differs')
        for field, expected in (('exact_offset_residual', offset_error), ('exact_lower_correction', lo_error),
                                ('exact_upper_correction', hi_error), ('exact_original_expression_lower', exact_lower),
                                ('exact_original_expression_upper', exact_upper)):
            _require(_rational(correction.get(field)) == expected, 'objective correction differs: '+field)
        _require(_exact(lower[channel]) <= exact_lower <= exact_upper <= _exact(upper[channel]),
                 'final original-expression interval is inward or reversed')
    return lower, upper


def audit_control(control):
    """Verify one JSON control's conditional proof without calling its producer."""
    _require(type(control) is dict and type(control.get('name')) is str and bool(control['name']),
             'named control object required')
    kind = control.get('kind')
    _require(kind in ('physical_bounds', 'solver_failure', 'render_interval_only'), 'unknown control kind')
    output = dict(name=control['name'], kind=kind, status='verified', dual_certificates_verified=0,
        compiled_rows_verified=0, witness_verified=False, expected_extrema_proven=False,
        statistical_bounds_verified=False, native_audit=False)
    if kind == 'render_interval_only':
        _require(control.get('proposal') is not None and 'program' not in control and 'bound_result' not in control,
                 'render-only control must supply proposal, not physical proof claims')
        lower, upper = _vector(control.get('lower'), 3), _vector(control.get('upper'), 3)
        _require(all(lo <= hi for lo, hi in zip(lower, upper)), 'reversed render interval')
        output['proposal'] = _proposal(control, lower, upper)
        return output
    program = _program(control.get('program'))
    result = control.get('bound_result')
    _require(type(result) is dict, 'bound result required')
    output['compiled_rows_verified'] = len(program['matrix'])
    if kind == 'solver_failure':
        _require(control['name'] == 'inconsistent_observations' and control.get('interval_available') is False
                 and control.get('status') == result.get('status') == 'solver_failure'
                 and result.get('lower') is None and result.get('upper') is None
                 and result.get('compiled_lower') is None and result.get('compiled_upper') is None
                 and result.get('certificates') == [] and result.get('objective_roundoff_certificates') == []
                 and result.get('verified_nonempty') is False
                 and control['program'].get('witness') is None and 'proposal' not in control
                 and 'lower' not in control and 'upper' not in control,
                 'missing intervals allowed only for explicitly unavailable inconsistent control')
        output.update(interval_available=False, infeasibility_proven=False)
        return output
    lower, upper = _bound_certificates(program, result)
    _require(_vector(control.get('lower'), 3) == lower and _vector(control.get('upper'), 3) == upper,
             'published bounds differ from bound result')
    _require(control.get('bound_justification_verified') is False
             and control.get('numerically_feasible') is True and result.get('numerically_feasible') is True,
             'physical control scope or numerical status differs')
    _require(_number(control.get('max_width')) == max(hi-lo for lo, hi in zip(lower, upper)),
             'published interval width differs')
    expected_lower, expected_upper = _rational(control.get('expected_lower')), _rational(control.get('expected_upper'))
    _require(all(_exact(lo) <= expected_lower <= expected_upper <= _exact(hi) for lo, hi in zip(lower, upper)),
             'claimed analytic endpoints lie outside outer interval')
    witness = control['program'].get('witness')
    if witness is not None:
        _require(_contains(program, witness) and control.get('supplied_witness_verified') is True,
                 'supplied exact witness is invalid or misreported')
        output['witness_verified'] = True
    else:
        _require(control.get('supplied_witness_verified') is False, 'missing witness cannot establish nonemptiness')
    if 'excluded_witness' in control:
        _require(not _contains(program, control['excluded_witness'])
                 and control.get('actual_truth_in_supplied_family') is False, 'excluded witness is not actually excluded')
        output['excluded_witness_verified'] = True
    output.update(dual_certificates_verified=6, lower=list(lower), upper=list(upper),
        proposal=_proposal(control, lower, upper), conditional_outer_bounds_verified=True)
    return output


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        _require(name not in result, 'duplicate JSON member: '+name)
        result[name] = value
    return result


def audit_report(input_path, output_path):
    """Bind complete analytic report, input declaration and live producer bytes."""
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    _require(not output_path.exists(), 'audit output must be a fresh directory')
    checked = {}

    def bind(path, expected=None):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        _require(expected is None or digest == expected, 'file SHA256 differs: '+str(path))
        _require(str(path) not in checked or checked[str(path)] == digest, 'duplicate binding conflict')
        checked[str(path)] = digest
        return data

    def document(path):
        return json.loads(bind(path), object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON constant: '+value)))

    report, freeze = document(input_path), document(input_path.parent/'inputs-frozen.json')
    _require(type(report) is dict and type(freeze) is dict, 'report and freeze objects required')
    _require(report.get('schema') == freeze.get('schema') == 'v20-analytic-contrast-v1', 'analytic schema differs')
    for field in ('producers', 'python', 'numpy', 'scipy', 'native_candidate', 'source_inputs', 'supplied_bounds_only'):
        _require(field in freeze and report.get(field) == freeze[field], 'report/input freeze differs: '+field)
    _require(report.get('native_candidate') is False and report.get('source_inputs') == []
             and report.get('supplied_bounds_only') is True and report.get('native_rendering_changed') is False
             and report.get('justified_video_noise_bounds') is False
             and report.get('all_analytic_expectations_passed') is True, 'analytic-only scope required')
    producers = report['producers']
    _require(type(producers) is dict and REQUIRED_PRODUCERS <= set(producers), 'required producer binding missing')
    for name, digest in producers.items():
        _require(type(name) is str and type(digest) is str and len(digest) == 64
                 and all(c in '0123456789abcdef' for c in digest), 'invalid producer binding')
        path = (ROOT/name).resolve()
        _require(not Path(name).is_absolute() and path.is_relative_to(ROOT), 'producer path escapes repository')
        bind(path, digest)
    controls = report.get('controls')
    _require(type(controls) is list and len(controls) > 0 and type(report.get('control_count')) is int
             and report['control_count'] == len(controls), 'control count differs')
    _require(all(type(row) is dict and type(row.get('name')) is str and type(row.get('kind')) is str
                 for row in controls), 'control registry entries must be named and typed')
    actual_registry = {row['name']: row['kind'] for row in controls}
    _require(len(actual_registry) == len(controls) and actual_registry == EXPECTED_CONTROLS,
             'complete fixed eighteen-control registry required')
    audited = [audit_control(control) for control in controls]
    _require(len({row['name'] for row in audited}) == len(audited), 'duplicate control names')
    for path, digest in checked.items():
        _require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, 'bound file changed during audit')
    result = dict(status='complete', control_count=len(audited), controls=audited,
        exact_dual_certificates_verified=sum(row['dual_certificates_verified'] for row in audited),
        exact_witnesses_verified=sum(row['witness_verified'] for row in audited),
        source_inputs=[], native_rendering_changed=False, numerical_producer_helpers_imported=False,
        optimality_or_expected_extrema_proven=False, video_noise_bounds_justified=False,
        bound_files=checked, limitation='Conditional proof for supplied programs and intervals; not a native or statistical certificate')
    output_path.mkdir(parents=True, exist_ok=False)
    with (output_path/'report.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checked = audit_report(args.input, args.output)
    print(json.dumps(dict(status=checked['status'], controls=checked['control_count'],
        exact_dual_certificates_verified=checked['exact_dual_certificates_verified'])), flush=True)
