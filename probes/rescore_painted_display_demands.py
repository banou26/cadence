"""Rescore every frozen clean demand under one independently reviewed paint depth."""
import argparse
from pathlib import Path
import time

import numpy as np

from probes import score_clean_display_demands as previous
from probes.audit_v15_scenes import inside
from probes.painted_display_envelope import BETA_ERROR, PAINT_STEP_ERROR, PaintedCleanDisplayFamily, paint_slack
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT/'work/regression/source-diagnostics/clean-display-demand-scores-v1'
PROOF = ROOT/'work/regression/source-diagnostics/clean-display-demand-scores-independent-v1/report.json'
APPLICABILITY = ROOT/'work/regression/source-diagnostics/painted-display-envelope-independent-review-v1/report.json'
SCORE_PINS = {
    str(SCORES/'report.json'): 'fc4d5342be5bcd93d94c45caca779a00ce8d1cfe01717d8c4fdc73c8917802f4',
    str(SCORES/'suite-design.json'): 'fc82ad8a11a9ef3fa623e0331d95791cb08bc840e1b4ea52c4be89f790a25bba',
}
PROOF_PINS = {
    str(PROOF): 'acb1db9ec297fbeb88bf7edaa34c8d72cf91a51753e5224e954551113f0e6b1a',
    str(PROOF.parent/'inputs-frozen.json'): '4495d371e1026f5b46122d96f32bb521f474578b35273c7bd7b8d4ce7ab2a51c',
}
APPLICABILITY_PINS = {
    str(APPLICABILITY): '7ea2331593877f41fa2d2bdc87670b63d077a784d4fc9d4f39ab4b95c5740f1e',
}
PAINT_DEPTH = 128
PROTOCOL = 'probes/painted_display_demand_rescoring_protocol.md'
NEW_PRODUCERS = {PROTOCOL, 'probes/rescore_painted_display_demands.py',
    'eval/test_painted_display_demand_rescoring.py', 'probes/painted_display_envelope.py',
    'eval/test_painted_display_envelope.py', 'probes/painted_display_envelope_protocol.md'}
OUTCOMES = previous.OUTCOMES
COMPARISONS = ('neither_singleton', 'singleton_gained', 'singleton_lost', 'singleton_preserved', 'singleton_conflict')
INTERVALS = ('unavailable', 'equal', 'new_inside_old', 'old_inside_new', 'overlap', 'disjoint')
PREVIOUS_FIELDS = ('outcome', 'finite_bounds', 'display_singleton', 'lower', 'upper', 'rgb8')
FIELDS = previous.FIELDS | {'previous_'+name for name in PREVIOUS_FIELDS} | {'comparison', 'interval_relation'}
POLICY = dict(schema='uniform_bounded_paint_all_request_rescore_v1', paint_depth=PAINT_DEPTH,
    population='all fully frozen all12 requests, no old-score selection',
    independently_reviewed_paint_recurrence_required=True, palette_inference_prior=False,
    general_premultiplied_box='0<=P<=255+N*767/2^24', all_failures_retained=True,
    conditional_clipped_rgb8_scope=True, original_and_intermediate_masses_separate=True,
    old_new_exact_request_comparison=True, accepted_mask_arrays_decoded=False,
    query_context_regenerated=False, target_rgb_access=False, error_array_access=False,
    native_renderer_invoked=False, native_admission=False)


def _empty_totals(names):
    return {name: dict(requests=0, occurrences=0, original_occurrences=0, intermediate_occurrences=0) for name in names}


def _weighted(labels, arrays, names):
    totals = _empty_totals(names)
    for label, mass, anchor in zip(labels, arrays['occurrences'], arrays['anchor_occurrences']):
        row, mass, anchor = totals[names[int(label)]], int(mass), int(anchor)
        row['requests'] += 1; row['occurrences'] += mass
        row['original_occurrences'] += anchor; row['intermediate_occurrences'] += mass-anchor
    return totals


def _add(total, update):
    for name, row in update.items():
        for field, value in row.items():
            total[name][field] += value


def load_inputs(scores=SCORES, proof=PROOF, applicability=APPLICABILITY, *, score_pins=SCORE_PINS,
                proof_pins=PROOF_PINS, applicability_pins=APPLICABILITY_PINS, source_inputs=None):
    """Metadata and frozen analytic arrays only; no source/query/native provider."""
    inputs = previous.load_inputs() if source_inputs is None else source_inputs
    scores, proof, applicability = Path(scores).resolve(), Path(proof).resolve(), Path(applicability).resolve()
    report = previous._pinned(scores/'report.json', score_pins)
    design = previous._pinned(scores/'suite-design.json', score_pins)
    audited = previous._pinned(proof, proof_pins)
    frozen = previous._pinned(proof.parent/'inputs-frozen.json', proof_pins)
    paint = previous._pinned(applicability, applicability_pins)
    validate_pack(report['cases']); validate_pack(design['cases']); validate_pack(audited['cases'])
    if (report['status'] != 'complete_all12_frozen_request_scores'
            or design['status'] != 'all12_scoring_inputs_frozen_before_any_envelope'
            or report['policy'] != previous.POLICY or design['policy'] != previous.POLICY
            or design['cases'] != inputs['cases'] or design['bindings'] != inputs['bindings']
            or design['corpus_sha256'] != inputs['corpus_sha256']
            or report['suite_design_sha256'] != sha(scores/'suite-design.json')
            or report['all_requests_scored'] is not True or report['native_admission'] is not False
            or audited['status'] != 'complete_independent_clean_display_score_review'
            or audited['scores'] != str(scores) or frozen['scores'] != str(scores)
            or audited['score_report_sha256'] != sha(scores/'report.json')
            or audited['score_design_sha256'] != sha(scores/'suite-design.json')
            or frozen['score_report_sha256'] != sha(scores/'report.json')
            or frozen['score_design_sha256'] != sha(scores/'suite-design.json')
            or audited['inputs_frozen_sha256'] != sha(proof.parent/'inputs-frozen.json')
            or audited['policy'] != frozen['policy']
            or frozen['status'] != 'all12_bound_before_any_independent_score_proof'
            or any(audited[k] is not True for k in ('all_twelve_cases_checked', 'all_frozen_requests_checked', 'all_bound_files_unchanged'))
            or any(audited[k] is not False for k in ('lp_access', 'target_render_access', 'error_array_access', 'native_admission'))):
        raise ValueError('complete independently proved previous all-request scores required')
    required = merge_bindings(inputs['bindings'], report['output_bindings'], score_pins,
        producer_bindings(scores, design['scoring_producers']))
    if any(frozen['bindings'].get(path) != value for path, value in required.items()):
        raise ValueError('independent score proof omitted the complete input/output closure')
    proof_outputs = {str(proof.parent/'inputs-frozen.json'): sha(proof.parent/'inputs-frozen.json')}
    for key, item in audited['cases'].items():
        if item['path'] != key+'.json':
            raise ValueError('score proof case identity differs')
        proof_outputs[str(inside(item['path'], proof.parent))] = item['sha256']
    if audited['bindings'] != merge_bindings(frozen['bindings'], proof_outputs):
        raise ValueError('score proof completion closure differs from its frozen inputs')
    # The independently published applicability schema is deliberately checked
    # here before a future scorer can construct any new family.
    validate_applicability(paint, applicability)
    bindings = merge_bindings(required, audited['bindings'], proof_pins, applicability_pins, paint['bindings'])
    verify_files(bindings); verify_producers(scores, design['scoring_producers'])
    cases, outputs, totals = {}, {}, _empty_totals(OUTCOMES)
    provenance = 'independent bounded-paint applicability receipt '+str(applicability)+' sha256='+sha(applicability)
    for key, item in sorted(report['cases'].items()):
        spec = inputs['cases'][key]
        outputs = merge_bindings(outputs, previous.verify_outputs(item, spec))
        path, checked = Path(item['path']), read(proof.parent/audited['cases'][key]['path'])
        case = read(path)
        if (checked['status'] != 'all_frozen_requests_independently_verified' or checked['key'] != key
                or checked['summaries'] != case['summaries']
                or any(checked[k] is not True for k in ('source_inequalities_rebuilt', 'exact_witnesses_checked',
                    'exact_dual_objective_certificates_checked', 'native_endpoint_mapping_checked', 'all_failures_retained'))
                or any(checked[k] is not False for k in ('lp_access', 'target_render_access', 'error_array_access'))):
            raise ValueError('per-case independent source and score proof differs')
        old = {art: {role: dict(path=str(inside(row['path'], path.parent)), sha256=row['sha256'])
            for role, row in roles.items()} for art, roles in case['files'].items()}
        cases[key] = dict(spec, previous=old, previous_case=item, paint_provenance=provenance)
        for row in case['summaries'].values():
            _add(totals, row['totals'])
    if outputs != report['output_bindings'] or totals != report['totals'] or totals != audited['totals']:
        raise ValueError('previous complete outputs or weighted proof totals differ')
    verify_files(bindings)
    return dict(cases=cases, bindings=bindings, producers=design['scoring_producers'],
        corpus_sha256=inputs['corpus_sha256'], previous_scores=str(scores), previous_score_pins=score_pins,
        previous_proof=str(proof), previous_proof_pins=proof_pins,
        applicability=str(applicability), applicability_pins=applicability_pins)


def validate_applicability(report, path):
    identities = {'_artwork', '_platform_art', '_desk_art', '_coast_art', '_forest_art', '_courtyard_art'}
    true_flags = ('all_bound_files_unchanged', 'recurrence_rounding_bound_independently_verified',
        'actual_painter_operations_compared_on_synthetic_masks',
        'widened_premultiplied_box_and_clipped_zero_background_verified', 'exact_witness_actual_box_verified',
        'operation_error_budgets_preserved_through_maximum_depth', 'clean_and_recurrence_provenance_refusal_verified',
        'static_depth_and_palette_independently_reviewed', 'old_p255_box_valid_for_bound_current_target_code',
        'palette_cap_is_applicability_only')
    false_flags = ('general_helper_palette_prior', 'actual_target_array_access', 'actual_source_render_access',
        'actual_population_lp_access', 'native_admission', 'artifact_free_claim')
    required = {'probes/painted_display_envelope.py', 'eval/test_painted_display_envelope.py',
        'probes/painted_display_envelope_protocol.md', 'eval/hd_drawing_fixture.py', 'eval/hd_entry_fixture.py',
        'eval/multiscene_fixture.py', 'eval/regression_fixture.py', 'eval/inverse_drawing_fixture.py',
        'probes/clean_display_envelope.py', 'probes/contrast_linear_bounds.py'}
    if (report.get('status') != 'complete_independent_painted_envelope_applicability_review'
            or report['helper'] != str(ROOT/'probes/painted_display_envelope.py')
            or report['uniform_paint_depth'] != PAINT_DEPTH or report['helper_maximum_paint_depth'] != 4096
            or report['paint_step_error_exact'] != str(PAINT_STEP_ERROR) or report['findings'] != []
            or set(report['static_depths']) != identities or set(report['static_palette_maxima']) != identities
            or any(type(v) is not int or not 0 <= v <= PAINT_DEPTH for v in report['static_depths'].values())
            or any(type(v) is not int or not 0 <= v <= 254 for v in report['static_palette_maxima'].values())
            or any(report[k] is not True for k in true_flags) or any(report[k] is not False for k in false_flags)
            or any(str(ROOT/name) not in report['bindings'] for name in required)
            or any(str(Path(path).parent/name) not in report['bindings'] for name in ('test_review.py', 'README.md'))
            or report['bindings'][report['helper']] != report['helper_sha256']
            or report['bindings'][str(ROOT/'eval/test_painted_display_envelope.py')] != report['test_sha256']
            or report['bindings'][str(ROOT/'probes/painted_display_envelope_protocol.md')] != report['protocol_sha256']):
        raise ValueError('complete independent bounded-paint applicability receipt required')


def _result(result, *, serialized=False):
    if (result['schema'] != 'bounded_paint_recurrence_display_envelope_v1'
            or result['paint_depth'] != PAINT_DEPTH or result['physical_p_alpha_coupling_assumed'] is not True
            or any(result[k] is not False for k in ('source_contract_verified', 'paint_contract_verified',
                'stored_native_feasibility_verified', 'native_candidate', 'coefficients_identified',
                'palette_prior_assumed', 'exact_unrounded_premultiplication_assumed'))
            or result['paint_step_error_exact'] != str(PAINT_STEP_ERROR)
            or result['accumulated_paint_error_exact'] != str(paint_slack(PAINT_DEPTH))
            or result['beta_error_exact'] != str(BETA_ERROR)
            or result['coupling_rhs_exact'] != str(255+paint_slack(PAINT_DEPTH)+255*BETA_ERROR)
            or result['premultiplied_upper_exact'] != str(255+paint_slack(PAINT_DEPTH))):
        raise ValueError('uniform independently declared rounded paint model required')
    outer, singleton = result['continuous_outer_nonempty_verified'], result['display_singleton']
    bound, low, high, color = result['family_bounds'], result['lower'], result['upper'], result['rgb8']
    status = bound['status']
    finite = low is not None
    if (type(outer) is not bool or type(singleton) is not bool or type(bound['finite_interval']) is not bool
            or status not in ('empty_outer_family', 'solver_failure', 'bounded')
            or (status == 'empty_outer_family') != (not outer)
            or (not outer and result['continuous_outer_witness_exact'] is not None)
            or (outer and (not isinstance(result['continuous_outer_witness_exact'], list)
                or len(result['continuous_outer_witness_exact']) != 4))
            or finite != (high is not None) or finite != (status == 'bounded' and bound['finite_interval'])):
        raise ValueError('consistent complete painted envelope result required')
    if finite:
        if serialized:
            original_low, original_high = np.asarray(low), np.asarray(high)
            low, high = original_low.astype(np.float32), original_high.astype(np.float32)
            if not np.array_equal(low.astype(np.float64), original_low) or not np.array_equal(high.astype(np.float64), original_high):
                raise ValueError('exact serialized float32 native bounds required')
        if (not isinstance(low, np.ndarray) or not isinstance(high, np.ndarray)
                or low.dtype != np.float32 or high.dtype != np.float32 or low.shape != (3,) or high.shape != (3,)
                or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high)
                or np.any(low < 0) or np.any(high > 255)
                or result['maximum_native_width'] != float(np.max(high.astype(np.float64)-low))):
            raise ValueError('finite ordered clipped native bounds required')
        low8, high8 = np.rint(low).astype(np.uint8), np.rint(high).astype(np.uint8)
        if singleton != bool(np.array_equal(low8, high8)):
            raise ValueError('painted singleton differs from native endpoint mapping')
        if singleton:
            if serialized:
                raw = np.asarray(color)
                if raw.shape != (3,) or raw.dtype.kind not in 'iu' or np.any(raw < 0) or np.any(raw > 255):
                    raise ValueError('RGB8 integer triplet required')
                color = raw.astype(np.uint8)
            if not isinstance(color, np.ndarray) or color.dtype != np.uint8 or not np.array_equal(color, low8):
                raise ValueError('painted singleton color differs')
        elif color is not None:
            raise ValueError('non-singleton cannot supply a color')
    elif singleton or color is not None or result['maximum_native_width'] is not None or bound['finite_interval']:
        raise ValueError('unavailable envelope cannot supply display evidence')
    outcome = ('empty_outer_family' if not outer else 'solver_failure' if status == 'solver_failure'
        else 'nonfinite_envelope' if not finite else 'rgb8_singleton' if singleton else 'bounded_not_singleton')
    return dict(outcome=OUTCOMES.index(outcome), continuous_outer_nonempty=outer, finite_bounds=finite,
        display_singleton=singleton, stored_native_feasibility_verified=False,
        lower=low if finite else np.zeros(3, np.float32), upper=high if finite else np.zeros(3, np.float32),
        rgb8=color if singleton else np.zeros(3, np.uint8))


def _comparison(old, new):
    if old['display_singleton'] and new['display_singleton']:
        comparison = 'singleton_preserved' if np.array_equal(old['rgb8'], new['rgb8']) else 'singleton_conflict'
    elif old['display_singleton']: comparison = 'singleton_lost'
    elif new['display_singleton']: comparison = 'singleton_gained'
    else: comparison = 'neither_singleton'
    relation = 'unavailable'
    if old['finite_bounds'] and new['finite_bounds']:
        new_inside = np.all(new['lower'] >= old['lower']) and np.all(new['upper'] <= old['upper'])
        old_inside = np.all(old['lower'] >= new['lower']) and np.all(old['upper'] <= new['upper'])
        relation = ('equal' if new_inside and old_inside else 'new_inside_old' if new_inside
            else 'old_inside_new' if old_inside else 'disjoint' if np.any(np.maximum(old['lower'], new['lower'])
                > np.minimum(old['upper'], new['upper'])) else 'overlap')
    return dict(comparison=COMPARISONS.index(comparison), interval_relation=INTERVALS.index(relation))


def _old_arrays(spec, art, requests):
    roles = spec['previous'][art]
    verify_files({row['path']: row['sha256'] for row in roles.values()})
    with np.load(roles['arrays']['path'], allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    n = len(requests['request_family_id'])
    if (set(arrays) != previous.FIELDS or not np.array_equal(arrays['request_id'], np.arange(n, dtype=np.int32))
            or any(not np.array_equal(arrays[out], requests[src]) for out, src in (
                ('family_id', 'request_family_id'), ('background_bits', 'request_background_bits'),
                ('occurrences', 'request_occurrences'), ('anchor_occurrences', 'request_anchor_occurrences')))):
        raise ValueError('old and new requests must be identical before any solve')
    return arrays


def score_art(spec, art):
    requests, source = previous.validate_art(spec, art)
    old = _old_arrays(spec, art, requests)
    n = len(requests['request_family_id'])
    arrays = {key: value.copy() for key, value in old.items()}
    arrays.update({'previous_'+name: old[name].copy() for name in PREVIOUS_FIELDS})
    arrays.update(comparison=np.empty(n, np.uint8), interval_relation=np.empty(n, np.uint8))
    records, cache = [], {}
    for index, identity in enumerate(requests['request_family_id']):
        identity = int(identity)
        if identity not in cache:
            start, stop = source['family_offsets'][identity:identity+2]
            rows = source['equation_bits'][source['family_equation_ids'][start:stop]]
            cache[identity] = PaintedCleanDisplayFamily(np.ascontiguousarray(rows[:, :3]).view(np.float32),
                np.ascontiguousarray(rows[:, 3:]).view(np.float32), spec['clean_confirmed'], spec['clean_provenance'],
                PAINT_DEPTH, True, spec['paint_provenance'])
        envelope = cache[identity].query(requests['request_background_bits'][index].view(np.float32))
        result = _result(envelope)
        old_result = {key: old[key][index] for key in PREVIOUS_FIELDS}
        for key, value in dict(result, **_comparison(old_result, result)).items():
            arrays[key][index] = value
        mass, anchor = int(arrays['occurrences'][index]), int(arrays['anchor_occurrences'][index])
        records.append(dict(request_id=index, family_id=identity,
            background_bits=arrays['background_bits'][index].tolist(), occurrences=mass,
            original_occurrences=anchor, intermediate_occurrences=mass-anchor,
            outcome=OUTCOMES[result['outcome']], previous_outcome=OUTCOMES[int(old_result['outcome'])],
            comparison=COMPARISONS[int(arrays['comparison'][index])],
            interval_relation=INTERVALS[int(arrays['interval_relation'][index])], envelope=previous._json(envelope)))
    detail = dict(drawing_id=art, requests=n, families_constructed=len(cache), paint_depth=PAINT_DEPTH,
        paint_provenance=spec['paint_provenance'], records=records, previous=spec['previous'][art],
        totals=previous._totals(arrays), previous_totals=previous._totals(old),
        comparisons=_weighted(arrays['comparison'], arrays, COMPARISONS),
        interval_relations=_weighted(arrays['interval_relation'], arrays, INTERVALS),
        invalid_array_placeholders_require_masks=True, source_case_report=spec['source_case_report'],
        source_case_report_sha256=spec['source_case_report_sha256'])
    return arrays, detail


SUMMARY_FIELDS = ('requests', 'families_constructed', 'totals', 'previous_totals', 'comparisons', 'interval_relations')


def score_case(key, spec, output):
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art in ('a', 'b'):
        arrays, detail = score_art(spec, art)
        path = output/('scores-'+art+'.npz')
        np.savez_compressed(path, **arrays)
        files[art] = dict(arrays=dict(path=path.name, sha256=sha(path)))
        path = output/('scores-'+art+'.json')
        atomic_json(path, detail, exclusive=True)
        files[art]['report'] = dict(path=path.name, sha256=sha(path))
        summaries[art] = {key: detail[key] for key in SUMMARY_FIELDS}
        print(key, art, 'rescored', detail['requests'], 'fixed requests', flush=True)
    path = output/'report.json'
    atomic_json(path, dict(status='complete_all_artwork_requests', key=key, policy=POLICY,
        spec=spec, files=files, summaries=summaries), exclusive=True)
    return dict(key=key, path=str(path.resolve()), sha256=sha(path))


def verify_outputs(item, spec):
    path = Path(item['path'])
    bindings = {str(path): item['sha256']}
    verify_files(bindings)
    report = read(path)
    if (report['status'] != 'complete_all_artwork_requests' or report['policy'] != POLICY
            or report['key'] != item['key'] or report['key'] != spec['key'] or report['spec'] != spec
            or set(report['files']) != {'a', 'b'}):
        raise ValueError('complete uniform-paint rescore receipt required')
    for art, roles in report['files'].items():
        if set(roles) != {'arrays', 'report'}:
            raise ValueError('both complete rescore artifact roles required')
        for role, suffix in (('arrays', '.npz'), ('report', '.json')):
            row = roles[role]
            if row['path'] != 'scores-'+art+suffix:
                raise ValueError('rescore artwork identity differs')
            bindings[str(inside(row['path'], path.parent))] = row['sha256']
        verify_files(bindings)
        requests, source = previous.validate_art(spec, art)
        old, n = _old_arrays(spec, art, requests), len(requests['request_family_id'])
        detail = read(path.parent/roles['report']['path'])
        if (detail['drawing_id'] != art or detail['requests'] != n or detail['paint_depth'] != PAINT_DEPTH
                or detail['paint_provenance'] != spec['paint_provenance'] or detail['previous'] != spec['previous'][art]
                or detail['source_case_report'] != spec['source_case_report']
                or detail['source_case_report_sha256'] != spec['source_case_report_sha256']
                or detail['families_constructed'] != len(np.unique(requests['request_family_id']))
                or [row['request_id'] for row in detail['records']] != list(range(n))
                or detail['invalid_array_placeholders_require_masks'] is not True):
            raise ValueError('rescore omitted requests or changed independent provenance')
        with np.load(path.parent/roles['arrays']['path'], allow_pickle=False) as archive:
            if set(archive.files) != FIELDS:
                raise ValueError('complete new and previous result arrays required')
            arrays = {key: archive[key] for key in archive.files}
        for key, value in arrays.items():
            reference = old[key] if key in previous.FIELDS else old[key[len('previous_'):]] if key.startswith('previous_') else np.empty(n, np.uint8)
            if value.dtype != reference.dtype or value.shape != reference.shape:
                raise ValueError('rescore array dtype or shape differs')
            if key.startswith('previous_') or key in ('request_id', 'family_id', 'background_bits', 'occurrences', 'anchor_occurrences'):
                if value.tobytes() != reference.tobytes():
                    raise ValueError('old/new exact request identity or previous result bits differ')
        for index, row in enumerate(detail['records']):
            envelope = row['envelope']
            expected = _result(envelope, serialized=True)
            old_result = {key: old[key][index] for key in PREVIOUS_FIELDS}
            expected.update(_comparison(old_result, expected))
            identity = int(arrays['family_id'][index])
            mass, anchor = int(arrays['occurrences'][index]), int(arrays['anchor_occurrences'][index])
            if (row['family_id'] != identity or row['background_bits'] != arrays['background_bits'][index].tolist()
                    or row['occurrences'] != mass or row['original_occurrences'] != anchor or row['intermediate_occurrences'] != mass-anchor
                    or row['outcome'] != OUTCOMES[expected['outcome']]
                    or row['previous_outcome'] != OUTCOMES[int(old_result['outcome'])]
                    or row['comparison'] != COMPARISONS[expected['comparison']]
                    or row['interval_relation'] != INTERVALS[expected['interval_relation']]
                    or envelope['paint_provenance'] != spec['paint_provenance']
                    or envelope['clean_provenance'] != spec['clean_provenance']
                    or envelope['source_count'] != int(source['family_offsets'][identity+1]-source['family_offsets'][identity])
                    or any(np.asarray(arrays[key][index]).tobytes() != np.asarray(value, dtype=arrays[key].dtype).tobytes()
                        for key, value in expected.items())):
                raise ValueError('new result, previous comparison or per-request mass differs')
        wanted = dict(totals=previous._totals(arrays), previous_totals=previous._totals(old),
            comparisons=_weighted(arrays['comparison'], arrays, COMPARISONS),
            interval_relations=_weighted(arrays['interval_relation'], arrays, INTERVALS))
        if (any(detail[key] != value for key, value in wanted.items())
                or report['summaries'][art] != {key: detail[key] for key in SUMMARY_FIELDS}):
            raise ValueError('recomputed rescore outcome or comparison masses differ')
    return bindings


def run(args):
    output = Path(args.out).resolve()
    if output.exists():
        raise ValueError('fresh rescore output required; partial artifacts are preserved')
    started = time.monotonic()
    inputs = load_inputs()
    validate_pack(inputs['cases']); verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[key] != value for key, value in inputs['producers'].items()):
        raise ValueError('frozen previous producer changed before rescore')
    design = dict(status='all12_uniform_paint_inputs_frozen_before_any_new_envelope', policy=POLICY,
        **inputs, scoring_producers=producers)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_sha = sha(output/'suite-design.json')
    completed = {key: score_case(key, spec, output/'cases'/key) for key, spec in sorted(inputs['cases'].items())}
    validate_pack(completed)
    bindings = {}
    totals = dict(totals=_empty_totals(OUTCOMES), previous_totals=_empty_totals(OUTCOMES),
        comparisons=_empty_totals(COMPARISONS), interval_relations=_empty_totals(INTERVALS))
    for key, item in completed.items():
        bindings = merge_bindings(bindings, verify_outputs(item, inputs['cases'][key]))
        for summary in read(item['path'])['summaries'].values():
            for field in totals:
                _add(totals[field], summary[field])
    verify_files(inputs['bindings']); verify_files(bindings); verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_sha:
        raise ValueError('all12 rescore input freeze changed')
    report = dict(status='complete_all12_uniform_paint_request_rescore', policy=POLICY, cases=completed,
        output_bindings=bindings, suite_design_sha256=design_sha, **totals,
        all_requests_scored=True, native_admission=False, artifact_free_claim=False,
        elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
