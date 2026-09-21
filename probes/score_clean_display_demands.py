"""Score fully frozen clean query demand; no native pixels or target errors."""
import argparse
from pathlib import Path
import time

import numpy as np

from probes import collect_clean_display_demands as demand
from probes import collect_clean_display_families as census
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
DEMANDS = ROOT/'work/regression/source-diagnostics/clean-display-demands-v1'
REVIEW = ROOT/'work/regression/source-diagnostics/clean-display-demands-context-review-v1/report.json'
DEMAND_PINS = {
    str(DEMANDS/'report.json'): '284137dc23167cf6562bc45dde3c3021512dc09a13847d122057002667eb1159',
    str(DEMANDS/'suite-design.json'): '591e7a18b990619395de9458f0b04da162eedb5e06841aa57c08b2d3b769b5a3',
}
REVIEW_PINS = {
    str(REVIEW): 'd37cb4735f6c312b30982e3b75b050e028df25cb6e7d93f1165e0b48544d2a65',
    str(REVIEW.parent/'inputs-frozen.json'): '39fdf00a6f78a812e76006b0725aebf96c43b88ec7ce2d9c7cba6562351140a1',
}
PROTOCOL = 'probes/clean_display_demand_scoring_protocol.md'
NEW_PRODUCERS = {PROTOCOL, 'probes/score_clean_display_demands.py',
    'eval/test_clean_display_demand_scoring.py', 'probes/clean_display_envelope.py',
    'eval/test_clean_display_envelope.py', 'probes/clean_display_envelope_protocol.md',
    'probes/contrast_linear_bounds.py', 'eval/test_contrast_linear_bounds.py',
    'probes/contrast_bounds_protocol.md'}
OUTCOMES = ('empty_outer_family', 'solver_failure', 'nonfinite_envelope',
            'bounded_not_singleton', 'rgb8_singleton')
POLICY = dict(schema='frozen_clean_display_demand_scoring_v1', population='all frozen all12 requests',
    helper='unchanged CleanDisplayFamily', query_selection='fixed before any envelope calls',
    independent_source_and_query_context_review_required=True, source_equation_sets_not_multiplicity=True,
    family_construction_cached_per_artwork=True, every_solver_failure_retained=True,
    rgb8_scope='pre-encode ties-to-even display singleton, not float32 or native admission',
    continuous_outer_nonempty_is_not_stored_native_feasibility=True,
    original_and_intermediate_masses_separate=True, accepted_mask_arrays_decoded=False,
    query_context_regenerated=False, target_rgb_access=False, error_array_access=False,
    native_renderer_invoked=False, acceptance_claim=False)
FIELDS = {'request_id', 'family_id', 'background_bits', 'occurrences', 'anchor_occurrences',
    'outcome', 'continuous_outer_nonempty', 'finite_bounds', 'display_singleton',
    'stored_native_feasibility_verified', 'lower', 'upper', 'rgb8'}


def _pinned(path, pins):
    path = Path(path).resolve()
    if str(path) not in pins or sha(path) != pins[str(path)]:
        raise ValueError('fixed complete scoring prerequisite is absent or changed: '+str(path))
    return read(path)


def load_inputs(directory=DEMANDS, review=REVIEW, *, pins=DEMAND_PINS, review_pins=REVIEW_PINS):
    """Bind the whole proof closure but decode only frozen source/demand/review data.

    Inherited native containers may be hashed, never decoded. Do not call the
    demand collector's output verifier here: that verifier reads accepted masks.
    """
    directory, review = Path(directory).resolve(), Path(review).resolve()
    report = _pinned(directory/'report.json', pins)
    design = _pinned(directory/'suite-design.json', pins)
    audited = _pinned(review, review_pins)
    frozen = _pinned(review.parent/'inputs-frozen.json', review_pins)
    validate_pack(report['cases']); validate_pack(design['cases']); validate_pack(audited['cases'])
    source = Path(design['source_census']).resolve()
    source_report = _pinned(source/'report.json', design['source_census_pins'])
    source_design = _pinned(source/'suite-design.json', design['source_census_pins'])
    validate_pack(source_report['cases']); validate_pack(source_design['cases'])
    if (report['status'] != 'all_twelve_demands_frozen_before_any_envelope'
            or report['policy'] != demand.POLICY or design['policy'] != demand.POLICY
            or design['status'] != 'all_twelve_inputs_frozen_before_query_contexts'
            or report['suite_design_sha256'] != sha(directory/'suite-design.json')
            or report['all121_outputs_per_case'] is not True
            or any(report[k] is not False for k in ('envelope_access', 'lp_access', 'target_rgb_access', 'error_array_access'))
            or source_report['status'] != 'complete_source_only_census' or source_report['policy'] != census.POLICY
            or source_design['policy'] != census.POLICY
            or source_design['status'] != 'frozen_all_twelve_before_original_access'
            or source_report['all_original_rosters_verified'] is not True
            or source_report['all_twelve_source_contracts_frozen_before_original_access'] is not True
            or design['corpus_sha256'] != source_design['corpus_sha256']
            or source_report['suite_design_sha256'] != sha(source/'suite-design.json')
            or audited['status'] != 'complete_independent_clean_display_demand_review'
            or audited['demand'] != str(directory) or audited['source'] != str(source)
            or frozen['demand'] != str(directory) or frozen['source'] != str(source)
            or audited['demand_report_sha256'] != sha(directory/'report.json')
            or audited['demand_design_sha256'] != sha(directory/'suite-design.json')
            or audited['source_report_sha256'] != sha(source/'report.json')
            or audited['source_design_sha256'] != sha(source/'suite-design.json')
            or audited['inputs_frozen_sha256'] != sha(review.parent/'inputs-frozen.json')
            or audited['policy'] != frozen['policy']
            or frozen['status'] != 'bound_before_any_independent_source_or_context_replay'
            or audited['policy']['schema'] != 'independent_clean_display_demand_context_review_v1'
            or any(audited[k] is not True for k in ('all_twelve_cases_checked', 'all49_originals_per_case_replayed',
                'all121_masks_per_case_verified', 'exact_clean_query_contexts_verified', 'all_bound_files_unchanged'))
            or audited['grain_query_context_calls'] != 0
            or any(audited[k] is not False for k in ('error_array_access', 'target_render_access', 'lp_access'))):
        raise ValueError('complete independently replayed all-twelve demand/source contracts required')
    required = merge_bindings(design['bindings'], report['output_bindings'],
        design['source_census_pins'], design['source_review_pins'], source_report['output_bindings'],
        source_design['source_dependency_bindings'], pins, producer_bindings(directory, design['producers']))
    if any(frozen['bindings'].get(path) != value for path, value in required.items()):
        raise ValueError('independent context review omits a required source or demand binding')
    review_outputs = {str(review.parent/'inputs-frozen.json'): sha(review.parent/'inputs-frozen.json')}
    for key, item in audited['cases'].items():
        if item['path'] != key+'.json':
            raise ValueError('independent case receipt identity differs')
        review_outputs[str(inside(item['path'], review.parent))] = item['sha256']
    if (audited['bindings'] != merge_bindings(frozen['bindings'], review_outputs)
            or any(frozen['bindings'].get(path) != value for path, value in frozen['reviewer_snapshots'].items())):
        raise ValueError('independent completed review closure differs from its frozen inputs and all12 receipts')
    bindings = merge_bindings(required, audited['bindings'], review_pins)
    verify_files(bindings)
    cases, outputs = {}, {}
    for key, item in sorted(report['cases'].items()):
        path = Path(item['report_path']).resolve()
        verify_files({str(path): item['report_sha256']})
        case = read(path)
        contract = design['cases'][key]
        if (item['key'] != key or case['key'] != key or case['contract'] != contract
                or case['policy'] != demand.POLICY or case['status'] != 'all121_demands_collected_without_envelopes'
                or [f['output_index'] for f in case['frames']] != list(range(121))
                or set(case['files']) != {'a', 'b'}
                or any(case[k] is not False for k in ('envelope_access', 'lp_access', 'target_rgb_access', 'error_array_access'))
                or contract['source_spec'] != source_design['cases'][key]):
            raise ValueError('frozen per-case demand identity or source provenance differs')
        outputs[str(path)] = item['report_sha256']
        source_item = source_report['cases'][key]
        source_case_path = Path(source_item['report_path']).resolve()
        verify_files({str(source_case_path): source_item['report_sha256']})
        source_case = read(source_case_path)
        if (source_item['key'] != key or source_case['key'] != key
                or source_case['spec'] != contract['source_spec'] or source_case['policy'] != census.POLICY
                or source_case['status'] != 'complete_source_equation_census_no_queries'
                or set(source_case['files']) != {'a', 'b'}):
            raise ValueError('same-case source census contract differs')
        arts = {}
        for art in ('a', 'b'):
            entry = case['files'][art]
            target = inside(entry['path'], path.parent)
            if entry['path'] != 'demands-'+art+'.npz':
                raise ValueError('frozen artwork demand role differs')
            outputs[str(target)] = entry['sha256']
            family = contract['family_inputs'][art]
            expected = source_case['files'][art]['evidence']
            if (Path(family['path']).resolve() != inside(expected['path'], source_case_path.parent)
                    or family['sha256'] != expected['sha256']):
                raise ValueError('same-art demand family is not the bound source census')
            arts[art] = dict(demand=dict(path=str(target), sha256=entry['sha256']), family=family)
        spec = dict(key=key, clean_confirmed=contract['source_spec']['clean_confirmed'],
            clean_provenance=contract['source_spec']['clean_provenance'], arts=arts,
            source_case_report=str(source_case_path), source_case_report_sha256=source_item['report_sha256'])
        counts = {art: validate_art(spec, art)[0] for art in ('a', 'b')}
        if (sum(len(row['request_family_id']) for row in counts.values()) != case['unique_requests']
                or sum(sum(map(int, row['request_occurrences'])) for row in counts.values()) != case['requested_occurrences']):
            raise ValueError('frozen request mass differs from complete case receipt')
        checked = read(review.parent/audited['cases'][key]['path'])
        if (checked['status'] != 'exact_independent_source_and_context_replay' or checked['key'] != key
                or checked['original_fingerprints_verified'] != 49 or checked['original_geometry_verified'] != 49
                or checked['masks_verified'] != 121 or checked['all_occurrence_arrays_exact'] is not True
                or any(checked[k] is not False for k in ('target_render_access', 'error_array_access', 'lp_access'))
                or any(checked[k] != case[k] for k in ('unique_requests', 'requested_occurrences', 'unknown_occurrences'))
                or len(checked['frames']) != 121
                or any(checked['array_hashes'][art][field] != census._array_sha(value)
                    for art, rows in counts.items() for field, value in rows.items())
                or (not spec['clean_confirmed'] and any(checked[k] != 0
                    for k in ('grain_query_context_calls', 'visibility_calls', 'background_calls')))):
            raise ValueError('independent original and query replay receipt differs from frozen demand')
        for frame, replay in zip(case['frames'], checked['frames']):
            if (replay['reasons_equal'] is not True or any(replay[k] != frame[k] for k in
                    ('output_index', 'unknown_count', 'requested_count', 'background_sha256', 'visibility_sha256'))):
                raise ValueError('independent all121 query frame closure differs')
        cases[key] = spec
    if outputs != report['output_bindings']:
        raise ValueError('complete demand output file closure differs')
    verify_files(bindings)
    verify_producers(directory, design['producers'])
    return dict(cases=cases, bindings=bindings, producers=design['producers'],
        demand=str(directory), independent_review=str(review), pins=pins, review_pins=review_pins,
        corpus_sha256=design['corpus_sha256'])


def validate_art(spec, art):
    roles = spec['arts'][art]
    verify_files({row['path']: row['sha256'] for row in roles.values()})
    with np.load(roles['demand']['path'], allow_pickle=False) as archive:
        requests = {k: archive[k] for k in ('request_family_id', 'request_background_bits',
                                           'request_occurrences', 'request_anchor_occurrences')}
    with np.load(roles['family']['path'], allow_pickle=False) as archive:
        family = {k: archive[k] for k in ('equation_bits', 'family_offsets', 'family_equation_ids')}
    ids, bits = requests['request_family_id'], requests['request_background_bits']
    count, offsets, equations = len(ids), family['family_offsets'], family['equation_bits']
    counts, anchors = requests['request_occurrences'], requests['request_anchor_occurrences']
    if (ids.dtype != np.int32 or ids.ndim != 1 or bits.dtype != np.uint32 or bits.shape != (count, 3)
            or counts.dtype != np.int64 or anchors.dtype != np.int64 or counts.shape != ids.shape or anchors.shape != ids.shape
            or np.any(counts < 1) or np.any(anchors < 0) or np.any(anchors > counts)
            or offsets.dtype != np.int64 or offsets.ndim != 1 or not len(offsets) or offsets[0] != 0
            or offsets[-1] != len(family['family_equation_ids']) or np.any(np.diff(offsets) < 1)
            or equations.dtype != np.uint32 or equations.ndim != 2 or equations.shape[1] != 6
            or family['family_equation_ids'].dtype != np.int32 or family['family_equation_ids'].ndim != 1
            or np.any(np.diff(offsets) > 64)
            or np.any(family['family_equation_ids'] < 0) or np.any(family['family_equation_ids'] >= len(equations))
            or np.any(ids < 0) or np.any(ids >= len(offsets)-1)
            or (not spec['clean_confirmed'] and count)):
        raise ValueError('complete bounded source families and frozen request counts required')
    keys = np.column_stack((ids.astype(np.uint32), bits))
    rgb = np.ascontiguousarray(bits).view(np.float32)
    source_rgb = np.ascontiguousarray(equations).view(np.float32)
    if (not np.array_equal(keys, np.unique(keys, axis=0)) or not np.isfinite(rgb).all()
            or np.any(rgb < 0) or np.any(rgb > 255) or not np.isfinite(source_rgb).all()
            or np.any(source_rgb < 0) or np.any(source_rgb > 255)):
        raise ValueError('exact sorted unique finite query keys required')
    if type(spec['clean_confirmed']) is not bool or (spec['clean_confirmed'] and
            (not isinstance(spec['clean_provenance'], str) or not spec['clean_provenance'].strip())):
        raise ValueError('explicit independently calibrated clean source contract required')
    return requests, family


def _make_family(background, image, spec):
    from probes.clean_display_envelope import CleanDisplayFamily
    return CleanDisplayFamily(background, image, spec['clean_confirmed'], spec['clean_provenance'])


def _json(value):
    if isinstance(value, np.ndarray): return _json(value.tolist())
    if isinstance(value, np.generic): return _json(value.item())
    if isinstance(value, dict): return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return dict(nonfinite_float='nan' if np.isnan(value) else 'positive_infinity' if value > 0 else 'negative_infinity')
    return value


def _result(result, *, serialized=False):
    """Validate helper reports without resolving another LP or inventing support."""
    outer, singleton = result['continuous_outer_nonempty_verified'], result['display_singleton']
    bound = result['family_bounds']
    status = bound['status']
    if (type(outer) is not bool or type(singleton) is not bool or type(bound['finite_interval']) is not bool
            or any(result[k] is not False for k in ('stored_native_feasibility_verified', 'native_candidate',
                'source_contract_verified', 'physical_p_alpha_coupling_assumed', 'coefficients_identified'))
            or status not in ('empty_outer_family', 'solver_failure', 'bounded')
            or (status == 'empty_outer_family') != (not outer)
            or (not outer and result['continuous_outer_witness_exact'] is not None)
            or (outer and (not isinstance(result['continuous_outer_witness_exact'], list)
                or len(result['continuous_outer_witness_exact']) != 4))):
        raise ValueError('unchanged conditional display-envelope scope and outer-family result required')
    low, high, color = result['lower'], result['upper'], result['rgb8']
    finite = low is not None
    if finite != (high is not None) or finite != (status == 'bounded' and bound['finite_interval']):
        raise ValueError('paired finite endpoints must agree with the complete solver result')
    if finite:
        if serialized:
            raw_low, raw_high = np.asarray(low), np.asarray(high)
            low, high = raw_low.astype(np.float32), raw_high.astype(np.float32)
            if not np.array_equal(low.astype(np.float64), raw_low) or not np.array_equal(high.astype(np.float64), raw_high):
                raise ValueError('serialized native bounds must be exact float32 values')
        if (not isinstance(low, np.ndarray) or not isinstance(high, np.ndarray)
                or low.dtype != np.float32 or high.dtype != np.float32 or low.shape != (3,) or high.shape != (3,)
                or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high)
                or np.any(low < 0) or np.any(high > 255) or not outer
                or result['maximum_native_width'] != float(np.max(high.astype(np.float64)-low))):
            raise ValueError('valid finite conditional native display bounds required')
        mapped_low, mapped_high = np.rint(low).astype(np.uint8), np.rint(high).astype(np.uint8)
        if singleton != bool(np.array_equal(mapped_low, mapped_high)):
            raise ValueError('singleton flag differs from unchanged RGB8 endpoint mapping')
        if singleton:
            if serialized:
                raw_color = np.asarray(color)
                if raw_color.shape != (3,) or raw_color.dtype.kind not in 'iu' or np.any(raw_color < 0) or np.any(raw_color > 255):
                    raise ValueError('serialized singleton requires three RGB8 integers')
                color = raw_color.astype(np.uint8)
            if (not isinstance(color, np.ndarray) or color.dtype != np.uint8 or color.shape != (3,)
                    or not np.array_equal(mapped_low, color)):
                raise ValueError('singleton color differs from unchanged RGB8 endpoint mapping')
        elif color is not None:
            raise ValueError('non-singleton envelope cannot publish a color')
    elif singleton or color is not None or result['maximum_native_width'] is not None or bound['finite_interval']:
        raise ValueError('failed or nonfinite envelopes cannot publish finite certificates')
    outcome = ('empty_outer_family' if not outer else 'solver_failure' if status == 'solver_failure'
        else 'nonfinite_envelope' if not finite else 'rgb8_singleton' if singleton else 'bounded_not_singleton')
    return dict(outcome=OUTCOMES.index(outcome), continuous_outer_nonempty=outer,
        finite_bounds=finite, display_singleton=singleton, stored_native_feasibility_verified=False,
        lower=low if finite else np.zeros(3, np.float32), upper=high if finite else np.zeros(3, np.float32),
        rgb8=color if singleton else np.zeros(3, np.uint8))


def _totals(arrays):
    result = {name: dict(requests=0, occurrences=0, original_occurrences=0, intermediate_occurrences=0) for name in OUTCOMES}
    for outcome, count, anchors in zip(arrays['outcome'], arrays['occurrences'], arrays['anchor_occurrences']):
        row, count, anchors = result[OUTCOMES[int(outcome)]], int(count), int(anchors)
        row['requests'] += 1
        row['occurrences'] += count
        row['original_occurrences'] += anchors
        row['intermediate_occurrences'] += count-anchors
    return result


def score_art(spec, art):
    requests, source = validate_art(spec, art)
    n = len(requests['request_family_id'])
    arrays = dict(request_id=np.arange(n, dtype=np.int32), family_id=requests['request_family_id'].copy(),
        background_bits=requests['request_background_bits'].copy(), occurrences=requests['request_occurrences'].copy(),
        anchor_occurrences=requests['request_anchor_occurrences'].copy(), outcome=np.empty(n, np.uint8),
        continuous_outer_nonempty=np.zeros(n, bool), finite_bounds=np.zeros(n, bool), display_singleton=np.zeros(n, bool),
        stored_native_feasibility_verified=np.zeros(n, bool), lower=np.zeros((n, 3), np.float32),
        upper=np.zeros((n, 3), np.float32), rgb8=np.zeros((n, 3), np.uint8))
    cache, records = {}, []
    for index, identity in enumerate(requests['request_family_id']):
        identity = int(identity)
        if identity not in cache:
            start, stop = source['family_offsets'][identity:identity+2]
            equations = source['equation_bits'][source['family_equation_ids'][start:stop]]
            cache[identity] = _make_family(np.ascontiguousarray(equations[:, :3]).view(np.float32),
                np.ascontiguousarray(equations[:, 3:]).view(np.float32), spec)
        background = requests['request_background_bits'][index].view(np.float32)
        result = cache[identity].query(background)
        values = _result(result)
        for field, value in values.items():
            arrays[field][index] = value
        outcome = OUTCOMES[values['outcome']]
        mass, anchor = int(arrays['occurrences'][index]), int(arrays['anchor_occurrences'][index])
        records.append(dict(request_id=index, family_id=identity, background_bits=arrays['background_bits'][index].tolist(),
            outcome=outcome, occurrences=mass, original_occurrences=anchor,
            intermediate_occurrences=mass-anchor, envelope=_json(result)))
    return arrays, dict(drawing_id=art, requests=n, families_constructed=len(cache), totals=_totals(arrays),
        records=records, unique_solver_rows_are_not_complete_original_observation_count=True,
        invalid_array_placeholders_require_masks=True, source_case_report=spec['source_case_report'],
        source_case_report_sha256=spec['source_case_report_sha256'])


def score_case(key, spec, output):
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art in ('a', 'b'):
        arrays, report = score_art(spec, art)
        target = output/('scores-'+art+'.npz')
        np.savez_compressed(target, **arrays)
        with np.load(target, allow_pickle=False) as archive:
            if set(archive.files) != FIELDS or any(archive[k].dtype != v.dtype or archive[k].shape != v.shape
                    or archive[k].tobytes() != v.tobytes() for k, v in arrays.items()):
                raise ValueError('persisted score arrays differ from exact request results')
        files[art] = dict(arrays=dict(path=target.name, sha256=sha(target)))
        target = output/('scores-'+art+'.json')
        atomic_json(target, report, exclusive=True)
        files[art]['report'] = dict(path=target.name, sha256=sha(target))
        summaries[art] = {k: report[k] for k in ('requests', 'families_constructed', 'totals')}
        print(key, art, 'scored', report['requests'], 'frozen requests', flush=True)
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
        raise ValueError('complete all-request score receipt differs')
    for art, roles in report['files'].items():
        if set(roles) != {'arrays', 'report'}:
            raise ValueError('both complete score artifact roles required')
        for role, suffix in (('arrays', '.npz'), ('report', '.json')):
            row = roles[role]
            if row['path'] != 'scores-'+art+suffix:
                raise ValueError('score artwork role differs')
            bindings[str(inside(row['path'], path.parent))] = row['sha256']
        verify_files(bindings)
        requests, source = validate_art(spec, art)
        n = len(requests['request_family_id'])
        detail = read(path.parent/roles['report']['path'])
        if (detail['requests'] != n or detail['drawing_id'] != art
                or [r['request_id'] for r in detail['records']] != list(range(n))
                or detail['families_constructed'] != len(np.unique(requests['request_family_id']))
                or detail['source_case_report'] != spec['source_case_report']
                or detail['source_case_report_sha256'] != spec['source_case_report_sha256']
                or detail['invalid_array_placeholders_require_masks'] is not True
                or detail['unique_solver_rows_are_not_complete_original_observation_count'] is not True):
            raise ValueError('scoring omitted or duplicated a frozen request')
        with np.load(path.parent/roles['arrays']['path'], allow_pickle=False) as archive:
            if set(archive.files) != FIELDS:
                raise ValueError('complete score arrays required')
            arrays = {key: archive[key] for key in archive.files}
        types = dict(request_id=np.int32, family_id=np.int32, background_bits=np.uint32,
            occurrences=np.int64, anchor_occurrences=np.int64, outcome=np.uint8,
            continuous_outer_nonempty=bool, finite_bounds=bool, display_singleton=bool,
            stored_native_feasibility_verified=bool, lower=np.float32, upper=np.float32, rgb8=np.uint8)
        if (any(value.dtype != types[key] or value.shape != ((n, 3) if key in
                    ('background_bits', 'lower', 'upper', 'rgb8') else (n,)) for key, value in arrays.items())
                or not np.array_equal(arrays['request_id'], np.arange(n))
                or np.any(arrays['outcome'] >= len(OUTCOMES))
                or any(not np.array_equal(arrays[out], requests[src]) for out, src in
                    (('family_id', 'request_family_id'), ('background_bits', 'request_background_bits'),
                     ('occurrences', 'request_occurrences'), ('anchor_occurrences', 'request_anchor_occurrences')))):
            raise ValueError('scored request identity, context or occurrence mass differs')
        for index, row in enumerate(detail['records']):
            family, count, anchor = (int(arrays[key][index]) for key in ('family_id', 'occurrences', 'anchor_occurrences'))
            envelope = row['envelope']
            expected = _result(envelope, serialized=True)
            if (row['family_id'] != family or row['background_bits'] != arrays['background_bits'][index].tolist()
                    or row['outcome'] != OUTCOMES[int(arrays['outcome'][index])]
                    or row['occurrences'] != count or row['original_occurrences'] != anchor
                    or row['intermediate_occurrences'] != count-anchor
                    or envelope['clean_provenance'] != spec['clean_provenance']
                    or envelope['source_count'] != int(source['family_offsets'][family+1]-source['family_offsets'][family])
                    or any(np.asarray(arrays[key][index]).tobytes() != np.asarray(value, dtype=arrays[key].dtype).tobytes()
                        for key, value in expected.items())):
                raise ValueError('persisted per-request results differ from their exact complete reports')
        if (detail['totals'] != _totals(arrays) or report['summaries'][art] !=
                {key: detail[key] for key in ('requests', 'families_constructed', 'totals')}):
            raise ValueError('score summary or original/intermediate outcome mass differs')
    return bindings


def run(args):
    output = args.out.resolve()
    if output.exists():
        raise ValueError('fresh score output required; partial artifacts are preserved')
    started = time.monotonic()
    inputs = load_inputs()
    validate_pack(inputs['cases']); verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != value for name, value in inputs['producers'].items()):
        raise ValueError('frozen demand producer changed before scoring')
    design = dict(status='all12_scoring_inputs_frozen_before_any_envelope', policy=POLICY, **inputs,
                  scoring_producers=producers)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_sha = sha(output/'suite-design.json')
    completed = {}
    for key, spec in sorted(inputs['cases'].items()):
        completed[key] = score_case(key, spec, output/'cases'/key)
    validate_pack(completed)
    bindings, totals = {}, {name: dict(requests=0, occurrences=0, original_occurrences=0, intermediate_occurrences=0) for name in OUTCOMES}
    for key, item in completed.items():
        bindings = merge_bindings(bindings, verify_outputs(item, inputs['cases'][key]))
        for art in read(item['path'])['summaries'].values():
            for name, counts in art['totals'].items():
                for metric, value in counts.items():
                    totals[name][metric] += value
    verify_files(inputs['bindings']); verify_files(bindings); verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_sha:
        raise ValueError('global scoring input freeze changed')
    report = dict(status='complete_all12_frozen_request_scores', policy=POLICY, cases=completed,
        output_bindings=bindings, suite_design_sha256=design_sha, elapsed_seconds=time.monotonic()-started,
        totals=totals, all_requests_scored=True, native_admission=False, artifact_free_claim=False)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
