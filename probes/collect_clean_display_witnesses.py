"""Freeze every source-family paint witness before replaying any frozen query."""
import argparse
from pathlib import Path
import time

import numpy as np

from probes import score_clean_display_demands as inputs_api
from probes.clean_display_witnesses import ALPHA_STEPS, COLOR_NEIGHBORS, CleanPaintWitnesses, find_witnesses
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/'work/regression/source-diagnostics/painted-display-envelope-independent-review-v1/report.json'
HELPER_REVIEW = ROOT/'work/regression/source-diagnostics/clean-display-witnesses-review-v1/report.json'
PINS = {str(APP): '7ea2331593877f41fa2d2bdc87670b63d077a784d4fc9d4f39ab4b95c5740f1e',
    str(HELPER_REVIEW): '341fc977b104183746a97598e6318ee552ba018945d3b86cf6c40b914959cd29'}
PROTOCOL = 'probes/clean_display_witness_collection_protocol.md'
NEW_PRODUCERS = inputs_api.NEW_PRODUCERS | {PROTOCOL, 'probes/collect_clean_display_witnesses.py',
    'eval/test_clean_display_witness_collection.py', 'probes/clean_display_witnesses.py',
    'eval/test_clean_display_witnesses.py', 'probes/clean_display_witnesses_protocol.md',
    'probes/score_clean_display_demands.py', 'eval/test_clean_display_demand_scoring.py',
    'probes/clean_display_demand_scoring_protocol.md'}
MAX_PAINTS_PER_ART = 8_388_608
OUTCOMES = ('no_witness', 'one_display_inconclusive', 'different_display_pair')
SOURCE_FIELDS = {'family_id', 'source_equation_count', 'witness_offsets', 'alphas', 'colors'}
QUERY_FIELDS = {'request_id', 'family_id', 'background_bits', 'occurrences', 'anchor_occurrences',
    'witness_offsets', 'witness_count', 'display_count', 'outcome', 'pair_indices', 'raw', 'rgb8'}
POLICY = dict(schema='all_source_families_then_all_frozen_query_witnesses_v1',
    alpha_steps=ALPHA_STEPS, color_neighbors=COLOR_NEIGHBORS, maximum_paints_per_art=MAX_PAINTS_PER_ART,
    all_source_families_including_unrequested=True, all12_source_witnesses_frozen_before_queries=True,
    source_validation_reads_frozen_request_arrays=True,
    all_returned_paints_replay_all_raw_source_equations=True, exact_float32_source_bits=True,
    every_frozen_request_replayed=True, finite_search_complete=False, coefficients_identified=False,
    ambiguity_scope='per-texel differing clipped RGB8 pair in a one-paint subset',
    whole_image_ambiguity_claim=False, uniqueness_claim=False, old_score_selection=False,
    accepted_mask_arrays_decoded=False, target_rgb_access=False, error_array_access=False,
    native_renderer_invoked=False, lp_access=False, native_admission=False)


def load_inputs(*, source_inputs=None, applicability=APP, helper_review=HELPER_REVIEW, pins=PINS):
    source = inputs_api.load_inputs() if source_inputs is None else source_inputs
    applicability, helper_review = Path(applicability).resolve(), Path(helper_review).resolve()
    app, checked = inputs_api._pinned(applicability, pins), inputs_api._pinned(helper_review, pins)
    if (app['status'] != 'complete_independent_painted_envelope_applicability_review'
            or app['all_bound_files_unchanged'] is not True or app['uniform_paint_depth'] < 1 or app['findings'] != []
            or any(app[key] is not True for key in ('recurrence_rounding_bound_independently_verified',
                'actual_painter_operations_compared_on_synthetic_masks', 'static_depth_and_palette_independently_reviewed'))
            or any(app[key] is not False for key in ('actual_target_array_access', 'actual_source_render_access',
                'actual_population_lp_access', 'native_admission'))
            or checked['status'] != 'complete_bounded_independent_single_paint_witness_review' or checked['findings'] != []
            or any(checked[key] is not True for key in ('resolved_signed_zero_initial_paint_gap',
                'all_retained_synthetic_witnesses_replayed_against_all_raw_equations',
                'all_reported_synthetic_pairs_independently_replayed', 'actual_painter_operations_compared_on_synthetic_masks',
                'off_grid_subnormal_feasibility_counterexample_verified', 'finite_search_is_not_completeness'))
            or any(checked[key] is not False for key in ('population_access', 'native_render_access',
                'target_artwork_access', 'native_error_access', 'native_admission'))):
        raise ValueError('complete independently reviewed paint model and finite witness helper required')
    for name in ('probes/clean_display_witnesses.py', 'eval/test_clean_display_witnesses.py',
            'probes/clean_display_witnesses_protocol.md', 'probes/clean_display_envelope.py',
            'eval/hd_drawing_fixture.py', 'eval/multiscene_fixture.py'):
        if str(ROOT/name) not in checked['bindings']:
            raise ValueError('independent witness helper production closure incomplete')
    bindings = merge_bindings(source['bindings'], app['bindings'], checked['bindings'], pins)
    verify_files(bindings)
    validate_pack(source['cases'])
    return dict(cases=source['cases'], bindings=bindings, producers=source['producers'],
        corpus_sha256=source['corpus_sha256'], demand=source['demand'], independent_context_review=source['independent_review'],
        prerequisite_pins=pins, applicability=str(applicability), helper_review=str(helper_review))


def _equations(source, identity):
    start, stop = source['family_offsets'][identity:identity+2]
    bits = source['equation_bits'][source['family_equation_ids'][start:stop]]
    return np.ascontiguousarray(bits[:, :3]).view(np.float32), np.ascontiguousarray(bits[:, 3:]).view(np.float32)


def _model(source, identity, spec, alphas, colors):
    background, image = _equations(source, identity)
    return CleanPaintWitnesses(background, image, spec['clean_confirmed'], spec['clean_provenance'], alphas, colors)


def collect_source_art(spec, art):
    _, source = inputs_api.validate_art(spec, art)
    count = len(source['family_offsets'])-1
    if not spec['clean_confirmed'] and count:
        raise ValueError('grain source family population must be explicitly disabled')
    offsets, alphas, colors = [0], [], []
    for identity in range(count):
        background, image = _equations(source, identity)
        model = find_witnesses(background, image, clean_confirmed=spec['clean_confirmed'], clean_provenance=spec['clean_provenance'])
        offsets.append(offsets[-1]+len(model.alphas))
        if offsets[-1] > MAX_PAINTS_PER_ART:
            raise ValueError('source witness resource cap exceeded; no family truncation')
        alphas.append(model.alphas); colors.append(model.colors)
    arrays = dict(family_id=np.arange(count, dtype=np.int32), source_equation_count=np.diff(source['family_offsets']).astype(np.int32),
        witness_offsets=np.array(offsets, np.int64),
        alphas=np.concatenate(alphas) if alphas else np.empty(0, np.float32),
        colors=np.concatenate(colors) if colors else np.empty((0, 3), np.float32))
    return arrays, _source_summary(spec, art, arrays)


def _source_summary(spec, art, arrays):
    counts = np.diff(arrays['witness_offsets'])
    return dict(drawing_id=art, status='clean_all_families' if spec['clean_confirmed'] else 'grain_disabled',
        source_family_input=spec['arts'][art]['family'], families=len(counts), witnesses=len(arrays['alphas']),
        zero_witness_families=int(np.count_nonzero(counts == 0)), finite_search_complete=False,
        all_raw_source_equations_replayed=True, query_access=False,
        records=[dict(family_id=identity, source_equations=int(arrays['source_equation_count'][identity]), witnesses=int(count))
            for identity, count in enumerate(counts)])


def validate_source_art(spec, art, arrays, report):
    _, source = inputs_api.validate_art(spec, art)
    count, offsets = len(source['family_offsets'])-1, arrays['witness_offsets']
    if (set(arrays) != SOURCE_FIELDS or arrays['family_id'].dtype != np.int32
            or not np.array_equal(arrays['family_id'], np.arange(count, dtype=np.int32))
            or arrays['source_equation_count'].dtype != np.int32
            or not np.array_equal(arrays['source_equation_count'], np.diff(source['family_offsets']))
            or offsets.dtype != np.int64 or offsets.shape != (count+1,) or offsets[0] != 0
            or np.any(np.diff(offsets) < 0) or np.any(np.diff(offsets) > ALPHA_STEPS+1)
            or offsets[-1] != len(arrays['alphas']) or offsets[-1] > MAX_PAINTS_PER_ART
            or arrays['alphas'].dtype != np.float32 or arrays['alphas'].ndim != 1
            or arrays['colors'].dtype != np.float32 or arrays['colors'].shape != (len(arrays['alphas']), 3)
            or (not spec['clean_confirmed'] and count)):
        raise ValueError('every source family and bounded exact witness array required')
    if not np.isfinite(arrays['alphas']).all() or np.any((arrays['alphas'] < 0) | (arrays['alphas'] > 1)):
        raise ValueError('finite bounded source witness alpha required')
    grid_indices = np.rint(arrays['alphas']*np.float32(ALPHA_STEPS)).astype(np.int32)
    grid = grid_indices.astype(np.float32)/np.float32(ALPHA_STEPS)
    if grid.tobytes() != arrays['alphas'].tobytes():
        raise ValueError('persisted source witnesses must use the unchanged fixed alpha grid')
    for identity in range(count):
        start, stop = offsets[identity:identity+2]
        _model(source, identity, spec, arrays['alphas'][start:stop], arrays['colors'][start:stop])
    if report != _source_summary(spec, art, arrays):
        raise ValueError('complete source witness family report differs')
    return source


def collect_source_case(key, spec, output):
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art in ('a', 'b'):
        arrays, report = collect_source_art(spec, art)
        validate_source_art(spec, art, arrays, report)
        path = output/('witnesses-'+art+'.npz'); np.savez_compressed(path, **arrays)
        files[art] = dict(arrays=dict(path=path.name, sha256=sha(path)))
        path = output/('witnesses-'+art+'.json'); atomic_json(path, report, exclusive=True)
        files[art]['report'] = dict(path=path.name, sha256=sha(path))
        summaries[art] = {key: report[key] for key in ('families', 'witnesses', 'zero_witness_families')}
        print(key, art, 'source families', report['families'], 'witnesses', report['witnesses'], flush=True)
    path = output/'report.json'
    atomic_json(path, dict(status='complete_source_witnesses_no_queries', key=key, spec=spec, policy=POLICY,
        files=files, summaries=summaries), exclusive=True)
    return dict(key=key, path=str(path.resolve()), sha256=sha(path))


def source_artifacts(item, spec):
    path = Path(item['path'])
    bindings = {str(path): item['sha256']}; verify_files(bindings)
    report = read(path)
    if (report['status'] != 'complete_source_witnesses_no_queries' or report['key'] != item['key']
            or report['key'] != spec['key'] or report['spec'] != spec or report['policy'] != POLICY
            or set(report['files']) != {'a', 'b'}):
        raise ValueError('complete same-case source witness receipt required')
    result = {}
    for art, roles in report['files'].items():
        if set(roles) != {'arrays', 'report'}:
            raise ValueError('both source witness artifact roles required')
        for role, suffix in (('arrays', '.npz'), ('report', '.json')):
            row = roles[role]
            if row['path'] != 'witnesses-'+art+suffix:
                raise ValueError('source witness artwork role differs')
            bindings[str(inside(row['path'], path.parent))] = row['sha256']
        verify_files(bindings)
        with np.load(path.parent/roles['arrays']['path'], allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        detail = read(path.parent/roles['report']['path'])
        source = validate_source_art(spec, art, arrays, detail)
        if report['summaries'][art] != {key: detail[key] for key in ('families', 'witnesses', 'zero_witness_families')}:
            raise ValueError('source family totals differ')
        result[art] = arrays, source
    return result, bindings


def freeze_all_sources(output, inputs, design_sha, completed):
    validate_pack(completed)
    bindings, totals = {}, dict(families=0, witnesses=0, zero_witness_families=0)
    for key, item in completed.items():
        _, files = source_artifacts(item, inputs['cases'][key])
        bindings = merge_bindings(bindings, files)
        for summary in read(item['path'])['summaries'].values():
            for name in totals: totals[name] += summary[name]
    verify_files(inputs['bindings']); verify_files(bindings)
    design_path = output/'suite-design.json'
    verify_files({str(design_path): design_sha})
    verify_producers(output, read(design_path)['witness_producers'])
    path = output/'all-witnesses-frozen.json'
    atomic_json(path, dict(status='complete_all12_source_witnesses_before_any_query', policy=POLICY,
        suite_design_sha256=design_sha, cases=completed, output_bindings=bindings, totals=totals,
        all_raw_source_equations_replayed=True, query_access=False), exclusive=True)
    return dict(path=str(path.resolve()), sha256=sha(path))


def _frozen(item):
    verify_files({item['path']: item['sha256']})
    report = read(item['path'])
    validate_pack(report['cases'])
    if (report['status'] != 'complete_all12_source_witnesses_before_any_query' or report['policy'] != POLICY
            or report['query_access'] is not False or report['all_raw_source_equations_replayed'] is not True):
        raise ValueError('all12 complete source witness freeze required before any query')
    output = Path(item['path']).parent
    design_path = output/'suite-design.json'
    verify_files({str(design_path): report['suite_design_sha256']})
    design = read(design_path); validate_pack(design['cases'])
    if design['policy'] != POLICY or design['status'] != 'all12_inputs_frozen_before_source_witness_search':
        raise ValueError('witness freeze is not attached to all12 source input contracts')
    verify_producers(output, design['witness_producers'])
    expected, totals = {}, dict(families=0, witnesses=0, zero_witness_families=0)
    for key, case_item in report['cases'].items():
        path = output/'families'/key/'report.json'
        if case_item['key'] != key or case_item['path'] != str(path.resolve()):
            raise ValueError('frozen source case path differs')
        expected[str(path.resolve())] = case_item['sha256']
        verify_files({str(path.resolve()): case_item['sha256']})
        case = read(path)
        if (case['key'] != key or case['spec'] != design['cases'][key] or case['policy'] != POLICY
                or case['status'] != 'complete_source_witnesses_no_queries' or set(case['files']) != {'a', 'b'}):
            raise ValueError('frozen all-family source case contract differs')
        for art, roles in case['files'].items():
            if set(roles) != {'arrays', 'report'}:
                raise ValueError('complete frozen source artwork roles required')
            for role, suffix in (('arrays', '.npz'), ('report', '.json')):
                row = roles[role]
                if row['path'] != 'witnesses-'+art+suffix:
                    raise ValueError('frozen source artwork role differs')
                expected[str(inside(row['path'], path.parent))] = row['sha256']
            for name in totals: totals[name] += case['summaries'][art][name]
    if expected != report['output_bindings'] or totals != report['totals']:
        raise ValueError('complete all12 source witness output closure or totals differ')
    verify_files(report['output_bindings'])
    return report


def _query(model, background):
    result = model.query(background)
    count = len(model.alphas)
    raw, rgb8, pair = result['raw'], result['rgb8'], result['pair']
    if (result['schema'] != 'exact_single_paint_source_witnesses_v1' or result['witnesses'] != count
            or result['source_count'] != len(model.background) or result['clean_provenance'] != model.clean_provenance
            or any(result[key] is not False for key in ('source_contract_verified', 'finite_search_complete',
                'coefficients_identified', 'native_admission'))
            or raw.dtype != np.float32 or raw.shape != (count, 3) or not np.isfinite(raw).all()
            or rgb8.dtype != np.uint8 or rgb8.shape != (count, 3)
            or not np.array_equal(rgb8, np.rint(np.clip(raw, 0, 255)).astype(np.uint8))):
        raise ValueError('unchanged exact source-witness query contract required')
    displays = len(np.unique(rgb8, axis=0))
    if result['ambiguity_witnessed'] is not (displays > 1):
        raise ValueError('witnessed ambiguity must agree with actual differing display colors')
    if displays > 1:
        if (not isinstance(pair, tuple) or len(pair) != 2 or any(type(i) is not int or not 0 <= i < count for i in pair)
                or np.array_equal(rgb8[pair[0]], rgb8[pair[1]])):
            raise ValueError('two stored source witnesses with differing RGB8 required')
    elif pair is not None:
        raise ValueError('no disagreement cannot publish a witness pair')
    outcome = 0 if count == 0 else 1 if displays == 1 else 2
    return raw, rgb8, displays, outcome, (-1, -1) if pair is None else pair


def _totals(arrays):
    totals = {name: dict(requests=0, occurrences=0, original_occurrences=0, intermediate_occurrences=0) for name in OUTCOMES}
    for outcome, mass, anchor in zip(arrays['outcome'], arrays['occurrences'], arrays['anchor_occurrences']):
        row, mass, anchor = totals[OUTCOMES[int(outcome)]], int(mass), int(anchor)
        row['requests'] += 1; row['occurrences'] += mass
        row['original_occurrences'] += anchor; row['intermediate_occurrences'] += mass-anchor
    return totals


def collect_query_art(spec, art, witnesses, source):
    requests, _ = inputs_api.validate_art(spec, art)
    ids = requests['request_family_id']; count = len(ids)
    arrays = dict(request_id=np.arange(count, dtype=np.int32), family_id=ids.copy(),
        background_bits=requests['request_background_bits'].copy(), occurrences=requests['request_occurrences'].copy(),
        anchor_occurrences=requests['request_anchor_occurrences'].copy(), witness_count=np.empty(count, np.int32),
        display_count=np.empty(count, np.int32), outcome=np.empty(count, np.uint8), pair_indices=np.full((count, 2), -1, np.int32))
    offsets, raw_values, rgb_values, records, cache = [0], [], [], [], {}
    for index, identity in enumerate(ids):
        identity = int(identity)
        if identity not in cache:
            start, stop = witnesses['witness_offsets'][identity:identity+2]
            cache[identity] = _model(source, identity, spec, witnesses['alphas'][start:stop], witnesses['colors'][start:stop])
        model = cache[identity]
        raw, rgb8, displays, outcome, pair = _query(model, requests['request_background_bits'][index].view(np.float32))
        offsets.append(offsets[-1]+len(model.alphas))
        if offsets[-1] > MAX_PAINTS_PER_ART:
            raise ValueError('query witness resource cap exceeded; no request truncation')
        raw_values.append(raw); rgb_values.append(rgb8)
        arrays['witness_count'][index], arrays['display_count'][index] = len(model.alphas), displays
        arrays['outcome'][index], arrays['pair_indices'][index] = outcome, pair
        mass, anchor = int(arrays['occurrences'][index]), int(arrays['anchor_occurrences'][index])
        records.append(dict(request_id=index, family_id=identity, background_bits=arrays['background_bits'][index].tolist(),
            witnesses=len(model.alphas), displays=displays, outcome=OUTCOMES[outcome], pair_indices=list(pair),
            occurrences=mass, original_occurrences=anchor, intermediate_occurrences=mass-anchor))
    arrays.update(witness_offsets=np.array(offsets, np.int64),
        raw=np.concatenate(raw_values) if raw_values else np.empty((0, 3), np.float32),
        rgb8=np.concatenate(rgb_values) if rgb_values else np.empty((0, 3), np.uint8))
    return arrays, dict(drawing_id=art, requests=count, query_paints=offsets[-1], totals=_totals(arrays), records=records,
        finite_search_complete=False, whole_image_ambiguity_claim=False, uniqueness_claim=False, native_admission=False)


def collect_query_case(key, spec, source_freeze, output):
    frozen = _frozen(source_freeze)
    artifacts, _ = source_artifacts(frozen['cases'][key], spec)
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art, (witnesses, source) in artifacts.items():
        arrays, report = collect_query_art(spec, art, witnesses, source)
        path = output/('queries-'+art+'.npz'); np.savez_compressed(path, **arrays)
        files[art] = dict(arrays=dict(path=path.name, sha256=sha(path)))
        path = output/('queries-'+art+'.json'); atomic_json(path, report, exclusive=True)
        files[art]['report'] = dict(path=path.name, sha256=sha(path))
        summaries[art] = {key: report[key] for key in ('requests', 'query_paints', 'totals')}
        print(key, art, 'query requests', report['requests'], flush=True)
    path = output/'report.json'
    atomic_json(path, dict(status='complete_all_frozen_queries', key=key, spec=spec, policy=POLICY,
        source_freeze=source_freeze, files=files, summaries=summaries), exclusive=True)
    return dict(key=key, path=str(path.resolve()), sha256=sha(path))


def verify_queries(item, spec, source_freeze):
    frozen = _frozen(source_freeze)
    artifacts, _ = source_artifacts(frozen['cases'][spec['key']], spec)
    path = Path(item['path']); bindings = {str(path): item['sha256']}; verify_files(bindings)
    report = read(path)
    if (report['status'] != 'complete_all_frozen_queries' or report['key'] != item['key'] or report['key'] != spec['key']
            or report['spec'] != spec or report['policy'] != POLICY or report['source_freeze'] != source_freeze
            or set(report['files']) != {'a', 'b'}):
        raise ValueError('complete same-case query witness receipt required')
    for art, roles in report['files'].items():
        if set(roles) != {'arrays', 'report'}:
            raise ValueError('complete query artifact roles required')
        for role, suffix in (('arrays', '.npz'), ('report', '.json')):
            row = roles[role]
            if row['path'] != 'queries-'+art+suffix:
                raise ValueError('query artwork identity differs')
            bindings[str(inside(row['path'], path.parent))] = row['sha256']
        verify_files(bindings)
        witnesses, source = artifacts[art]
        expected_arrays, expected_report = collect_query_art(spec, art, witnesses, source)
        with np.load(path.parent/roles['arrays']['path'], allow_pickle=False) as archive:
            if (set(archive.files) != QUERY_FIELDS or any(archive[key].dtype != value.dtype or archive[key].shape != value.shape
                    or archive[key].tobytes() != value.tobytes() for key, value in expected_arrays.items())):
                raise ValueError('all query results must replay their exact frozen source witnesses')
        if (read(path.parent/roles['report']['path']) != expected_report
                or report['summaries'][art] != {key: expected_report[key] for key in ('requests', 'query_paints', 'totals')}):
            raise ValueError('complete query pair, scope or occurrence totals differ')
    return bindings


def run(args):
    output = Path(args.out).resolve()
    if output.exists():
        raise ValueError('fresh witness diagnostic output required; partial files are preserved')
    started = time.monotonic()
    inputs = load_inputs(); validate_pack(inputs['cases']); verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[key] != value for key, value in inputs['producers'].items()):
        raise ValueError('frozen source/demand producer changed')
    design = dict(status='all12_inputs_frozen_before_source_witness_search', policy=POLICY, **inputs,
        witness_producers=producers)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_sha = sha(output/'suite-design.json')
    sources = {key: collect_source_case(key, spec, output/'families'/key) for key, spec in sorted(inputs['cases'].items())}
    source_freeze = freeze_all_sources(output, inputs, design_sha, sources)
    frozen = _frozen(source_freeze)
    completed = {key: collect_query_case(key, spec, source_freeze, output/'queries'/key) for key, spec in sorted(inputs['cases'].items())}
    validate_pack(completed)
    bindings, totals = dict(frozen['output_bindings']), {name: dict(requests=0, occurrences=0, original_occurrences=0,
        intermediate_occurrences=0) for name in OUTCOMES}
    bindings[source_freeze['path']] = source_freeze['sha256']
    query_paints = 0
    for key, item in completed.items():
        bindings = merge_bindings(bindings, verify_queries(item, inputs['cases'][key], source_freeze))
        for summary in read(item['path'])['summaries'].values():
            query_paints += summary['query_paints']
            for name, row in summary['totals'].items():
                for metric, value in row.items(): totals[name][metric] += value
    verify_files(inputs['bindings']); verify_files(bindings); verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_sha:
        raise ValueError('global source witness input freeze changed')
    report = dict(status='complete_all12_source_witnesses_and_frozen_queries', policy=POLICY,
        cases=completed, source_cases=sources, source_freeze=source_freeze, source_totals=frozen['totals'],
        query_totals=totals, query_paints=query_paints, output_bindings=bindings, suite_design_sha256=design_sha,
        elapsed_seconds=time.monotonic()-started, all_source_families_retained=True, all_frozen_requests_retained=True,
        native_admission=False, whole_image_ambiguity_claim=False, uniqueness_claim=False)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
