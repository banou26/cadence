"""Authenticate a complete fresh V26 census for later supported-mean geometry.

The explicit caller-supplied census SHA256 is the trust root. This loader
authenticates its complete recorded provenance and producer graph, not a new
numerical acceptance review. All twelve metadata graphs and bytes authenticate
before source-archive structural decoding. Native NPZ containers are only
hashed: no native RGB/error, original residual replay, query or renderer runs.
Source structural checks decode the already archived background/visibility
tables one case at a time; no source arrays are retained in the returned dict.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from probes import collect_supported_context_population_v26 as census
from probes import supported_context_v26_case as case_leaf
from probes.run_bucket_regression import verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, sha, validate_pack


NEW_PRODUCERS = set(census.NEW_PRODUCERS) | {
    'probes/supported_mean_inputs.py', 'eval/test_supported_mean_inputs.py',
    'probes/run_bucket_regression.py', 'probes/run_null_component_regression.py',
    'probes/run_regression.py',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _read(path):
    return json.loads(Path(path).read_text())


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _registry(value, label):
    _require(type(value) is dict and all(type(name) is str and str(Path(name).resolve()) == name
        and _digest(digest) for name, digest in value.items()), label+' requires absolute paths and SHA256')
    return dict(value)


def _counts(value, names, label):
    _require(type(value) is dict and set(value) == set(names)
        and all(type(count) is int and count >= 0 for count in value.values()),
        label+' requires the complete nonnegative integer count fields')


def _producer_registry(value):
    _require(type(value) is dict and all(type(name) is str and not Path(name).is_absolute()
        and '..' not in Path(name).parts and str(Path(name)) == name
        and (ROOT/name).resolve().is_relative_to(ROOT.resolve()) and _digest(digest)
        for name, digest in value.items()), 'normalized repository-relative producer registry required')
    return dict(value)


def load_inputs(census_report, *, expected_sha256):
    """Return detached all12 specs, source/case receipts, metadata and full bindings.

    ``case_receipts`` contains the bound existing leaf items suitable for a
    downstream ``freeze_case``. ``case_reports`` contains their JSON bodies.
    Classification-array recounting and geometric stencil construction remain
    downstream responsibilities, not claims made by this metadata/source gate.
    """
    path = Path(census_report).resolve()
    _require(path.name == 'report.json' and _digest(expected_sha256), 'explicit census report SHA256 required')
    root = path.parent
    verify_files({str(path): expected_sha256})
    report = _read(path)
    policy = deepcopy(census.POLICY)
    _require(report['status'] == 'complete_source_only_v26_supported_census'
        and _json(report['policy']) == _json(policy)
        and report['all_bound_files_unchanged'] is True
        and report['all_twelve_sources_frozen_before_query_contexts'] is True
        and all(report[name] is False for name in ('old_population_archives_reused',
            'native_render_performed', 'accuracy_or_artifact_free_claim')),
        'complete fresh current-V26 census without relabeled old populations required')
    validate_pack(report['cases'])
    validate_pack(report['source_cases'])
    inputs = _registry(report['input_bindings'], 'census input bindings')
    outputs = _registry(report['output_bindings'], 'census output bindings')
    graph = merge_bindings(inputs, outputs, {str(path): expected_sha256})
    verify_files(graph)

    def document(file, bindings, expected=None):
        file = Path(file).resolve()
        digest = bindings.get(str(file))
        _require(_digest(digest) and (expected is None or digest == expected),
            'missing or different metadata binding: '+str(file))
        verify_files({str(file): digest})
        return _read(file)

    design_path, marker_path = root/'suite-design.json', root/'all-sources-frozen.json'
    design = document(design_path, outputs, report['suite_design_sha256'])
    marker = document(marker_path, outputs)
    cases, sources = design['cases'], report['source_cases']
    validate_pack(cases)
    validate_pack(marker['cases'])
    _require(design['status'] == 'all_twelve_frozen_before_original_access'
        and _json(design['policy']) == _json(marker['policy']) == _json(policy)
        and _json(design['source_dependency_bindings']) == _json(inputs)
        and design['old_population_archives_reused'] is False
        and marker['status'] == 'all_twelve_complete_before_any_query'
        and _json(marker['cases']) == _json(sources)
        and marker['suite_design_sha256'] == outputs[str(design_path)]
        and type(marker['original_frames_per_case']) is int and marker['original_frames_per_case'] == 49
        and type(marker['source_passes_per_case']) is int and marker['source_passes_per_case'] == 3
        and marker['query_context_access'] is False,
        'complete source-first V26 design/marker registry differs')
    accepted_run = design['accepted_run']
    _require(type(accepted_run) is str and str(Path(accepted_run).resolve()) == accepted_run
        and accepted_run == report['accepted_run']
        and _digest(design['corpus_sha256']) and design['corpus_sha256'] == report['corpus_sha256']
        and _json(design['accepted_receipts']) == _json(report['accepted_receipts']),
        'detached accepted-run/corpus provenance differs')
    receipts = _registry(design['accepted_receipts'], 'accepted receipt bindings')
    _require(bool(receipts) and all(inputs.get(name) == digest for name, digest in receipts.items()),
        'accepted receipt provenance is not contained in frozen census inputs')

    # The frozen collector unions its added files with the accepted design's
    # producer registry. Reconstruct that exact set, not just a subset check.
    accepted_design = document(Path(accepted_run)/'suite-design.json', inputs)
    inherited = _producer_registry(accepted_design['producers'])
    producers = _producer_registry(design['producers'])
    expected_producers = dict(inherited)
    for name in census.NEW_PRODUCERS:
        current = sha(ROOT/name)
        _require(name not in expected_producers or expected_producers[name] == current,
            'inherited census producer conflicts with the live added producer')
        expected_producers[name] = current
    _require(producers == expected_producers, 'complete census producer registry differs from its inherited/additional union')
    producer_files = {str(ROOT/name): digest for name, digest in producers.items()}
    producer_files.update({str(root/'producers'/name): digest for name, digest in producers.items()})
    for name, digest in inherited.items():
        _require(inputs.get(str(ROOT/name)) == digest,
            'inherited live producer missing from census input bindings')
    graph = merge_bindings(graph, producer_files)
    verify_producers(root, producers)

    plan = report['resource_plan']
    _require(_json(plan) == _json(design['resource_plan']), 'census resource-plan metadata differs')
    validate_pack(plan['cases'])
    rows = [plan['cases'][key]['classification_strip_rows'] for key in sorted(cases)]
    _require(all(type(value) is int and value == rows[0] for value in rows)
        and _json(plan) == _json(census.primitive.resource_plan(cases, rows[0])),
        'complete deterministic census resource plan differs')

    expected_marker = {str(design_path): outputs[str(design_path)]}
    reconstructed = dict(expected_marker)
    reports, total = {}, Counter()
    for key, spec in sorted(cases.items()):
        _require(spec['key'] == key, 'census case spec key differs')
        source, item = sources[key], report['cases'][key]
        source_dir, case_dir = root/'sources'/key, root/'cases'/key
        _require(set(source) == {'key', 'path', 'sha256', 'arrays_path', 'arrays_sha256'}
            and source['key'] == key and source['path'] == str(source_dir/'source-report.json')
            and source['arrays_path'] == str(source_dir/'source-contexts.npz')
            and Path(source['path']).resolve().is_relative_to(root)
            and Path(source['arrays_path']).resolve().is_relative_to(root)
            and item['key'] == key and item['path'] == str(case_dir/'report.json')
            and Path(item['path']).resolve().is_relative_to(root),
            'exact suite-owned source/case artifact associations required')
        source_files = {source['path']: source['sha256'], source['arrays_path']: source['arrays_sha256']}
        _require(all(outputs.get(name) == digest for name, digest in source_files.items()),
            'source artifact missing from complete census output graph')
        source_body = document(source['path'], outputs, source['sha256'])
        _require(source_body['key'] == key and source_body['source_roster'] == spec['source_roster']
            and source_body['source_hashes'] == spec['source_hashes'], 'source receipt/declared roster differs')
        expected_marker = merge_bindings(expected_marker, source_files)
        body = document(item['path'], outputs, item['sha256'])
        _require(body['status'] == case_leaf.STATUS and body['key'] == key
            and _json(body['policy']) == _json(policy) and _json(body['source_context']) == _json(source)
            and len(body['frames']) == 121
            and all(type(frame['output_index']) is int and frame['output_index'] == index
                for index, frame in enumerate(body['frames'])), 'complete fresh all121 case frame roster required')
        expected_inputs = case_leaf._inputs(spec, source)
        _require(_registry(body['input_bindings'], 'case input bindings') == expected_inputs
            and all(inputs.get(mask['path']) == mask['sha256'] for mask in spec['masks']),
            'complete case source/current-mask input registry differs')
        case_outputs = {str(case_dir/f'{index:05d}.npz'): frame['arrays_sha256']
            for index, frame in enumerate(body['frames'])}
        _require(all(frame['arrays_path'] == name and Path(name).resolve().is_relative_to(root)
            for name, frame in zip(case_outputs, body['frames'], strict=True))
            and _registry(body['output_bindings'], 'case output bindings') == case_outputs
            and _json(item['output_bindings']) == _json(case_outputs),
            'complete case census-frame output registry differs')
        _counts(body['counts'], census.COUNT_FIELDS, 'case totals')
        _require(_json(body['counts']) == _json(item['counts']), 'case/root count receipts differ')
        recounted = Counter()
        for frame in body['frames']:
            count = frame['counts']
            _counts({name: count[name] for name in census.COUNT_FIELDS}, census.COUNT_FIELDS, 'frame totals')
            _counts(count['reasons'], case_leaf.REASONS, 'frame reasons')
            for side in ('query_states_on_supported', 'held_states_on_supported'):
                _counts(count[side], case_leaf.SIDE_STATES, 'frame side states')
            _require(type(frame['logical_array_bytes']) is int and frame['logical_array_bytes'] >= 0,
                'nonnegative integer census array byte count required')
            recounted.update({name: count[name] for name in census.COUNT_FIELDS})
        _require(dict(recounted) == body['counts'], 'complete121 frame total recount differs')
        total.update(body['counts'])
        reports[key] = body
        reconstructed = merge_bindings(reconstructed, source_files, expected_inputs, case_outputs,
            {item['path']: item['sha256']})
    _require(_registry(marker['bindings'], 'source marker bindings') == expected_marker,
        'exact all12 pre-query source-only marker closure differs')
    reconstructed = merge_bindings(reconstructed, {str(marker_path): outputs[str(marker_path)]})
    _require(reconstructed == outputs, 'exact complete census root output registry differs')
    _counts(report['counts'], census.COUNT_FIELDS, 'root totals')
    _require(dict(total) == report['counts'], 'all12 census aggregate counts differ')

    # No decoder is reached until the whole twelve-case graph is authenticated.
    metadata_before_checks = _json(dict(report=report, design=design, marker=marker,
        cases=cases, sources=sources, reports=reports, graph=graph, producers=producers))
    verify_files(graph)
    for key, spec in sorted(cases.items()):
        source = sources[key]
        source_files = census.verify_source_output(source, spec, root/'sources'/key)
        _require(source_files == {source['path']: source['sha256'], source['arrays_path']: source['arrays_sha256']},
            'source structural verifier returned a different file graph')
        verified = census.verify_case_outputs(report['cases'][key], spec, source)
        expected = merge_bindings(reports[key]['input_bindings'], reports[key]['output_bindings'],
            {report['cases'][key]['path']: report['cases'][key]['sha256']})
        _require(verified == expected, 'case structural verifier returned a different file graph')
    _require(_json(dict(report=report, design=design, marker=marker,
        cases=cases, sources=sources, reports=reports, graph=graph, producers=producers)) == metadata_before_checks,
        'authenticated census metadata changed during structural verification')
    _require(_json(census.POLICY) == _json(policy), 'current V26 census policy changed during authentication')
    verify_files(graph)
    verify_producers(root, producers)
    return deepcopy(dict(cases=cases, source_cases=sources, case_reports=reports,
        case_receipts=report['cases'], bindings=graph, producers=producers,
        census_report=str(path), census_sha256=expected_sha256,
        corpus_sha256=report['corpus_sha256'], accepted_run=accepted_run,
        accepted_receipts=receipts, counts=report['counts'], resource_plan=plan,
        census_policy=policy, source_structural_checks_performed=True,
        classification_arrays_recounted=False, native_arrays_decoded=False,
        originals_or_queries_replayed=False))
