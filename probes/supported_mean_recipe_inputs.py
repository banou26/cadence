"""Authenticate a complete compact geometry recipe pack before null replay.

The caller supplies the explicit root SHA256. All twelve metadata/file graphs
authenticate before source or recipe arrays are decoded. Existing census and
case structural verifiers then check the arrays, without original RGB, native
mask/error decoding, residual access, anchor selection or score computation.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from probes import freeze_supported_mean_case as leaf
from probes import freeze_supported_mean_pack as pack
from probes import supported_mean_inputs as census
from probes.run_bucket_regression import verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, sha, validate_pack


NEW_PRODUCERS = set(pack.NEW_PRODUCERS) | {
    'probes/supported_mean_recipe_inputs.py', 'eval/test_supported_mean_recipe_inputs.py',
}
COUNT_FIELDS = (*pack.CENSUS_COUNTS, 'groups', 'frames', 'chunks', 'disabled_frames')
_require, _json, _read = census._require, census._json, census._read
_digest, _registry, _counts = census._digest, census._registry, census._counts


def load_inputs(recipe_report, *, expected_sha256):
    """Return detached complete specs, recipe/source items and authenticated graph.

    source_items are saved three-array geometry receipts, case_items are recipe
    case receipts. census_source_items/census_case_items retain the original
    fresh census associations. No large source/recipe arrays are retained.
    Authentication is not numerical accuracy, native acceptance or permission
    to change this population based on later residuals.
    """
    path = Path(recipe_report).resolve()
    _require(path.name == 'report.json' and _digest(expected_sha256), 'explicit recipe report SHA256 required')
    root = path.parent
    verify_files({str(path): expected_sha256})
    report = _read(path)
    policy = deepcopy(pack.POLICY)
    runtime = dict(numpy=np.__version__, opencv=cv2.__version__)
    testing = dict(input_loader=False, case_freezer=False)
    _require(report['status'] == leaf.STATUS and _json(report['policy']) == _json(policy)
        and report['all_bound_files_unchanged'] is True
        and report['anchors_materialized'] is False and report['anchor_statistics'] is None
        and all(report[name] is False for name in ('original_residual_replay_performed',
            'calibration_performed', 'native_render_performed', 'artifact_free_claim'))
        and _json(report['testing_injections']) == _json(testing)
        and _json(report['runtime']) == _json(runtime),
        'complete non-injected residual-blind recipe pack and matching runtime required')
    validate_pack(report['cases'])
    inputs = _registry(report['input_bindings'], 'recipe input bindings')
    outputs = _registry(report['output_bindings'], 'recipe output bindings')
    graph = merge_bindings(inputs, outputs, {str(path): expected_sha256})
    verify_files(graph)

    def document(file, bindings, expected=None):
        file = Path(file).resolve()
        digest = bindings.get(str(file))
        _require(_digest(digest) and (expected is None or digest == expected),
            'missing or different bound metadata: '+str(file))
        verify_files({str(file): digest})
        return _read(file)

    design_path = root/'suite-design.json'
    design = document(design_path, outputs, report['suite_design_sha256'])
    census_path = Path(report['census_report'])
    _require(str(census_path.resolve()) == str(census_path) and census_path.name == 'report.json'
        and _digest(report['census_sha256']), 'absolute explicitly bound source census required')
    source_report = document(census_path, inputs, report['census_sha256'])
    census_root = census_path.parent
    source_design = document(census_root/'suite-design.json', inputs, source_report['suite_design_sha256'])
    cases, case_items = design['cases'], report['cases']
    source_cases, census_cases = design['source_cases'], design['case_receipts']
    for mapping in (cases, source_cases, census_cases, source_report['cases'], source_report['source_cases']):
        validate_pack(mapping)
    _require(design['status'] == 'complete_census_fixed_before_any_geometry'
        and _json(design['policy']) == _json(policy)
        and _json(design['testing_injections']) == _json(testing)
        and _json(design['runtime']) == _json(runtime)
        and design['input_bindings'] == inputs
        and design['census_report'] == str(census_path)
        and design['census_sha256'] == report['census_sha256']
        and _json(cases) == _json(source_design['cases'])
        and _json(source_cases) == _json(source_report['source_cases'])
        and _json(census_cases) == _json(source_report['cases']),
        'complete recipe design and original census associations differ')
    for name in ('corpus_sha256', 'accepted_run', 'accepted_receipts'):
        _require(_json(design[name]) == _json(report[name]) == _json(source_report[name]),
            'recipe/census accepted provenance differs: '+name)

    # Reconstruct the source loader's graph before calling any array decoder.
    inherited = census._producer_registry(source_design['producers'])
    inherited_files = {str(ROOT/name): digest for name, digest in inherited.items()}
    inherited_files.update({str(census_root/'producers'/name): digest for name, digest in inherited.items()})
    expected_inputs = merge_bindings(_registry(source_report['input_bindings'], 'source census inputs'),
        _registry(source_report['output_bindings'], 'source census outputs'), inherited_files,
        {str(census_path): report['census_sha256']})
    _require(inputs == expected_inputs, 'exact full census input closure differs')
    producers = census._producer_registry(report['producers'])
    expected_producers = dict(inherited)
    for name in pack.NEW_PRODUCERS:
        digest = sha(ROOT/name)
        _require(name not in expected_producers or expected_producers[name] == digest,
            'inherited recipe producer differs from its live added producer')
        expected_producers[name] = digest
    _require(producers == expected_producers == design['producers'],
        'exact inherited/additional recipe producer closure differs')
    producer_files = {str(ROOT/name): digest for name, digest in producers.items()}
    producer_files.update({str(root/'producers'/name): digest for name, digest in producers.items()})
    graph = merge_bindings(graph, producer_files)
    verify_producers(root, producers)
    source_bodies = {}
    for key, item in sorted(census_cases.items()):
        source_bodies[key] = document(item['path'], inputs, item['sha256'])
    plan = report['resource_plan']
    _require(_json(plan) == _json(design['resource_plan'])
        and _json(plan) == _json(pack.resource_plan(dict(cases=cases, case_reports=source_bodies),
            plan['rows'], plan['chunk_size'])), 'complete deterministic recipe resource plan differs')

    bodies, geometry_items, total = {}, {}, Counter()
    reconstructed = {str(design_path): outputs[str(design_path)]}
    for key, item in sorted(case_items.items()):
        spec, source_item, census_item = cases[key], source_cases[key], census_cases[key]
        directory = root/'cases'/key
        _require(set(item) == {'key', 'path', 'sha256', 'counts', 'input_bindings', 'output_bindings'}
            and spec['key'] == item['key'] == key and item['path'] == str(directory/'report.json')
            and Path(item['path']).resolve().is_relative_to(root), 'exact suite-owned recipe case receipt required')
        body = document(item['path'], outputs, item['sha256'])
        _require(body['status'] == leaf.STATUS and body['key'] == key
            and _json(body['policy']) == _json(leaf.POLICY)
            and body['anchors_materialized'] is False and body['anchor_statistics'] is None
            and body['source_context'] == source_item and body['census_case'] == census_item
            and body['rows'] == plan['rows'] and body['chunk_size'] == plan['chunk_size']
            and len(body['frames']) == 121, 'complete unmaterialized all121 recipe case required')
        selector_files = leaf._selector_files(body['selector_binding'])
        expected_case_inputs = merge_bindings(source_bodies[key]['input_bindings'],
            source_bodies[key]['output_bindings'], {census_item['path']: census_item['sha256']}, selector_files)
        _require(_registry(body['input_bindings'], 'case inputs') == expected_case_inputs
            and item['input_bindings'] == expected_case_inputs, 'recipe case source/census/selector input closure differs')
        geometry_item = body['source_geometry']
        _require(set(geometry_item) == {'path', 'sha256', 'arrays_path', 'arrays_sha256'}
            and geometry_item['path'] == str(directory/'source-geometry.json')
            and geometry_item['arrays_path'] == str(directory/'source-geometry.npz')
            and all(Path(geometry_item[name]).resolve().is_relative_to(root) for name in ('path', 'arrays_path')),
            'exact saved source geometry association required')
        case_outputs = leaf._files(geometry_item)
        geometry_body = document(geometry_item['path'], outputs, geometry_item['sha256'])
        _require(geometry_body['case_id'] == key and geometry_body['source_context'] == source_item
            and geometry_body['source_hashes'] == spec['source_hashes']
            and geometry_body['source_roster'] == spec['source_roster'], 'saved geometry source roster differs')
        groups = chunks = 0
        recounted = Counter()
        for index, (frame, original) in enumerate(zip(body['frames'], source_bodies[key]['frames'], strict=True)):
            _require(type(frame['output_index']) is int and frame['output_index'] == index
                and frame['contract'] == original['contract'] and frame['counts'] == original['counts']
                and frame['census_arrays_path'] == original['arrays_path']
                and frame['census_arrays_sha256'] == original['arrays_sha256'],
                'every original frame, group population and geometry must remain associated')
            frame_groups = frame_mass = 0
            for chunk in frame['chunks']:
                _require(set(chunk) == leaf.CHUNK_FIELDS
                    and chunk['path'] == str(directory/'chunks'/f'{chunks:05d}.json')
                    and chunk['arrays_path'] == str(directory/'chunks'/f'{chunks:05d}.npz')
                    and type(chunk['output_index']) is int and chunk['output_index'] == index
                    and type(chunk['group_count']) is int and 1 <= chunk['group_count'] <= plan['chunk_size']
                    and type(chunk['first_group_id']) is int and chunk['first_group_id'] == groups
                    and type(chunk['last_group_id']) is int and chunk['last_group_id'] == groups+chunk['group_count']-1
                    and type(chunk['candidate_occurrences']) is int and chunk['candidate_occurrences'] > 0
                    and all(Path(chunk[name]).resolve().is_relative_to(root) for name in ('path', 'arrays_path')),
                    'complete bounded increasing frame recipe chunks required')
                case_outputs = merge_bindings(case_outputs, leaf._files(chunk))
                groups += chunk['group_count']; chunks += 1
                frame_groups += chunk['group_count']; frame_mass += chunk['candidate_occurrences']
            _require(frame_groups == original['counts']['groups']
                and frame_mass == original['counts']['candidate_occurrences'], 'recipe lost groups or occurrence mass')
            recounted.update({name: original['counts'][name] for name in pack.CENSUS_COUNTS})
        recounted.update(groups=groups, chunks=chunks, frames=121,
            disabled_frames=sum(bool(frame['contract']['clean'] or frame['contract']['anchor']) for frame in body['frames']))
        _counts(body['counts'], COUNT_FIELDS, 'recipe case counts')
        _require(dict(recounted) == body['counts'] == item['counts']
            and body['output_bindings'] == item['output_bindings'] == case_outputs,
            'complete recipe case artifact or count closure differs')
        reconstructed = merge_bindings(reconstructed, expected_case_inputs, case_outputs,
            {item['path']: item['sha256']})
        total.update(body['counts'])
        bodies[key], geometry_items[key] = body, geometry_item
    _require(reconstructed == outputs, 'exact all12 recipe output closure differs')
    _counts(report['counts'], COUNT_FIELDS, 'recipe root counts')
    _require(dict(total) == report['counts']
        and all(total[name] == source_report['counts'][name] for name in pack.CENSUS_COUNTS),
        'complete all12 recipe population differs from census')

    state = dict(report=report, design=design, bodies=bodies, cases=cases, graph=graph, producers=producers)
    token = _json(state)
    verify_files(graph)
    authenticated_census = census.load_inputs(census_path, expected_sha256=report['census_sha256'])
    _require(authenticated_census['bindings'] == inputs and authenticated_census['cases'] == cases
        and authenticated_census['source_cases'] == source_cases
        and authenticated_census['case_receipts'] == census_cases
        and authenticated_census['case_reports'] == source_bodies,
        'independent census loader returned a different complete source graph')
    for key, item in sorted(case_items.items()):
        checked = leaf.verify_case_outputs(item, cases[key], source_cases[key], census_cases[key])
        expected = merge_bindings(item['input_bindings'], item['output_bindings'], {item['path']: item['sha256']})
        _require(checked == expected, 'recipe case verifier returned a different file closure')
    _require(_json(state) == token and _json(pack.POLICY) == _json(policy)
        and dict(numpy=np.__version__, opencv=cv2.__version__) == runtime,
        'authenticated recipe metadata, policy or runtime changed during verification')
    verify_files(graph)
    verify_producers(root, producers)
    return deepcopy(dict(cases=cases, source_items=geometry_items, case_items=case_items,
        case_reports=bodies, census_source_items=source_cases, census_case_items=census_cases,
        bindings=graph, producers=producers, counts=report['counts'], resource_plan=plan,
        recipe_report=str(path), recipe_sha256=expected_sha256,
        census_report=str(census_path), census_sha256=report['census_sha256'],
        corpus_sha256=report['corpus_sha256'], accepted_run=report['accepted_run'],
        accepted_receipts=report['accepted_receipts'], policy=policy, runtime=runtime,
        complete_recipe_population_authenticated=True, anchors_materialized=False,
        anchor_statistics=None, original_residuals_accessed=False,
        native_arrays_decoded=False, artifact_free_claim=False))
