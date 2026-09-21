"""Freeze all supported null requests, then replay all12 original-only cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time

import numpy as np

from probes import supported_mean_recipe_inputs as source
from probes import supported_mean_null_union as union
from probes import supported_mean_null_replay as replay
from probes.collect_supported_context_population import _source_factory
from probes.freeze_supported_mean_case import load_source_geometry
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, sha, validate_pack


PROTOCOL = 'probes/supported_mean_replay_protocol.md'
NEW_PRODUCERS = set(source.NEW_PRODUCERS) | set(union.NEW_PRODUCERS) | set(replay.NEW_PRODUCERS) | {
    'probes/replay_supported_mean_pack.py', 'eval/test_supported_mean_replay_integration.py',
    'probes/collect_supported_context_population.py', PROTOCOL,
}
POLICY = dict(schema='supported_mean_original_null_replay_pack_v1',
    all12_recipe_authentication_before_geometry=True,
    all12_null_unions_fixed_before_original_replay=True,
    source_frames=49, output_frames=121, all_groups_retained=True,
    null_requests='exact union of all available fixed paired and control footprints',
    raw_values='original float32 and supplied background float32, without subtraction or rounding',
    residual_definition='float64(original) minus float64(background)',
    old_sparse_archives_reused=False, native_rgb_or_errors_accessed=False,
    scoring_performed=False, thresholds_selected=False, native_render_performed=False,
    artifact_free_claim=False)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def resource_plan(cases):
    """Conservative complete-sample storage planning, not measured peak usage."""
    estimates = {}
    for key, spec in sorted(cases.items()):
        shape = spec['screen_shape']
        _require(isinstance(shape, list) and len(shape) == 2
            and all(type(value) is int and value > 0 for value in shape)
            and shape[0]*shape[1] <= 4_194_304, 'bounded exact replay screen geometry required')
        n = shape[0]*shape[1]
        estimates[key] = dict(peak_planning_bytes=n*512+(512 << 20),
            uncompressed_output_planning_bytes=49*n*40+n*8+(64 << 20))
    return dict(workers=1, cases=estimates, population_reduced=False,
        peak_planning_bytes=max(value['peak_planning_bytes'] for value in estimates.values()),
        uncompressed_output_planning_bytes=sum(value['uncompressed_output_planning_bytes']
            for value in estimates.values()), measured_rss=False, compression_assumed=False)


def run(recipe_report, output, *, expected_sha256, input_loader=None, source_factory=None):
    """Replay complete fixed geometry with no threshold or candidate rendering.

    Optional input/source factories are explicit synthetic-control injections.
    Union collection and replay leaves themselves cannot be replaced by hooks.
    Partial output is retained, and no incomplete suite gets a completion root.
    """
    import cv2
    cv2.setNumThreads(1)
    started, output = time.monotonic(), Path(output).resolve()
    _require(not output.exists(), 'fresh original-null replay output required')
    inputs = (input_loader or source.load_inputs)(recipe_report, expected_sha256=expected_sha256)
    input_token, policy_token = _json(inputs), _json(POLICY)
    policy = json.loads(policy_token)
    for name in ('cases', 'source_items', 'case_items', 'case_reports', 'census_source_items'):
        validate_pack(inputs[name])
    _require(inputs['recipe_report'] == str(Path(recipe_report).resolve())
        and inputs['recipe_sha256'] == expected_sha256, 'complete explicitly pinned recipe input required')
    runtime = dict(numpy=np.__version__, opencv=cv2.__version__)
    plan = resource_plan(inputs['cases'])
    parent = output.parent
    while not parent.exists():
        parent = parent.parent
    _require(plan['peak_planning_bytes'] <= 8 << 30
        and plan['uncompressed_output_planning_bytes'] <= 128 << 30
        and shutil.disk_usage(parent).free >= plan['uncompressed_output_planning_bytes'],
        'complete original replay exceeds memory or storage planning capacity')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    _require(all(producers.get(name) == digest for name, digest in inputs['producers'].items()),
        'inherited recipe producers changed before replay preparation')
    testing = dict(input_loader=input_loader is not None, source_factory=source_factory is not None)
    design = dict(status='complete_recipe_pack_fixed_before_union_materialization',
        policy=policy, recipe_report=inputs['recipe_report'], recipe_sha256=expected_sha256,
        census_report=inputs['census_report'], census_sha256=inputs['census_sha256'],
        cases=inputs['cases'], source_items=inputs['source_items'],
        case_items=inputs['case_items'], census_source_items=inputs['census_source_items'],
        input_bindings=inputs['bindings'], producers=producers, runtime=runtime,
        resource_plan=plan, testing_injections=testing)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    outputs = {str(output/'suite-design.json'): sha(output/'suite-design.json')}
    unions, completed = {}, {}
    totals = Counter()

    def closure(*, all_files=False):
        _require(_json(inputs) == input_token and _json(POLICY) == policy_token,
            'fixed recipe metadata or replay policy changed')
        _require(runtime == dict(numpy=np.__version__, opencv=cv2.__version__),
            'numerical runtime changed during replay')
        verify_producers(output, producers)
        if all_files:
            verify_files(inputs['bindings'])
            verify_files(outputs)

    for key in sorted(inputs['cases']):
        item = union.collect_case_union(inputs['case_items'][key], output/'unions'/key)
        report = union.read(item['path'])
        _require(item['key'] == key and report['case_recipe'] == inputs['case_items'][key]
            and report['source_geometry'] == inputs['source_items'][key],
            'null union substituted recipe/source association')
        outputs = merge_bindings(outputs, report['output_bindings'], {item['path']: item['sha256']})
        unions[key] = json.loads(_json(item))
        totals.update(item['counts'])
        closure()
    validate_pack(unions)
    for name in ('groups', 'candidate_occurrences', 'frames', 'chunks'):
        _require(totals[name] == inputs['counts'][name], 'full null union population differs: '+name)
    closure(all_files=True)
    marker_path = output/'all-null-unions-frozen.json'
    atomic_json(marker_path, dict(status='all12_null_unions_fixed_before_original_replay',
        recipe_sha256=expected_sha256, suite_design_sha256=outputs[str(output/'suite-design.json')],
        cases=unions, counts=dict(totals), output_bindings=dict(outputs)), exclusive=True)
    outputs[str(marker_path)] = sha(marker_path)
    # There is no source factory call above this complete geometry marker.
    for key, spec in sorted(inputs['cases'].items()):
        closure()
        verify_files(outputs)
        geometry = load_source_geometry(inputs['source_items'][key])
        facade = (source_factory or _source_factory)(json.loads(_json(spec)))
        item = replay.replay_case(facade, spec, inputs['census_source_items'][key], geometry,
            union.iter_coordinates(unions[key]), output/'originals'/key)
        del facade, geometry
        provider = replay.load_provider(item)
        provider.verify()
        provider.close()
        report = union.read(item['path'])
        _require(item['key'] == key, 'original replay substituted case identity')
        _require({str(row['source_id']): row['sample_count'] for row in report['sources']}
            == union.read(unions[key]['path'])['source_samples'],
            'original replay omitted required null coordinates')
        outputs = merge_bindings(outputs, report['output_bindings'], {item['path']: item['sha256']})
        completed[key] = json.loads(_json(item))
        closure()
        print(key, 'all49 original-null sources replayed', flush=True)
    validate_pack(completed)
    closure(all_files=True)
    report = dict(status='complete_supported_mean_original_null_replay', policy=policy,
        recipe_report=inputs['recipe_report'], recipe_sha256=expected_sha256,
        census_report=inputs['census_report'], census_sha256=inputs['census_sha256'],
        cases=completed, unions=unions, counts=dict(totals), input_bindings=inputs['bindings'],
        output_bindings=outputs, producers=producers, runtime=runtime, resource_plan=plan,
        testing_injections=testing, suite_design_sha256=outputs[str(output/'suite-design.json')],
        all_null_unions_frozen_sha256=outputs[str(marker_path)],
        all_bound_files_unchanged=True, scoring_performed=False,
        native_render_performed=False, artifact_free_claim=False,
        elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe-report', type=Path, required=True)
    parser.add_argument('--recipe-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.recipe_report, args.out, expected_sha256=args.recipe_sha256)


if __name__ == '__main__':
    main()
