"""Freeze complete supported-V26 geometry recipes before residual access."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time

import numpy as np

from probes import freeze_supported_mean_case as leaf
from probes import supported_mean_inputs as source
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, sha, validate_pack
from probes.supported_mean_geometry import POLICY as GEOMETRY_POLICY


PROTOCOL = 'probes/supported_mean_pack_protocol.md'
NEW_PRODUCERS = set(source.NEW_PRODUCERS) | set(leaf.NEW_PRODUCERS) | {
    'probes/freeze_supported_mean_pack.py', 'eval/test_freeze_supported_mean_pack.py',
    'eval/test_supported_mean_recipe_integration.py',
    'probes/run_bucket_regression.py', 'probes/run_regression.py',
    'probes/run_null_component_regression.py', PROTOCOL,
}
POLICY = dict(schema='supported_mean_geometry_recipe_pack_v1', geometry=GEOMETRY_POLICY,
    all12_required=True, all121_frames_recounted=True,
    population='every candidate in the complete fresh current-V26 supported census',
    empty_and_uncalibratable_groups_retained=True,
    representation='complete compact deterministic geometry recipes',
    anchors_materialized=False, all12_recipes_fixed_before_residuals=True,
    source_residuals_accessed=False, native_rgb_or_errors_accessed=False,
    thresholds_selected=False, native_renderer_changed=False)
CENSUS_COUNTS = ('total_pixels', 'accepted_supported', 'candidate_occurrences',
                 'both_exterior_candidates', 'non_both_exterior_candidates')
MAX_PLANNED_MEMORY = 8 << 30
MAX_PLANNED_OUTPUT = 128 << 30


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def resource_plan(inputs, rows, chunk_size):
    """Size serial geometry work from the complete census, never choose a subset.

    These are conservative planning estimates, not measured peak RSS or a
    compression guarantee. A refusal preserves the full intended population.
    """
    _require(type(rows) is int and 1 <= rows <= 256, 'row-strip height must be in [1,256]')
    _require(type(chunk_size) is int and 1 <= chunk_size <= 500,
             'geometry chunks must contain at most500 groups')
    estimates = {}
    for key, spec in sorted(inputs['cases'].items()):
        shape = spec['screen_shape']
        _require(isinstance(shape, list) and len(shape) == 2
                 and all(type(v) is int and v > 0 for v in shape)
                 and shape[0]*shape[1] <= 4_194_304, 'bounded exact screen geometry required')
        frames = inputs['case_reports'][key]['frames']
        _require(len(frames) == 121 and [f['output_index'] for f in frames] == list(range(121)),
                 'complete ordered all121 census frames required')
        groups = [f['counts']['groups'] for f in frames]
        n = shape[0]*shape[1]
        _require(all(type(g) is int and 0 <= g <= n for g in groups),
                 'bounded complete frame group counts required')
        # One decoded screen frame, strip work, bounded chunk and metadata.
        chunks = sum((count+chunk_size-1)//chunk_size for count in groups)
        estimates[key] = dict(groups=sum(groups), chunks=chunks, screen_pixels=n,
            peak_planning_bytes=n*512 + min(rows, shape[0])*shape[1]*512
                + chunk_size*(256 << 10) + (512 << 20),
            uncompressed_output_planning_bytes=n*8 + sum(groups)*256
                + chunks*(64 << 10) + (16 << 20))
    return dict(workers=1, rows=rows, chunk_size=chunk_size, cases=estimates,
        peak_planning_bytes=max(item['peak_planning_bytes'] for item in estimates.values()),
        uncompressed_output_planning_bytes=sum(
            item['uncompressed_output_planning_bytes'] for item in estimates.values()),
        measured_rss=False, compression_assumed=False, group_population_reduced=False)


def run(census_report, output, *, expected_sha256, rows=128, chunk_size=500,
        input_loader=None, case_freezer=None):
    """Publish recipes only after all twelve complete cases and bindings agree.

    Optional callables exist for explicit tiny controls and are recorded in the
    artifact. There is no residual provider, target renderer or scoring hook.
    Partial directories cannot be overwritten or silently resumed.
    """
    import cv2
    cv2.setNumThreads(1)
    started, output = time.monotonic(), Path(output).resolve()
    _require(not output.exists(), 'fresh supported geometry output directory required')
    original_policy = _json(POLICY)
    policy = json.loads(original_policy)
    runtime = dict(numpy=np.__version__, opencv=cv2.__version__)
    inputs = (input_loader or source.load_inputs)(census_report, expected_sha256=expected_sha256)
    input_bytes = _json(inputs)
    for name in ('cases', 'source_cases', 'case_reports', 'case_receipts'):
        validate_pack(inputs[name])
    _require(inputs['census_sha256'] == expected_sha256
             and inputs['census_report'] == str(Path(census_report).resolve()),
             'loader must retain the explicitly pinned complete census')
    _require(_json(POLICY) == original_policy, 'geometry policy changed during input loading')
    plan = resource_plan(inputs, rows, chunk_size)
    parent = output.parent
    while not parent.exists():
        parent = parent.parent
    _require(plan['peak_planning_bytes'] <= MAX_PLANNED_MEMORY
             and plan['uncompressed_output_planning_bytes'] <= MAX_PLANNED_OUTPUT
             and shutil.disk_usage(parent).free >= plan['uncompressed_output_planning_bytes'],
             'complete geometry exceeds memory or output planning capacity')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    _require(all(producers.get(name) == digest for name, digest in inputs['producers'].items()),
             'inherited census producer changed before geometry freeze')
    testing = dict(input_loader=input_loader is not None, case_freezer=case_freezer is not None)
    design = dict(status='complete_census_fixed_before_any_geometry', policy=policy,
        census_report=inputs['census_report'], census_sha256=expected_sha256,
        corpus_sha256=inputs['corpus_sha256'], accepted_run=inputs['accepted_run'],
        accepted_receipts=inputs['accepted_receipts'], cases=inputs['cases'],
        source_cases=inputs['source_cases'], case_receipts=inputs['case_receipts'],
        input_bindings=inputs['bindings'], producers=producers, resource_plan=plan,
        testing_injections=testing, runtime=runtime)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    outputs = {str(output/'suite-design.json'): sha(output/'suite-design.json')}
    completed, totals = {}, Counter()

    def closure(*, all_files=False):
        _require(_json(inputs) == input_bytes and _json(POLICY) == original_policy,
                 'frozen geometry inputs or policy metadata changed')
        _require(runtime == dict(numpy=np.__version__, opencv=cv2.__version__),
                 'geometry numerical runtime changed')
        verify_producers(output, producers)
        verify_files(outputs)
        if all_files:
            verify_files(inputs['bindings'])

    closure(all_files=True)
    for key, spec in sorted(inputs['cases'].items()):
        directory = output/'cases'/key
        item = (case_freezer or leaf.freeze_case)(spec, inputs['source_cases'][key],
            inputs['case_receipts'][key], directory, rows=rows, chunk_size=chunk_size)
        _require(item['key'] == key and key not in completed
                 and item['path'] == str(directory/'report.json'),
                 'geometry completion substituted or duplicated its case')
        bound = leaf.verify_case_outputs(item, spec, inputs['source_cases'][key],
                                         inputs['case_receipts'][key])
        _require(all(item['counts'][name] == inputs['case_reports'][key]['counts'][name]
                     for name in CENSUS_COUNTS), 'geometry discarded part of the supported census')
        _require(item['counts']['groups'] == plan['cases'][key]['groups'],
                 'geometry group roster differs from the complete census')
        outputs = merge_bindings(outputs, bound, {item['path']: item['sha256']})
        completed[key] = json.loads(_json(item))
        totals.update(item['counts'])
        closure()
        print(key, 'complete supported geometry recipes frozen', item['counts'], flush=True)
    validate_pack(completed)
    _require(all(totals[name] == inputs['counts'][name] for name in CENSUS_COUNTS),
             'full supported geometry occurrence population differs from census')
    closure(all_files=True)
    report = dict(status='complete_supported_mean_geometry_recipes_before_residuals',
        policy=policy, census_report=inputs['census_report'], census_sha256=expected_sha256,
        corpus_sha256=inputs['corpus_sha256'], accepted_run=inputs['accepted_run'],
        accepted_receipts=inputs['accepted_receipts'], cases=completed, counts=dict(totals),
        input_bindings=inputs['bindings'], output_bindings=outputs, producers=producers,
        suite_design_sha256=outputs[str(output/'suite-design.json')], resource_plan=plan,
        testing_injections=testing, runtime=runtime, all_bound_files_unchanged=True,
        anchors_materialized=False, anchor_statistics=None,
        original_residual_replay_performed=False, calibration_performed=False,
        native_render_performed=False, artifact_free_claim=False,
        elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--census-report', type=Path, required=True)
    parser.add_argument('--census-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=128)
    parser.add_argument('--chunk-size', type=int, default=500)
    args = parser.parse_args()
    run(args.census_report, args.out, expected_sha256=args.census_sha256,
        rows=args.rows, chunk_size=args.chunk_size)


if __name__ == '__main__':
    main()
