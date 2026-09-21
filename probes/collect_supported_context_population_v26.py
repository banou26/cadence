"""Collect fresh V26 supported contexts before any replacement or scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time

from probes import collect_supported_context_population as primitive
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack
from probes.supported_context_v26_case import collect_case, verify_case_outputs
from probes.supported_context_v26_inputs import POLICY, NEW_PRODUCERS as INPUT_PRODUCERS, load_inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/supported_context_population_v26_protocol.md'
NEW_PRODUCERS = set(primitive.NEW_PRODUCERS) | set(INPUT_PRODUCERS) | {
    'probes/collect_supported_context_population_v26.py',
    'eval/test_supported_context_population_v26_collection.py',
    'probes/supported_context_v26_case.py', 'eval/test_supported_context_v26_case.py',
    PROTOCOL,
}
DEFAULT_ROWS = primitive.DEFAULT_ROWS
MAX_MEMORY = primitive.MAX_MEMORY
MAX_OUTPUT = primitive.MAX_OUTPUT
COUNT_FIELDS = ('total_pixels', 'accepted_supported', 'candidate_occurrences',
    'both_exterior_candidates', 'non_both_exterior_candidates')


def _serialized(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def verify_source_output(item, spec, directory):
    """Bind a complete fresh original archive to its exact case directory.

    The shared decoder checks all49 absolute IDs, fingerprints, array shapes,
    background words, visibility and censor fields. It never opens target RGB.
    """
    if (item['key'] != spec['key']
            or item['path'] != str((directory/'source-report.json').resolve())
            or item['arrays_path'] != str((directory/'source-contexts.npz').resolve())):
        raise ValueError('fresh source receipt must name its exact case artifacts')
    primitive._load_source(item, spec)
    return merge_bindings({item['path']: item['sha256']},
        {item['arrays_path']: item['arrays_sha256']})


def run(args, *, input_loader=None, source_collector=None, case_collector=None):
    """Freeze all12 source contracts and fresh originals before query contexts.

    This is a sizing census, not a replacement estimator or accuracy result.
    Refusals and interruptions retain partial output without a completion root.
    Existing output directories cannot be resumed or overwritten.
    """
    import cv2
    cv2.setNumThreads(1)
    started, output = time.monotonic(), Path(args.out).resolve()
    policy_bytes = _serialized(POLICY)
    policy = json.loads(policy_bytes)
    if output.exists():
        raise ValueError('fresh V26 census directory required; partial evidence is preserved')
    inputs = (input_loader or load_inputs)()
    if _serialized(POLICY) != policy_bytes:
        raise ValueError('V26 census policy changed during input loading')
    validate_pack(inputs['cases'])
    input_bytes = _serialized(inputs)
    plan = primitive.resource_plan(inputs['cases'], args.rows)
    if (plan['peak_planning_bytes'] > MAX_MEMORY or plan['uncompressed_output_bound'] > MAX_OUTPUT
            or shutil.disk_usage(output.parent).free < plan['uncompressed_output_bound']):
        raise ValueError('V26 census memory/storage planning bound exceeded before originals')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('accepted producer changed before V26 census freeze')
    design_path = output/'suite-design.json'
    atomic_json(design_path, dict(status='all_twelve_frozen_before_original_access',
        policy=policy, cases=inputs['cases'], source_dependency_bindings=inputs['bindings'],
        producers=producers, accepted_run=inputs['accepted_run'],
        accepted_receipts=inputs['accepted_receipts'], corpus_sha256=inputs['corpus_sha256'],
        resource_plan=plan, old_population_archives_reused=False), exclusive=True)
    design_hash = primitive.contexts.sha(design_path)
    outputs = {str(design_path): design_hash}

    def closure():
        if _serialized(inputs) != input_bytes or _serialized(POLICY) != policy_bytes:
            raise ValueError('frozen V26 census input metadata or policy changed')
        verify_files(merge_bindings(inputs['bindings'], outputs))
        verify_producers(output, producers)

    sources = {}
    closure()
    for key, spec in sorted(inputs['cases'].items()):
        directory = output/'sources'/key
        item = (source_collector or primitive.collect_sources)(spec, directory)
        outputs = merge_bindings(outputs, verify_source_output(item, spec, directory))
        sources[key] = json.loads(_serialized(item))
        print(key, 'fresh original contexts complete before queries', flush=True)
    validate_pack(sources)
    closure()
    marker = output/'all-sources-frozen.json'
    atomic_json(marker, dict(status='all_twelve_complete_before_any_query',
        policy=policy, cases=sources, bindings=outputs,
        suite_design_sha256=design_hash, original_frames_per_case=49,
        source_passes_per_case=3, query_context_access=False), exclusive=True)
    outputs = merge_bindings(outputs, {str(marker): primitive.contexts.sha(marker)})
    frozen_sources = _serialized(sources)
    completed, totals = {}, Counter()
    for key, spec in sorted(inputs['cases'].items()):
        closure()
        if _serialized(sources) != frozen_sources:
            raise ValueError('all-twelve fresh source receipt metadata changed')
        directory = output/'cases'/key
        item = (case_collector or collect_case)(spec, sources[key], directory, rows=args.rows)
        if (item['key'] != key or key in completed
                or item['path'] != str((directory/'report.json').resolve())):
            raise ValueError('query completion substituted or duplicated a case artifact')
        if set(item['counts']) != set(COUNT_FIELDS):
            raise ValueError('complete V26 supported population count fields required')
        outputs = merge_bindings(outputs, verify_case_outputs(item, spec, sources[key]))
        completed[key] = json.loads(_serialized(item))
        totals.update(item['counts'])
        print(key, 'fresh V26 supported population complete', item['counts'], flush=True)
    validate_pack(completed)
    closure()
    if _serialized(sources) != frozen_sources:
        raise ValueError('all-twelve fresh source receipt metadata changed')
    report = dict(status='complete_source_only_v26_supported_census', policy=policy,
        cases=completed, source_cases=sources, counts=dict(totals),
        suite_design_sha256=design_hash, corpus_sha256=inputs['corpus_sha256'],
        accepted_run=inputs['accepted_run'], accepted_receipts=inputs['accepted_receipts'],
        input_bindings=inputs['bindings'], output_bindings=outputs,
        all_bound_files_unchanged=True, all_twelve_sources_frozen_before_query_contexts=True,
        old_population_archives_reused=False, resource_plan=plan,
        native_render_performed=False, accuracy_or_artifact_free_claim=False,
        elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=DEFAULT_ROWS)
    run(parser.parse_args())
