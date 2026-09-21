"""All12 original-only mean archives for independently testable grain trials."""
import argparse
from pathlib import Path
import shutil
import time

from probes import accepted_identity_inputs as accepted
from probes.opaque_trial_inputs import prepare_trial_case
from probes.paired_mean_sources import collect_tables, load_tables, save_tables
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack


PROTOCOL = 'probes/paired_mean_source_pack_protocol.md'
NEW_PRODUCERS = accepted.NEW_PRODUCERS | {
    'probes/collect_paired_mean_sources.py', 'eval/test_paired_mean_source_pack.py', PROTOCOL,
    'probes/paired_mean_sources.py', 'eval/test_paired_mean_sources.py',
    'probes/paired_mean_sources_protocol.md', 'probes/paired_mean_audit.py',
    'eval/test_paired_mean_audit.py', 'probes/paired_mean_audit_protocol.md',
    'cadence/fable_grain_overlay.py', 'eval/test_fable_grain_overlay.py',
}
POLICY = dict(schema='all12_original_only_paired_mean_sources_v1', reference='accepted V26',
    all12_frozen_before_source=True, all49_originals_per_case=True,
    inherited_original_passes=10, additional_mean_original_passes=1,
    query_access=False, target_access=False, calibration_access=False, native_candidate=False,
    complete_both_artwork_tables=True, worker_count=1, archive_reloaded_before_completion=True)
MAX_MEMORY = 16 << 30
MAX_OUTPUT = 64 << 30


def resource_plan(cases):
    """Conservative planning bound, not measured process or codec memory."""
    validate_pack(cases)
    peaks, outputs = {}, {}
    for key, row in cases.items():
        fit = row[7]
        h, w = fit['screen_shape']; lh, lw = fit['local_shape']
        if (any(type(v) is not int or v < 1 for v in (h, w, lh, lw))
                or max(h*w, lh*lw) > 4_194_304):
            raise ValueError('bounded fixed screen and canonical dimensions required')
        raw = 49*lh*lw*25+49*24
        peaks[key] = 4*raw+h*w*1024+lh*lw*512+(2 << 30)
        outputs[key] = 2*raw+(32 << 20)
    return dict(workers=1, per_case_peak_bytes=peaks, peak_planning_bytes=max(peaks.values()),
        per_case_output_bytes=outputs, output_planning_bytes=sum(outputs.values())+(512 << 20),
        maximum_memory_bytes=MAX_MEMORY, maximum_output_bytes=MAX_OUTPUT,
        codec_memory_included=False, codecs_used=False)


def collect_case(key, row, opaque_item, directory):
    import cv2
    cv2.setNumThreads(1)
    started = time.monotonic()
    _, prepared, _proposals, opaque_bindings = prepare_trial_case(row, opaque_item)
    if key != prepared.fit['scene_id']+'-'+prepared.fit['condition']:
        raise ValueError('prepared all12 case identity differs')
    tables = collect_tables(prepared)
    item = save_tables(prepared, tables, directory)
    restored, restored_bindings = load_tables(prepared, item)
    if set(restored) != {'a', 'b'}:
        raise ValueError('both restored artworks required')
    bindings = merge_bindings(opaque_bindings, restored_bindings)
    verify_files(bindings)
    detail = dict(status='complete_original_only_mean_case', key=key,
        source_tables=item, original_frames_per_pass=49, inherited_original_passes=10,
        additional_mean_original_passes=1, source_roster=dict(row[1]['source_roster']),
        source_hashes=dict(prepared.fit['source_hashes']), query_target_access=False,
        policy=POLICY, bindings=bindings, opaque_bindings=opaque_bindings,
        elapsed_seconds=time.monotonic()-started)
    path = Path(directory)/'case-report.json'
    atomic_json(path, detail, exclusive=True)
    print(key, 'all49 originals collected, saved and reloaded', flush=True)
    return dict(path=str(path.resolve()), sha256=sha(path), report=detail)


def verify_case_receipt(item, key, row, directory, accepted_bindings):
    """Join both disk receipts and all archive/evidence edges before completion."""
    directory = Path(directory).resolve()
    path = directory/'case-report.json'
    detail = item['report']
    if (item['path'] != str(path) or item['sha256'] != sha(path) or read(path) != detail
            or detail['key'] != key or detail['status'] != 'complete_original_only_mean_case'
            or detail['policy'] != POLICY or detail['query_target_access'] is not False
            or any(type(detail[name]) is not int or detail[name] != value for name, value in
                (('original_frames_per_pass', 49), ('inherited_original_passes', 10),
                 ('additional_mean_original_passes', 1)))
            or detail['source_hashes'] != row[7]['source_hashes']
            or detail['source_roster'] != row[1]['source_roster']):
        raise ValueError('complete disk-bound original-only case receipt required')
    source = detail['source_tables']
    source_path = directory/'report.json'
    report = source['report']
    if (source['path'] != str(source_path) or source['sha256'] != sha(source_path)
            or read(source_path) != report or report['key'] != key
            or report['status'] != 'complete_original_only_context_means'
            or report['source_hashes'] != detail['source_hashes']
            or report['source_roster'] != detail['source_roster']
            or type(report['originals_per_pass']) is not int or report['originals_per_pass'] != 49
            or type(report['additional_original_passes']) is not int or report['additional_original_passes'] != 1
            or report['query_target_access'] is not False or set(report['tables']) != {'a', 'b'}):
        raise ValueError('complete disk-bound source table receipt required')
    archives = {}
    for art, entry in report['tables'].items():
        target = directory/(art+'.npz')
        ids = [i for i in range(49) if report['source_roster'][str(i)] == art]
        if (entry['path'] != str(target) or entry['drawing_id'] != art or entry['source_ids'] != ids
                or entry['source_fingerprints'] != [report['source_hashes'][str(i)] for i in ids]
                or entry['local_shape'] != row[7]['local_shape']
                or entry['screen_shape'] != row[7]['screen_shape']):
            raise ValueError('complete source table artwork/archive association differs')
        archives[str(target)] = entry['sha256']
    if archives != report['output_bindings']:
        raise ValueError('full source table archive registry differs')
    for table in (report['evidence_bindings'], detail['opaque_bindings']):
        if any(accepted_bindings.get(name) != digest for name, digest in table.items()):
            raise ValueError('source verification evidence is not in accepted all12 closure')
    expected = merge_bindings(report['evidence_bindings'], detail['opaque_bindings'],
        archives, {str(source_path): source['sha256']})
    if detail['bindings'] != expected:
        raise ValueError('complete case source/archive binding graph differs')
    bindings = merge_bindings(expected, {str(path): item['sha256']})
    verify_files(bindings)
    return bindings


def run(args, *, input_loader=None, case_collector=None):
    started = time.monotonic()
    output = Path(args.out).resolve()
    if output.exists():
        raise ValueError('fresh all12 mean evidence directory required')
    inputs = (input_loader or accepted.load_trial_inputs)()
    validate_pack(inputs['cases'])
    if set(inputs['references']) != {'v16', 'v21', 'v23', 'v24', 'v25', 'v26'}:
        raise ValueError('complete accepted V26 reference chain required')
    plan = resource_plan(inputs['cases'])
    if (plan['peak_planning_bytes'] > MAX_MEMORY or plan['output_planning_bytes'] > MAX_OUTPUT
            or shutil.disk_usage(output.parent).free < plan['output_planning_bytes']):
        raise ValueError('pre-source mean pack resource refusal')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('inherited producer changed before source evidence freeze')
    design_path = output/'suite-design.json'
    atomic_json(design_path, dict(status='all12_frozen_before_original_access', policy=POLICY,
        accepted_run=str(accepted.ACCEPTED), corpus_sha256=inputs['corpus_sha256'],
        cases=sorted(inputs['cases']), input_bindings=inputs['bindings'],
        producers=producers, resource_plan=plan), exclusive=True)
    bindings = merge_bindings(inputs['bindings'], {str(design_path): sha(design_path)})
    reports, outputs = {}, {}
    collector = case_collector or collect_case
    for key, row in sorted(inputs['cases'].items()):
        item = collector(key, row, inputs['opaque_cases'][key], output/'cases'/key)
        verified = verify_case_receipt(item, key, row, output/'cases'/key, inputs['bindings'])
        reports[key] = item
        outputs = merge_bindings(outputs, verified)
    validate_pack(reports)
    verify_files(bindings)
    verify_files(outputs)
    verify_producers(output, producers)
    marker = output/'all-original-means-frozen.json'
    atomic_json(marker, dict(status='all12_all49_means_complete_without_queries', policy=POLICY,
        cases=reports, bindings=outputs, suite_design_sha256=sha(design_path)), exclusive=True)
    outputs = merge_bindings(outputs, {str(marker): sha(marker)})
    report = dict(status='complete_all12_original_mean_evidence', policy=POLICY,
        accepted_run=str(accepted.ACCEPTED), corpus_sha256=inputs['corpus_sha256'],
        suite_design_sha256=sha(design_path), cases=reports, input_bindings=bindings,
        output_bindings=outputs, resource_plan=plan, all_bound_files_unchanged=True,
        elapsed_seconds=time.monotonic()-started)
    verify_files(bindings)
    verify_files(outputs)
    verify_producers(output, producers)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
