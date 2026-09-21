"""Archive-only, all12 census of adjacent-original holdout groups, without fits."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import time

from cadence.clean_opaque_components import _array_sha
from probes import collect_supported_context_population as archived
from probes.moving_context_validation import read, save_arrays, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import atomic_json, validate_pack
from probes.source_pair_catalog import SourcePairCatalog
from probes.source_pair_population import FLAGS, iter_original_pair_population


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/source_pair_population_protocol.md'
NEW_PRODUCERS = set(archived.NEW_PRODUCERS) | {
    'probes/collect_source_pair_population.py', 'eval/test_source_pair_population_collection.py',
    'probes/source_pair_population.py', 'eval/test_source_pair_population.py',
    'probes/source_pair_catalog.py', 'eval/test_source_pair_catalog.py', PROTOCOL}
POLICY = dict(schema='complete_adjacent_original_population_v1',
    population='all12 cases, Q=1..48 H=Q-1, every screen coordinate, including stationary pairs',
    source_frames=49, source_fps=24,
    selection='source geometry, artwork, exact own-endpoint background groups and censorship only',
    exterior='retained untested, never inferred from canonical archive placeholders',
    exclusions='entire absolute source-ID union, including all artwork and nuisance fitting',
    flags=FLAGS, partition_priority=list(FLAGS),
    eligible='structural fold only, not sufficient artwork, calibration, rank, support or accuracy',
    source_archive_origin='V25 supported-context census source-only archives',
    provenance_boundary='pinned completed source archive and producer receipts; no new original replay',
    archive_source_graph_rechecked=True, inherited_native_graph_rechecked=False,
    original_rgb_read=False, native_support_read=False, native_error_read=False,
    target_render_called=False, fits_computed=False, scores_computed=False,
    source_pairs_are_native_validation=False, v26_population_claim=False,
    threshold_selected=False, unsampled_occurrences=0)


def load_source_census(path, expected_sha256):
    """Bind the source-only subset of a completed all12 context census.

    This deliberately does not load the old native masks, fit coefficients,
    target values or errors. Original/archive correctness is inherited from
    the pinned source producer receipt, not newly independently replayed here.
    """
    path = Path(path).resolve()
    bindings = {str(path): expected_sha256}
    verify_files(bindings)
    report = read(path)
    if report.get('status') != 'complete_source_only_supported_census':
        raise ValueError('a completed source context census is required')
    design_path, marker_path = path.parent/'suite-design.json', path.parent/'all-sources-frozen.json'
    bindings = merge_bindings(bindings, {str(design_path): report['suite_design_sha256'],
        str(marker_path): report['output_bindings'][str(marker_path)]})
    verify_files(bindings)
    design, marker = read(design_path), read(marker_path)
    validate_pack(design['cases'])
    validate_pack(report['source_cases'])
    if (design['status'] != 'all_twelve_frozen_before_original_access'
            or design['policy'] != archived.POLICY or report['policy'] != archived.POLICY
            or marker['status'] != 'all_twelve_complete_before_any_query'
            or marker['suite_design_sha256'] != report['suite_design_sha256']
            or marker['cases'] != report['source_cases']):
        raise ValueError('complete source-first archive association differs')
    cases, source_bindings = {}, {}
    for key, item in sorted(report['source_cases'].items()):
        spec = design['cases'][key]
        if (item['key'] != key or spec['key'] != key
                or Path(item['path']) != path.parent/'sources'/key/'source-report.json'
                or Path(item['arrays_path']) != path.parent/'sources'/key/'source-contexts.npz'):
            raise ValueError('case source archive must occupy its exact census location')
        source_bindings = merge_bindings(source_bindings,
            {item['path']: item['sha256'], item['arrays_path']: item['arrays_sha256']})
        cases[key] = {name: spec[name] for name in
            ('key', 'local_shape', 'screen_shape', 'source_hashes', 'source_roster')}
    if marker['bindings'] != source_bindings:
        raise ValueError('all-source marker has an incomplete or extra archive graph')
    bindings = merge_bindings(bindings, source_bindings,
        producer_bindings(path.parent, design['producers']),
        {str(ROOT/name): digest for name, digest in design['producers'].items()})
    verify_producers(path.parent, design['producers'])
    verify_files(bindings)
    return dict(cases=cases, source_cases=report['source_cases'], bindings=bindings,
        producers=design['producers'], source_report=str(path), source_report_sha256=expected_sha256)


def resource_plan(cases):
    """Refusal bounds for one loaded archive, two context maps and disk catalogs."""
    rows = {}
    for key, spec in cases.items():
        h, w = spec['screen_shape']; lh, lw = spec['local_shape']
        if any(type(v) is not int or v <= 0 for v in (h, w, lh, lw)) or max(h*w, lh*lw) > 4_194_304:
            raise ValueError('bounded positive integer source geometry required')
        source = 49*lh*lw*14+h*w*8
        rows[key] = dict(total_occurrences=48*h*w,
            peak_planning_bytes=3*source+h*w*128+(128 << 20),
            uncompressed_output_bound=48*h*w*128+(64 << 20))
    return dict(cases=rows, workers=1, measured_rss=False,
        peak_planning_bytes=max(row['peak_planning_bytes'] for row in rows.values()),
        uncompressed_output_bound=sum(row['uncompressed_output_bound'] for row in rows.values()))


def collect_case(spec, item, directory, *, source_loader=None):
    """Save every original-pair map and an on-disk exact fold catalog for one case."""
    records, positions, identities = (source_loader or archived._load_source)(item, spec)
    if len(positions) != 49 or identities.tolist() != [spec['source_roster'][str(i)] for i in range(49)]:
        raise ValueError('all49 original poses and artwork identities are required')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    outputs, pairs, totals, partitions, flags = {}, [], Counter(), Counter(), Counter()
    catalog_path = directory/'folds.sqlite3'
    with SourcePairCatalog(catalog_path) as catalog:
        for row in iter_original_pair_population(records, source_ids=tuple(range(49)),
                drawing_ids=identities.tolist(), positions=positions, screen_shape=spec['screen_shape']):
            sid = row['query_source_id']
            if sid != len(pairs)+1 or row['held_source_id'] != sid-1:
                raise ValueError('complete ordered adjacent-original pairing required')
            arrays = row.pop('arrays')
            catalog.add(arrays['fold_keys'], arrays['fold_counts'])
            path = directory/f'pair-{sid:05d}.npz'
            payload = save_arrays(path, **arrays)
            outputs[str(path.resolve())] = payload['sha256']
            row.update(arrays_path=str(path.resolve()), arrays_sha256=payload['sha256'],
                array_hashes={name: _array_sha(value) for name, value in arrays.items()})
            pairs.append(row)
            totals.update({name: row['counts'][name] for name in ('total_pixels', 'eligible', 'unavailable')})
            partitions.update(row['counts']['partitions'])
            flags.update(row['counts']['overlapping_flags'])
        catalog_summary = dict(distinct_folds=catalog.count, occurrences=catalog.total)
    if (len(pairs) != 48 or totals['total_pixels'] != 48*spec['screen_shape'][0]*spec['screen_shape'][1]
            or catalog_summary['occurrences'] != totals['eligible']
            or sum(partitions.values()) != totals['total_pixels']):
        raise ValueError('complete source-pair mass accounting differs')
    outputs[str(catalog_path.resolve())] = sha(catalog_path)
    result = dict(status='complete_original_pair_case_census', key=spec['key'], policy=POLICY,
        source_context=item, source_hashes=spec['source_hashes'], screen_shape=spec['screen_shape'],
        local_shape=spec['local_shape'], pairs=pairs, counts=dict(totals),
        partitions=dict(partitions), overlapping_flags=dict(flags),
        catalog=dict(path=str(catalog_path.resolve()), sha256=outputs[str(catalog_path.resolve())], **catalog_summary),
        output_bindings=outputs)
    verify_files(outputs)
    report_path = directory/'report.json'
    atomic_json(report_path, result, exclusive=True)
    return dict(path=str(report_path.resolve()), sha256=sha(report_path), counts=dict(totals),
        catalog=catalog_summary, output_bindings=merge_bindings(outputs, {str(report_path.resolve()): sha(report_path)}))


def run(args, *, input_loader=None, case_collector=None):
    """Freeze all12 sources and producers, census once each, and recheck file bytes."""
    started, output = time.monotonic(), Path(args.out).resolve()
    if output.exists():
        raise ValueError('fresh output required; incomplete runs are preserved')
    inputs = (input_loader or load_source_census)(args.source_census, args.source_census_sha256)
    validate_pack(inputs['cases'])
    validate_pack(inputs['source_cases'])
    plan = resource_plan(inputs['cases'])
    if (plan['peak_planning_bytes'] > 2 << 30 or plan['uncompressed_output_bound'] > 160 << 30
            or shutil.disk_usage(output.parent).free < plan['uncompressed_output_bound']):
        raise ValueError('source census memory or disk planning bound exceeded')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('inherited source producer changed before census')
    design = dict(status='all12_sources_bound_before_pair_census', policy=POLICY,
        cases=inputs['cases'], source_cases=inputs['source_cases'], input_bindings=inputs['bindings'],
        source_report=inputs['source_report'], source_report_sha256=inputs['source_report_sha256'],
        producers=producers, resource_plan=plan)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    outputs = {str(output/'suite-design.json'): sha(output/'suite-design.json')}
    completed = {}
    for key, spec in sorted(inputs['cases'].items()):
        item = (case_collector or collect_case)(spec, inputs['source_cases'][key], output/'cases'/key)
        completed[key] = item
        outputs = merge_bindings(outputs, item['output_bindings'])
        print(key, 'all48 original pairs complete', item['counts'], item['catalog'], flush=True)
    verify_files(merge_bindings(inputs['bindings'], outputs))
    verify_producers(output, producers)
    result = dict(status='complete_all12_original_pair_census', policy=POLICY,
        cases=completed, input_bindings=inputs['bindings'], output_bindings=outputs,
        suite_design_sha256=outputs[str(output/'suite-design.json')],
        counts={name: sum(item['counts'][name] for item in completed.values())
            for name in ('total_pixels', 'eligible', 'unavailable')},
        distinct_case_folds=sum(item['catalog']['distinct_folds'] for item in completed.values()),
        bound_files_unchanged=True, elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', result, exclusive=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-census', type=Path, required=True)
    parser.add_argument('--source-census-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
