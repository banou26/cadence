"""Freeze the twelve clean component-prior masks before native evaluation."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from probes import collect_clean_null_components as collection
from probes.audit_bucket_regression import verify_suite as verify_bucket_suite
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, verify_reference
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import (POLICY as BUCKET_POLICY, case_contract,
    freeze_producers, verify_files, verify_producers)
from probes.run_regression import atomic_json, validate_pack


PROTOCOL = 'probes/null_component_trial_protocol.md'
NEW_PRODUCERS = collection.NEW_PRODUCERS | {
    'cadence/null_component_overlay.py', 'eval/test_null_component_overlay.py',
    'probes/run_null_component_regression.py', 'eval/test_null_component_regression.py',
    'probes/audit_null_component_regression.py', 'eval/test_null_component_regression_audit.py',
    PROTOCOL,
}
POLICY = dict(schema='clean_null_component_native_trial_v1',
    selection='every frozen source-only component proposal in all twelve cases',
    source_policy=collection.POLICY, shape_prior_enabled=True,
    interpretation='conditional spatial shape assumption, NOT inferred or proven transparency',
    reference='accepted V21 RGB and support, including its exact clean bucket gains',
    overlay='exact supplied background after accepted restoration, only unresolved unoccluded prior pixels',
    independent_clean_confirmation_required=True, grain_unchanged=True,
    accepted_supported_pixels_unchanged=True, canonical_coefficients_unchanged=True,
    source_anchors_unchanged=True, original_source_replay_required=True,
    scene_or_error_coordinate_tuning=False, permanent_baseline_and_reference_gates_unchanged=True,
    newly_supported_clean_pixels_require_exact_zero_error=True,
    all_candidates_frozen_before_this_trials_target_scoring=True,
    pixel_perfect_or_general_anime_guarantee=False)


def merge_bindings(*groups):
    result = {}
    for group in groups:
        for path, digest in group.items():
            if path in result and result[path] != digest:
                raise ValueError('conflicting artifact binding: '+path)
            result[path] = digest
    return result


def producer_bindings(directory, producers):
    return {str(root/name): digest for root in (ROOT, directory/'producers')
            for name, digest in producers.items()}


def load_accepted_review(directory, marker, design, cases, suite_bindings):
    """Bind the already accepted review, without using it to choose prior masks."""
    directory = Path(directory).resolve()
    base = Path(design['base']).resolve()
    base_cases = {key: (row[2], row[3]) for key, row in cases.items()}
    references, bindings = verify_reference(directory/'review', base_cases,
        corpus_sha256=design['corpus_sha256'])
    _, base_bindings = verify_reference(base/'review', base_cases,
        corpus_sha256=design['corpus_sha256'])
    top = read(directory/'review/report.json')
    audit_path = directory/'review/audit-inputs-frozen.json'
    verify_files({str(audit_path): top['audit_inputs_sha256']})
    audit = read(audit_path)
    if (top.get('status') != 'complete' or top.get('policy') != BUCKET_POLICY
            or top.get('regression_policy') != REGRESSION_POLICY
            or top.get('cases_with_regressions') != []
            or Path(top['candidate']).resolve() != directory
            or Path(top['reference']).resolve() != base/'review'
            or audit.get('files') != suite_bindings or audit.get('policy') != BUCKET_POLICY
            or audit.get('producers') != marker['producers']
            or audit.get('regression_policy') != REGRESSION_POLICY
            or audit.get('all_twelve_fits_bound_before_oracle') is not True
            or audit.get('reference_files') != base_bindings
            or Path(audit['candidate']).resolve() != directory
            or Path(audit['reference']).resolve() != base/'review'):
        raise ValueError('complete regression-free accepted V21 review required')
    bindings = merge_bindings(bindings, base_bindings, {str(audit_path): sha(audit_path)})
    for key, (bucket_path, meta, base_path, fit) in sorted(cases.items()):
        path, report = references[key]
        if (meta['source_hashes'] != fit['source_hashes']
                or meta['fixture_kwargs'] != fit['fixture_kwargs']
                or report.get('canonical_coefficients_unchanged') is not True
                or report.get('accepted_supported_output_exact') is not True
                or report.get('grain_pixels_and_support_unchanged') is not True
                or report.get('all49_original_sources_verified') is not True
                or report.get('all_bucket_fields_reproduced_from_original_sources') is not True
                or report.get('policy') != BUCKET_POLICY
                or report.get('regression_policy') != REGRESSION_POLICY
                or report.get('regression_detected') is not False
                or combined_regression_status(report['baseline_comparison'],
                    report['reference_comparison'])['regression_detected']):
            raise ValueError('accepted V21 source or preservation contract differs')
        for name in ('baseline_comparison', 'reference_comparison', 'regression_detected', 'regression_reasons'):
            if top['cases'][key].get(name) != report.get(name):
                raise ValueError('accepted V21 summary differs from its case report')
        for identity in ('a', 'b'):
            original = inside(fit['files']['current-'+identity]['path'], base_path.parent)
            accepted = inside(report['canonical_files'][identity]['path'], path.parent)
            verify_files({str(original): fit['files']['current-'+identity]['sha256']})
            with np.load(original, allow_pickle=False) as old, np.load(accepted, allow_pickle=False) as new:
                if (set(old.files) != collection.FIELDS or set(new.files) != collection.FIELDS | {'state'}
                        or new['state'].shape != old['supported'].shape
                        or any(old[name].dtype != new[name].dtype or old[name].shape != new[name].shape
                            or old[name].tobytes() != new[name].tobytes() for name in collection.FIELDS)):
                    raise ValueError('accepted V21 changed original canonical coefficients or support')
        for name in ('exports', 'previews'):
            if set(report.get(name, {})) != {'original', 'result', 'comparison'}:
                raise ValueError('complete accepted V21 video registry required')
            for item in report[name].values():
                target = inside(item['path'], path.parent)
                bindings = merge_bindings(bindings, {str(target): item['file_sha256']})
    verify_files(bindings)
    return bindings


def load_collection(directory, accepted_directory, accepted_marker, accepted_design,
                    accepted_cases, accepted_bindings):
    """Verify the completed source-only population and its complete closure."""
    directory = Path(directory).resolve()
    report_path, design_path = directory/'report.json', directory/'suite-design.json'
    report, design = read(report_path), read(design_path)
    validate_pack(report.get('cases', {}))
    validate_pack(design.get('cases', {}))
    if (report.get('status') != 'complete' or report.get('policy') != collection.POLICY
            or design.get('policy') != collection.POLICY
            or design.get('status') != 'frozen_before_source_collection'
            or report.get('suite_design_sha256') != sha(design_path)
            or report.get('all_twelve_inputs_fixed_before_collection') is not True
            or report.get('all_original_rosters_verified') is not True
            or report.get('source_only') is not True or report.get('native_renderer_invoked') is not False
            or report.get('acceptance_claim') is not False
            or design.get('all_twelve_inputs_fixed_before_collection') is not True
            or design.get('source_only') is not True
            or design.get('target_query_access') is not False or design.get('renderer_invoked') is not False
            or Path(design['input_run']).resolve() != accepted_directory.resolve()
            or design['input_files'] != accepted_bindings
            or design['corpus_sha256'] != accepted_design['corpus_sha256']):
        raise ValueError('complete source-only collection bound to accepted V21 required')
    required = set(accepted_marker['producers']) | collection.NEW_PRODUCERS
    if (not required.issubset(design['producers'])
            or any(design['producers'][name] != digest for name, digest in accepted_marker['producers'].items())
            or design['protocol'] != dict(path=collection.PROTOCOL, sha256=sha(ROOT/collection.PROTOCOL))):
        raise ValueError('source collection producer or prospective protocol differs')
    verify_producers(directory, design['producers'])
    outputs, cases = {}, {}
    for key, item in sorted(report['cases'].items()):
        if item.get('key') != key:
            raise ValueError('source collection case identity differs')
        outputs = merge_bindings(outputs, collection.verify_case_outputs(item, design['cases'][key]))
        path = inside(item['report_path'], directory)
        case_report = read(path)
        bucket_path, bucket_meta, base_path, fit = accepted_cases[key]
        if (Path(case_report['input_fit_path']).resolve() != bucket_path.resolve()
                or case_report['input_fit_sha256'] != sha(bucket_path)
                or Path(case_report['base_fit_path']).resolve() != base_path.resolve()
                or case_report['base_fit_sha256'] != sha(base_path)
                or case_report['source_hashes'] != fit['source_hashes']
                or case_report['fixture_kwargs'] != fit['fixture_kwargs']
                or case_report['source_roster'] != {str(i): art for i, art
                    in collection.source_roster(bucket_meta, fit).items()}
                or case_report['clean_confirmed'] is not bucket_meta['independent_clean_confirmed']
                or case_report['outside_known'] != fit['outside_known']):
            raise ValueError('collected prior differs from accepted originals or clean/exterior contract')
        cases[key] = (path, case_report)
    if outputs != report['output_bindings']:
        raise ValueError('source collection output closure is incomplete')
    bindings = merge_bindings(accepted_bindings, outputs, producer_bindings(directory, design['producers']),
        {str(report_path): sha(report_path), str(design_path): sha(design_path)})
    return design, cases, bindings


def _canonical(base_path, fit, source_path, source_report):
    result = {}
    for identity in ('a', 'b'):
        item = fit['files']['current-'+identity]
        path = inside(item['path'], base_path.parent)
        recorded = source_report['canonical_inputs'][identity]
        copied = source_report['files'][identity]['canonical_input']
        copy_path = inside(copied['path'], source_path.parent)
        if (recorded != dict(path=str(path.resolve()), sha256=item['sha256'])
                or copied['sha256'] != item['sha256']):
            raise ValueError('source prior canonical input binding differs')
        verify_files({str(path): item['sha256'], str(copy_path): item['sha256']})
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != collection.FIELDS:
                raise ValueError('all five existing canonical fields required')
            result[identity] = {name: archive[name] for name in archive.files}
    return result


def _evidence(source_path, source_report, identity):
    item = source_report['files'][identity]
    array_path = inside(item['evidence']['path'], source_path.parent)
    report_path = inside(item['report']['path'], source_path.parent)
    verify_files({str(array_path): item['evidence']['sha256'], str(report_path): item['report']['sha256']})
    with np.load(array_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return arrays, read(report_path)


def freeze_case(key, bucket_path, bucket_meta, base_path, fit, source_path, source_report, output):
    canonical = _canonical(base_path, fit, source_path, source_report)
    proposals = {}
    for identity in ('a', 'b'):
        arrays, report = _evidence(source_path, source_report, identity)
        mask = arrays['proposal']
        if (mask.dtype != bool or mask.shape != canonical[identity]['supported'].shape
                or not np.array_equal(arrays['existing_supported'], canonical[identity]['supported'])
                or np.any(mask & canonical[identity]['supported'])
                or report['proposal_pixels'] != int(mask.sum())
                or report['zero_noise_confirmed'] is not bucket_meta['independent_clean_confirmed']
                or (not bucket_meta['independent_clean_confirmed'] and mask.any())):
            raise ValueError('prior proposal does not preserve its input support or grain gate')
        proposals[identity] = mask
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for identity, mask in proposals.items():
        target = output/('prior-'+identity+'.npz')
        np.savez_compressed(target, proposal=mask)
        files[identity] = dict(path=target.name, sha256=sha(target))
    meta = dict(status='frozen_before_any_target_scoring', key=key, policy=POLICY,
        accepted_fit_path=str(bucket_path.resolve()), accepted_fit_sha256=sha(bucket_path),
        base_fit_path=str(base_path.resolve()), base_fit_sha256=sha(base_path),
        collection_case_path=str(source_path.resolve()), collection_case_sha256=sha(source_path),
        source_hashes=fit['source_hashes'], source_roster=source_report['source_roster'],
        fixture_kwargs=fit['fixture_kwargs'], outside_known=fit['outside_known'],
        clean_confirmed=bucket_meta['independent_clean_confirmed'], shape_prior_enabled=True,
        files=files, canonical_coefficients_unchanged=True, grain_unchanged=True,
        source_only_observation_facade=True, target_artwork_access_by_fitter=False,
        prior_not_proven_transparency=True, summaries=source_report['summaries'])
    atomic_json(output/'fit-frozen.json', meta, exclusive=True)
    return dict(fit_path=str((output/'fit-frozen.json').resolve()), fit_sha256=sha(output/'fit-frozen.json'))


def verify_case_sources(path, meta, base_path, fit, facade):
    """Replay every original and every stored prior array before query access."""
    source_path = Path(meta['collection_case_path']).resolve()
    verify_files({str(source_path): meta['collection_case_sha256'], str(base_path): meta['base_fit_sha256']})
    source_report = read(source_path)
    if (meta['policy'] != POLICY or meta['shape_prior_enabled'] is not True
            or meta['source_hashes'] != fit['source_hashes']
            or source_report['source_hashes'] != fit['source_hashes']
            or meta['source_roster'] != source_report['source_roster']
            or meta['fixture_kwargs'] != fit['fixture_kwargs']
            or meta['outside_known'] != fit['outside_known']
            or meta['clean_confirmed'] is not source_report['clean_confirmed']):
        raise ValueError('candidate source replay contract differs')
    canonical = _canonical(base_path, fit, source_path, source_report)
    confirmed, provenance = case_contract(base_path, fit)
    if (confirmed is not meta['clean_confirmed'] or provenance != source_report['clean_provenance']
            or confirmed is not (fit['condition'] == 'clean')):
        raise ValueError('independent clean source declaration changed')
    replay = collection.collect_sources(facade, expected_hashes=fit['source_hashes'],
        expected_roster={int(i): art for i, art in source_report['source_roster'].items()},
        canonical=canonical, outside_known=fit['outside_known'],
        clean_confirmed=confirmed, clean_provenance=provenance)
    proposals, counts = {}, {}
    for identity in ('a', 'b'):
        arrays, report = _evidence(source_path, source_report, identity)
        actual = replay[identity].to_arrays()
        if (set(arrays) != set(actual) or report != replay[identity].report
                or any(arrays[name].dtype != value.dtype or arrays[name].shape != value.shape
                    or arrays[name].tobytes() != value.tobytes() for name, value in actual.items())):
            raise ValueError('complete source-derived prior evidence did not reproduce')
        item = meta['files'][identity]
        mask_path = inside(item['path'], path.parent)
        verify_files({str(mask_path): item['sha256']})
        with np.load(mask_path, allow_pickle=False) as archive:
            if set(archive.files) != {'proposal'}:
                raise ValueError('single canonical prior mask required')
            mask = archive['proposal']
        if (mask.dtype != bool or mask.shape != replay[identity].proposal.shape
                or mask.tobytes() != replay[identity].proposal.tobytes()):
            raise ValueError('candidate mask differs from original-source replay')
        proposals[identity] = mask
        counts[identity] = int(mask.sum())
    return proposals, dict(status='exact_source_and_evidence_replay',
        original_sources=len(facade.source_ids), original_passes=3,
        all_evidence_arrays_and_reports_exact=True, source_roster_complete=True,
        canonical_coefficients_unchanged=True, prior_proposals=counts,
        prior_not_proven_transparency=True, query_artwork_access=False)


def verify_suite(directory):
    directory = Path(directory).resolve()
    marker_path, design_path = directory/'all-fits-frozen.json', directory/'suite-design.json'
    marker, design = read(marker_path), read(design_path)
    validate_pack(marker.get('cases', {}))
    validate_pack(design.get('cases', []))
    if (marker.get('status') != 'complete' or marker.get('policy') != POLICY
            or design.get('policy') != POLICY or marker.get('producers') != design.get('producers')
            or marker.get('all_candidates_fixed_before_any_oracle_scoring') is not True
            or marker.get('suite_design_sha256') != sha(design_path)
            or design.get('native_protocol') != dict(path=PROTOCOL, sha256=sha(ROOT/PROTOCOL))):
        raise ValueError('complete fixed twelve-case native prior design required')
    accepted = Path(design['accepted_run']).resolve()
    bucket_marker, bucket_design, bucket_cases, bucket_bindings = verify_bucket_suite(accepted)
    review_bindings = load_accepted_review(accepted, bucket_marker, bucket_design, bucket_cases, bucket_bindings)
    source_design, sources, source_bindings = load_collection(Path(design['collection']),
        accepted, bucket_marker, bucket_design, bucket_cases, bucket_bindings)
    if (design['accepted_files'] != bucket_bindings or design['accepted_review_files'] != review_bindings
            or design['collection_files'] != source_bindings
            or design['corpus_sha256'] != bucket_design['corpus_sha256']
            or Path(design['reference']).resolve() != accepted/'review'
            or not (set(source_design['producers']) | NEW_PRODUCERS).issubset(marker['producers'])):
        raise ValueError('candidate accepted source, collection or producer closure differs')
    verify_producers(directory, marker['producers'])
    bindings = merge_bindings(bucket_bindings, review_bindings, source_bindings,
        producer_bindings(directory, marker['producers']),
        {str(marker_path): sha(marker_path), str(design_path): sha(design_path)})
    cases = {}
    for key, item in sorted(marker['cases'].items()):
        path = inside(item['fit_path'], directory)
        verify_files({str(path): item['fit_sha256']})
        meta = read(path)
        bucket_path, bucket_meta, base_path, fit = bucket_cases[key]
        source_path, source_report = sources[key]
        expected = dict(key=key, policy=POLICY, status='frozen_before_any_target_scoring',
            accepted_fit_path=str(bucket_path.resolve()), accepted_fit_sha256=sha(bucket_path),
            base_fit_path=str(base_path.resolve()), base_fit_sha256=sha(base_path),
            collection_case_path=str(source_path.resolve()), collection_case_sha256=sha(source_path),
            source_hashes=fit['source_hashes'], source_roster=source_report['source_roster'],
            fixture_kwargs=fit['fixture_kwargs'], outside_known=fit['outside_known'],
            clean_confirmed=bucket_meta['independent_clean_confirmed'], shape_prior_enabled=True,
            canonical_coefficients_unchanged=True, grain_unchanged=True,
            source_only_observation_facade=True, target_artwork_access_by_fitter=False,
            prior_not_proven_transparency=True, summaries=source_report['summaries'])
        if any(meta.get(name) != value for name, value in expected.items()) or set(meta.get('files', {})) != {'a', 'b'}:
            raise ValueError('candidate metadata differs from complete frozen source prior')
        canonical = _canonical(base_path, fit, source_path, source_report)
        local = {str(path): item['fit_sha256']}
        for identity, row in meta['files'].items():
            target = inside(row['path'], path.parent)
            local[str(target)] = row['sha256']
            verify_files({str(target): row['sha256']})
            with np.load(target, allow_pickle=False) as archive:
                if set(archive.files) != {'proposal'}:
                    raise ValueError('single canonical prior mask required')
                mask = archive['proposal']
            arrays, _ = _evidence(source_path, source_report, identity)
            if (mask.dtype != bool or mask.shape != canonical[identity]['supported'].shape
                    or mask.tobytes() != arrays['proposal'].tobytes()
                    or np.any(mask & canonical[identity]['supported'])
                    or (not meta['clean_confirmed'] and mask.any())):
                raise ValueError('candidate mask or protected support differs from collected prior')
        bindings = merge_bindings(bindings, local)
        cases[key] = (path, meta, bucket_path, bucket_meta, base_path, fit)
    return marker, design, cases, bindings


def run(args):
    start = time.monotonic()
    accepted, source, output = (Path(value).resolve() for value in (args.accepted, args.collection, args.out))
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('fresh output and one to three workers required')
    marker, bucket_design, cases, accepted_bindings = verify_bucket_suite(accepted)
    validate_pack(cases)
    review_bindings = load_accepted_review(accepted, marker, bucket_design, cases, accepted_bindings)
    source_design, sources, source_bindings = load_collection(source, accepted,
        marker, bucket_design, cases, accepted_bindings)
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(source_design['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in source_design['producers'].items()):
        raise ValueError('frozen source helper changed before native trial')
    design = dict(policy=POLICY, accepted_run=str(accepted), accepted_files=accepted_bindings,
        accepted_review_files=review_bindings,
        collection=str(source), collection_files=source_bindings,
        corpus_sha256=bucket_design['corpus_sha256'], producers=producers,
        native_protocol=dict(path=PROTOCOL, sha256=sha(ROOT/PROTOCOL)),
        reference=str(accepted/'review'), cases=sorted(cases),
        all_twelve_cases_required=True, automatic_real_anime_decomposition=False)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_hash = sha(output/'suite-design.json')
    completed = {key: freeze_case(key, *row, *sources[key], output/'cases'/key)
                 for key, row in sorted(cases.items())}
    validate_pack(completed)
    verify_files(merge_bindings(accepted_bindings, review_bindings, source_bindings))
    verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('native source prior design changed before completion')
    for item in completed.values():
        path = Path(item['fit_path'])
        verify_files({str(path): item['fit_sha256']})
        verify_files({str(inside(row['path'], path.parent)): row['sha256']
                      for row in read(path)['files'].values()})
    atomic_json(output/'all-fits-frozen.json', dict(status='complete', policy=POLICY,
        suite_design_sha256=design_hash, producers=producers, cases=completed,
        all_candidates_fixed_before_any_oracle_scoring=True,
        elapsed_seconds=time.monotonic()-start), exclusive=True)
    print('All twelve conditional shape-prior masks frozen before native rendering', flush=True)
    if not args.fit_only:
        from probes.audit_null_component_regression import run as audit
        audit(argparse.Namespace(run=output, out=output/'review', workers=args.workers, video=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accepted', type=Path, default=ROOT/'work/regression/runs/v21-context-buckets-v2')
    parser.add_argument('--collection', type=Path,
        default=ROOT/'work/regression/source-diagnostics/clean-null-component-prior-v2')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--fit-only', action='store_true')
    run(parser.parse_args())
