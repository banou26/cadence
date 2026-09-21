"""Freeze an exact one-view clean-context extension of accepted V23."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from probes import run_null_component_regression as prior_runner
from probes.audit_null_component_regression import same_bytes, verify_case_outputs
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, verify_reference
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import case_contract, freeze_producers, verify_files, verify_producers
from probes.run_regression import atomic_json, validate_pack


PROTOCOL = 'probes/singleton_context_trial_protocol.md'
INDEPENDENT_PRODUCERS = {'probes/review_null_component_pack.py',
    'eval/test_null_component_pack_review.py', 'probes/review_bucket_pack.py'}
NEW_PRODUCERS = {
    'cadence/singleton_context_overlay.py', 'eval/test_singleton_context_overlay.py',
    'probes/singleton_context_protocol.md', 'probes/run_singleton_context_regression.py',
    'eval/test_singleton_context_regression.py', 'probes/audit_singleton_context_regression.py',
    'eval/test_singleton_context_regression_audit.py', PROTOCOL,
} | INDEPENDENT_PRODUCERS
POLICY = dict(schema='singleton_clean_context_native_trial_v1', query_minimum_views=1,
    selection='all consistent exact-background source buckets in all twelve cases',
    singleton_enabled=True, source_bucket_evidence_unchanged=True,
    reference='accepted V23 including V21 buckets and conditional clean null prior',
    independent_accepted_review_required=True, independent_clean_provenance_required=True,
    exact_background_bits_required=True, same_supplied_artwork_required=True,
    overlay='direct stored float32 source composite copy after accepted restoration',
    source_residual_added=False, canonical_coefficients_unchanged=True,
    grain_unchanged=True, accepted_supported_pixels_unchanged=True, source_anchors_unchanged=True,
    original_source_replay_required=True, scene_or_error_coordinate_tuning=False,
    all_candidates_frozen_before_this_trials_target_scoring=True,
    permanent_baseline_and_reference_gates_unchanged=True,
    newly_supported_clean_pixels_require_exact_zero_error=True,
    reconstructed_alpha=False, inferred_transparency=False,
    pixel_perfect_or_general_anime_guarantee=False)

merge_bindings = prior_runner.merge_bindings
producer_bindings = prior_runner.producer_bindings


def load_independent_review(path, accepted, reference, native_reports, required_bindings):
    """Require the completed independent V23 recount of this exact native run."""
    path, accepted, reference = Path(path).resolve(), Path(accepted).resolve(), Path(reference).resolve()
    required_bindings = merge_bindings(required_bindings,
        {str(ROOT/name): sha(ROOT/name) for name in INDEPENDENT_PRODUCERS})
    report = read(path)
    validate_pack(report.get('cases', {}))
    if (report.get('status') != 'complete' or Path(report['review']).resolve() != accepted/'review'
            or Path(report['reference']).resolve() != reference
            or report.get('cases_with_regressions') != []
            or report.get('cases_with_nonzero_added_error') != []
            or report.get('all_added_support_exact') is not True
            or report.get('frames_verified') != 1452 or report.get('canonical_arrays_verified') != 144
            or report.get('all_bound_files_unchanged') is not True
            or any(report['bindings'].get(name) != digest for name, digest in required_bindings.items())):
        raise ValueError('complete independent accepted V23 exactness review required')
    frozen_path = path.parent/'inputs-frozen.json'
    frozen = read(frozen_path)
    if (frozen.get('status') != 'frozen_before_postrender_review'
            or Path(frozen['review']).resolve() != accepted/'review'
            or Path(frozen['reference']).resolve() != reference
            or any(report['bindings'].get(name) != digest for name, digest in frozen['bindings'].items())
            or any(frozen['bindings'].get(name) != digest for name, digest in required_bindings.items())):
        raise ValueError('independent review input marker differs from accepted closure')
    bindings = merge_bindings(report['bindings'],
        {str(path): sha(path), str(frozen_path): sha(frozen_path)})
    totals = {name: Counter() for name in ('clean', 'grain')}
    maxima = {name: [] for name in ('clean', 'grain')}
    for key, item in sorted(report['cases'].items()):
        target = inside(item['path'], path.parent)
        if item['path'] != key+'.json' or report['bindings'].get(str(target)) != item['sha256']:
            raise ValueError('independent case output binding differs')
        verify_files({str(target): item['sha256']})
        case, native = read(target), native_reports[key]
        if (case.get('scene_id') != native['scene_id'] or case.get('condition') != native['condition']
                or case.get('frames_verified') != 121 or case.get('canonical_array_bytes_equal') is not True
                or case.get('errors_outside_added_support_byte_equal') is not True
                or case.get('reported_source_anchor_flags_checked') != 49
                or case.get('coincident_source_rgb_hashes_matched') != 25
                or case.get('regression_detected') is not False or case.get('regression_reasons') != []
                or case.get('added_support_exact') is not True
                or case.get('strict_added_exactness_failed') is not False
                or case.get('added_nonzero_error') != 0
                or case.get('added_max_error') != native['prior_added_max_error']
                or case.get('reference_counts', {}).get('support_gained') != native['prior_added_pixel_occurrences']
                or case.get('reference_counts') != native['reference_comparison']
                or case.get('baseline_counts_report_aggregation_only') != native['baseline_comparison']
                or (case['condition'] == 'grain'
                    and case.get('grain_maps_and_recorded_rgb_hashes_unchanged') is not True)):
            raise ValueError('independent accepted case exactness or source preservation differs')
        totals[case['condition']].update(case['reference_counts'])
        if case['added_max_error'] is not None:
            maxima[case['condition']].append(case['added_max_error'])
    for condition in ('clean', 'grain'):
        expected = dict(reference_counts=dict(totals[condition]), added_nonzero_error=0,
            added_max_error=max(maxima[condition]) if maxima[condition] else None)
        if report['totals'].get(condition) != expected:
            raise ValueError('independent accepted review totals differ')
    verify_files(bindings)
    return bindings


def load_accepted_review(directory, marker, design, cases, suite_bindings, independent):
    """Bind V23 native success and independent approval before the new freeze."""
    directory = Path(directory).resolve()
    reference = Path(design['reference']).resolve()
    base_cases = {key: (row[4], row[5]) for key, row in cases.items()}
    current, current_bindings = verify_reference(directory/'review', base_cases,
        corpus_sha256=design['corpus_sha256'])
    previous, previous_bindings = verify_reference(reference, base_cases,
        corpus_sha256=design['corpus_sha256'])
    top = read(directory/'review/report.json')
    audit_path = directory/'review/audit-inputs-frozen.json'
    verify_files({str(audit_path): top['audit_inputs_sha256']})
    audit = read(audit_path)
    if (top.get('status') != 'complete' or top.get('policy') != prior_runner.POLICY
            or top.get('regression_policy') != REGRESSION_POLICY
            or top.get('cases_with_regressions') != []
            or top.get('cases_with_nonexact_prior_additions') != []
            or Path(top['candidate']).resolve() != directory
            or Path(top['reference']).resolve() != reference
            or audit.get('files') != suite_bindings or audit.get('reference_files') != previous_bindings
            or audit.get('policy') != prior_runner.POLICY or audit.get('producers') != marker['producers']
            or audit.get('regression_policy') != REGRESSION_POLICY
            or audit.get('all_twelve_fits_bound_before_oracle') is not True
            or audit.get('video_requested') is not True
            or Path(audit['candidate']).resolve() != directory
            or Path(audit['reference']).resolve() != reference):
        raise ValueError('complete regression-free and exact accepted V23 native review required')
    outputs, reports = {}, {}
    fields = ('baseline_comparison', 'reference_comparison', 'regression_detected', 'regression_reasons',
        'prior_added_pixel_occurrences', 'prior_added_nonzero_error', 'prior_added_max_error', 'prior_exactness_failed')
    for key, (path, report) in sorted(current.items()):
        if (report.get('policy') != prior_runner.POLICY or report.get('regression_policy') != REGRESSION_POLICY
                or report.get('accepted_supported_output_exact') is not True
                or report.get('grain_pixels_and_support_unchanged') is not True
                or report.get('canonical_coefficients_unchanged') is not True
                or report.get('all49_original_sources_verified') is not True
                or report.get('prior_exactness_failed') is not False
                or report.get('prior_added_nonzero_error') != 0
                or report.get('regression_detected') is not False
                or combined_regression_status(report['baseline_comparison'],
                    report['reference_comparison'])['regression_detected']
                or any(top['cases'][key].get(name) != report.get(name) for name in fields)):
            raise ValueError('accepted V23 case source, exactness or summary contract differs')
        old_path, old = previous[key]
        for identity in ('a', 'b'):
            now = inside(report['canonical_files'][identity]['path'], path.parent)
            before = inside(old['canonical_files'][identity]['path'], old_path.parent)
            with np.load(now, allow_pickle=False) as a, np.load(before, allow_pickle=False) as b:
                required = prior_runner.collection.FIELDS | {'state'}
                if (set(a.files) != required or set(b.files) != required
                        or any(not same_bytes(a[name], b[name]) for name in required)):
                    raise ValueError('accepted V23 canonical fields differ from V21')
        outputs = merge_bindings(outputs, verify_case_outputs(path.parent, report, video_requested=True))
        reports[key] = report
    if outputs != top['verified_output_bindings']:
        raise ValueError('accepted V23 native output closure differs')
    bindings = merge_bindings(suite_bindings, current_bindings, previous_bindings, outputs,
        {str(audit_path): top['audit_inputs_sha256']})
    independent_bindings = load_independent_review(independent, directory, reference, reports, bindings)
    return merge_bindings(bindings, independent_bindings)


def case_metadata(key, path, meta, bucket_path, bucket_meta, base_path, fit):
    confirmed, provenance = case_contract(base_path, fit)
    if (meta['policy'] != prior_runner.POLICY or meta['key'] != key
            or Path(meta['accepted_fit_path']).resolve() != bucket_path.resolve()
            or meta['accepted_fit_sha256'] != sha(bucket_path)
            or Path(meta['base_fit_path']).resolve() != base_path.resolve()
            or meta['base_fit_sha256'] != sha(base_path)
            or meta['source_hashes'] != fit['source_hashes'] or bucket_meta['source_hashes'] != fit['source_hashes']
            or confirmed is not meta['clean_confirmed'] or confirmed is not bucket_meta['independent_clean_confirmed']
            or confirmed is not (fit['condition'] == 'clean')):
        raise ValueError('singleton candidate differs from accepted original/clean contract')
    return dict(status='frozen_before_any_target_scoring', key=key, policy=POLICY,
        accepted_fit_path=str(path.resolve()), accepted_fit_sha256=sha(path),
        bucket_fit_path=str(bucket_path.resolve()), bucket_fit_sha256=sha(bucket_path),
        base_fit_path=str(base_path.resolve()), base_fit_sha256=sha(base_path),
        source_hashes=fit['source_hashes'], source_roster=meta['source_roster'],
        fixture_kwargs=fit['fixture_kwargs'], outside_known=fit['outside_known'],
        clean_confirmed=confirmed, clean_provenance=provenance, singleton_enabled=True,
        candidate_representation='unchanged source bucket tables and uniform exact-context query policy',
        source_bucket_evidence_unchanged=True, canonical_coefficients_unchanged=True,
        grain_unchanged=True, accepted_supported_pixels_unchanged=True,
        source_only_observation_facade=True, target_artwork_access_by_fitter=False,
        reconstructed_alpha=False, inferred_transparency=False)


def freeze_case(key, row, output):
    metadata = case_metadata(key, *row)
    output.mkdir(parents=True, exist_ok=False)
    path = output/'fit-frozen.json'
    atomic_json(path, metadata, exclusive=True)
    return dict(fit_path=str(path.resolve()), fit_sha256=sha(path))


def verify_case_sources(path, meta, base_path, fit, facade):
    """Use the unchanged V23 metadata and full original-prior replay contract."""
    return prior_runner.verify_case_sources(path, meta, base_path, fit, facade)


def verify_suite(directory):
    directory = Path(directory).resolve()
    marker_path, design_path = directory/'all-fits-frozen.json', directory/'suite-design.json'
    marker, design = read(marker_path), read(design_path)
    validate_pack(marker.get('cases', {})); validate_pack(design.get('cases', []))
    if (marker.get('status') != 'complete' or marker.get('policy') != POLICY
            or design.get('policy') != POLICY or marker.get('producers') != design.get('producers')
            or marker.get('all_candidates_fixed_before_any_oracle_scoring') is not True
            or marker.get('suite_design_sha256') != sha(design_path)
            or design.get('native_protocol') != dict(path=PROTOCOL, sha256=sha(ROOT/PROTOCOL))):
        raise ValueError('complete fixed twelve-case singleton design required')
    accepted = Path(design['accepted_run']).resolve()
    old_marker, old_design, old_cases, old_bindings = prior_runner.verify_suite(accepted)
    review_bindings = load_accepted_review(accepted, old_marker, old_design, old_cases, old_bindings,
        Path(design['accepted_independent']))
    if (design['accepted_files'] != old_bindings or design['accepted_review_files'] != review_bindings
            or design['corpus_sha256'] != old_design['corpus_sha256']
            or Path(design['reference']).resolve() != accepted/'review'
            or Path(design['v21_reference']).resolve() != Path(old_design['reference']).resolve()
            or not (set(old_marker['producers']) | NEW_PRODUCERS).issubset(marker['producers'])
            or any(marker['producers'][name] != digest for name, digest in old_marker['producers'].items())):
        raise ValueError('singleton accepted reference or producer closure differs')
    verify_producers(directory, marker['producers'])
    bindings = merge_bindings(old_bindings, review_bindings, producer_bindings(directory, marker['producers']),
        {str(marker_path): sha(marker_path), str(design_path): sha(design_path)})
    cases = {}
    for key, item in sorted(marker['cases'].items()):
        path = inside(item['fit_path'], directory)
        verify_files({str(path): item['fit_sha256']})
        metadata = read(path)
        if metadata != case_metadata(key, *old_cases[key]):
            raise ValueError('singleton metadata differs from complete accepted original evidence')
        bindings = merge_bindings(bindings, {str(path): item['fit_sha256']})
        cases[key] = (path, metadata, *old_cases[key])
    return marker, design, cases, bindings


def run(args):
    start = time.monotonic()
    accepted, independent, output = (Path(value).resolve()
        for value in (args.accepted, args.accepted_independent, args.out))
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('fresh output and one to three workers required')
    marker, old_design, cases, accepted_bindings = prior_runner.verify_suite(accepted)
    validate_pack(cases)
    review_bindings = load_accepted_review(accepted, marker, old_design, cases, accepted_bindings, independent)
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(marker['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in marker['producers'].items()):
        raise ValueError('accepted V23 producer changed before singleton freeze')
    design = dict(policy=POLICY, accepted_run=str(accepted), accepted_independent=str(independent),
        accepted_files=accepted_bindings, accepted_review_files=review_bindings,
        corpus_sha256=old_design['corpus_sha256'], producers=producers,
        native_protocol=dict(path=PROTOCOL, sha256=sha(ROOT/PROTOCOL)),
        reference=str(accepted/'review'), v21_reference=old_design['reference'], cases=sorted(cases),
        all_twelve_cases_required=True, automatic_real_anime_decomposition=False)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_hash = sha(output/'suite-design.json')
    completed = {key: freeze_case(key, row, output/'cases'/key) for key, row in sorted(cases.items())}
    validate_pack(completed)
    verify_files(merge_bindings(accepted_bindings, review_bindings))
    verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('singleton source design changed before completion')
    verify_files({item['fit_path']: item['fit_sha256'] for item in completed.values()})
    atomic_json(output/'all-fits-frozen.json', dict(status='complete', policy=POLICY,
        suite_design_sha256=design_hash, producers=producers, cases=completed,
        all_candidates_fixed_before_any_oracle_scoring=True,
        elapsed_seconds=time.monotonic()-start), exclusive=True)
    print('All twelve singleton-context policies frozen before native rendering', flush=True)
    if not args.fit_only:
        from probes.audit_singleton_context_regression import run as audit
        audit(argparse.Namespace(run=output, out=output/'review', workers=args.workers, video=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accepted', type=Path, default=ROOT/'work/regression/runs/v23-clean-null-prior-v1')
    parser.add_argument('--accepted-independent', type=Path,
        default=ROOT/'work/regression/v23-diagnostics/independent-v2/report.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--fit-only', action='store_true')
    run(parser.parse_args())
