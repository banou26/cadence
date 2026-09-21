"""Independent archived-map recount for exact singleton-context additions.

The standing four-code gates and zero-error added-support requirement are
reported separately. No new source fit, target render or source-context validity proof
is performed here. RGB preservation relies on bound native frame hashes.
"""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from probes.review_bucket_pack import (ROOT, CASES, FIELDS, ASSEMBLER, ASSEMBLER_SHA,
    WRAPPER, Bindings, array_digest, digest, inside, load_map, read, recount,
    require, same_bytes, save)


FAILURES = ('common_newly_bad', 'common_already_bad_amplified', 'newly_supported_bad', 'support_lost')


def verify_pack_exactness(summary, results):
    require(set(summary['cases']) == set(results), 'pack exactness case registry differs')
    for key, result in results.items():
        require(summary['cases'][key]['context_exactness_failed'] is result['strict_added_exactness_failed'],
            'pack case context-exactness status differs')
    failures = [key for key, row in sorted(results.items()) if row['strict_added_exactness_failed']]
    require(sorted(summary['cases_with_nonexact_context_additions']) == failures,
        'pack context-exactness failures differ')
    return failures


def inspect_case(path, reference_path, bindings):
    report, previous = read(path), read(reference_path)
    require(report.get('status') == previous.get('status') == 'complete', 'incomplete case')
    require(report['condition'] in ('clean', 'grain'), 'known condition required')
    for name in ('scene_id', 'condition', 'fixture_kwargs', 'fixture_spec', 'source_hashes', 'clock', 'regression_policy'):
        require(report[name] == previous[name], 'case source or gate differs: '+name)
    require(report['clock'] == dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), 'fixed source clock differs')
    require(report['regression_policy']['error_threshold'] == 4
        and report['regression_policy']['common_already_bad_amplification_allowance'] == 1e-4, 'fixed gate differs')
    require(len(report['frames']) == len(previous['frames']) == 121, 'all121 frame maps required')
    require(set(report['canonical_files']) == set(previous['canonical_files']) == {'a', 'b'}, 'canonical registry differs')
    for identity in ('a', 'b'):
        arrays = []
        for location, meta in ((path, report), (reference_path, previous)):
            item = meta['canonical_files'][identity]
            target = inside(location.parent, item['path'])
            bindings.bind(target, item['sha256'])
            with np.load(target, allow_pickle=False) as archive:
                require(set(archive.files) == set(FIELDS), 'complete canonical fields required')
                arrays.append({name: archive[name] for name in FIELDS})
        for name in FIELDS:
            require(same_bytes(arrays[0][name], arrays[1][name]), 'canonical field changed: '+identity+'/'+name)
    require([row['source_id'] for row in report['source_anchors']] == list(range(49))
        and all(row['original_exact'] is True for row in report['source_anchors']), '49 reported source anchors required')
    totals, baseline = Counter(), Counter()
    frames, added_maximum, nonzero, worst = [], None, 0, None
    anchor_added = intermediate_added = 0
    for index, (row, old) in enumerate(zip(report['frames'], previous['frames'])):
        require(row['output_index'] == old['output_index'] == index, 'frame index differs')
        for name in ('source_id', 'drawing_id', 'query_translation', 'baseline_sha256', 'baseline_support_sha256'):
            require(row[name] == old[name], 'frame source, geometry or baseline hash differs: '+name)
        require(row['accepted_sha256'] == old['current_sha256']
            and row['accepted_support_sha256'] == old['support_sha256'], 'accepted native frame binding differs')
        error, known = load_map(path, row['error_map'], bindings)
        previous_error, previous_known = load_map(reference_path, old['error_map'], bindings)
        require(array_digest(known) == row['support_sha256']
            and array_digest(previous_known) == old['support_sha256'], 'support-map hash differs')
        counts, details = recount(error, known, previous_error, previous_known)
        require(counts == row['reference_comparison'], 'independent frame counts differ')
        require(counts['support_lost'] == 0 and details['errors_outside_added_support_byte_equal'],
            'accepted support or errors outside additions changed')
        require(row['context_added_pixels'] == counts['support_gained']
            and row['context_added_bad'] == counts['newly_supported_bad']
            and row['context_added_nonzero'] == details['added_nonzero_error']
            and row['context_added_max_error'] == details['added_max_error'], 'context-added frame metrics differ')
        if report['condition'] == 'grain':
            require(same_bytes(error, previous_error) and same_bytes(known, previous_known)
                and row['current_sha256'] == old['current_sha256'], 'grain RGB/error/support changed')
        if index % 5 == 0:
            require(row['current_sha256'] == old['current_sha256'], 'coincident original source RGB changed')
        maximum = float(error[known].max()) if known.any() else None
        require(maximum == row['current_max'], 'frame maximum differs')
        if maximum is not None and (worst is None or maximum > worst['maximum']):
            y, x = np.unravel_index(np.where(known, error, -1).argmax(), known.shape)
            worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)])
        if details['added_max_error'] is not None:
            added_maximum = max(added_maximum or 0., details['added_max_error'])
        nonzero += details['added_nonzero_error']
        if index % 5 == 0:
            anchor_added += counts['support_gained']
        else:
            intermediate_added += counts['support_gained']
        totals.update(counts); baseline.update(row['baseline_comparison'])
        frames.append(dict(output_index=index, **details, added_pixels=counts['support_gained']))
    require(dict(totals) == report['reference_comparison'] and dict(baseline) == report['baseline_comparison'],
        'case count aggregation differs')
    require(totals['support_gained'] == report['context_added_pixel_occurrences']
        and nonzero == report['context_added_nonzero_error'] and added_maximum == report['context_added_max_error'],
        'case context-added aggregation differs')
    require(report['context_exactness_failed'] is (nonzero != 0), 'native context-exactness status differs')
    for name, value in (worst or {}).items():
        require(report['worst'][name] == value, 'case worst location/value differs')
    reasons = [label+':'+field for label, counts in (('baseline', baseline), ('reference', totals))
        for field in FAILURES if counts[field]]
    require(report['regression_detected'] == bool(reasons) and set(report['regression_reasons']) == set(reasons),
        'case fixed-gate status differs')
    return dict(scene_id=report['scene_id'], condition=report['condition'], frames_verified=121,
        reference_counts=dict(totals), baseline_counts_report_aggregation_only=dict(baseline),
        added_max_error=added_maximum, added_nonzero_error=nonzero,
        context_added_source_anchor_occurrences=anchor_added,
        context_added_intermediate_occurrences=intermediate_added,
        added_support_exact=(nonzero == 0), strict_added_exactness_failed=(nonzero != 0),
        regression_detected=bool(reasons), regression_reasons=reasons, worst=worst,
        canonical_array_bytes_equal=True, errors_outside_added_support_byte_equal=True,
        grain_maps_and_recorded_rgb_hashes_unchanged=report['condition'] == 'grain',
        reported_source_anchor_flags_checked=49, coincident_source_rgb_hashes_matched=25,
        frames=frames, source_clean_artwork_contract_proved=False)


def run(args):
    start = time.monotonic()
    review, output = args.review.resolve(), args.out.resolve()
    require(not output.exists(), 'fresh post-render review directory required')
    summary, marker = read(review/'report.json'), read(review.parent/'all-fits-frozen.json')
    require(summary.get('status') == marker.get('status') == 'complete'
        and set(summary.get('cases', {})) == set(marker.get('cases', {})) == CASES
        and marker.get('all_candidates_fixed_before_any_oracle_scoring') is True,
        'all12 cases must be frozen and rendered before review')
    reference = Path(summary['reference']).resolve()
    previous = read(reference/'report.json')
    require(previous.get('status') == 'complete' and set(previous.get('cases', {})) == CASES,
        'complete accepted reference required')
    bindings = Bindings()
    for path in (Path(__file__), ROOT/'eval/test_singleton_context_pack_review.py', ROOT/'probes/review_bucket_pack.py',
                 review/'report.json', review.parent/'all-fits-frozen.json', reference/'report.json'):
        bindings.bind(path)
    bindings.bind(review.parent/'suite-design.json', marker['suite_design_sha256'])
    bindings.bind(review/'audit-inputs-frozen.json', summary['audit_inputs_sha256'])
    frozen = read(review/'audit-inputs-frozen.json')
    require(frozen['producers'] == marker['producers'], 'native/audit producer closure differs')
    for name in ('files', 'reference_files', 'inherited_reference_files'):
        for path, expected in frozen[name].items():
            bindings.bind(path, expected)
    for path, expected in marker['producers'].items():
        bindings.bind(ROOT/path, expected); bindings.bind(review.parent/'producers'/path, expected)
    for path, expected in summary['verified_output_bindings'].items():
        bindings.bind(path, expected)
    for key in sorted(CASES):
        for directory, pack in ((review, summary), (reference, previous)):
            item = pack['cases'][key]
            require(item['report_path'] == key+'/report.json', 'case path/identity differs')
            bindings.bind(directory/item['report_path'], item['report_sha256'])
    output.mkdir(parents=True)
    save(output/'inputs-frozen.json', dict(status='frozen_before_postrender_review', review=str(review),
        reference=str(reference), bindings=bindings.files,
        scope='archive map recount, not source regeneration or an independent float32 renderer'))
    results = {}
    for key in sorted(CASES):
        result = inspect_case(review/key/'report.json', reference/key/'report.json', bindings)
        require(result['scene_id']+'-'+result['condition'] == key, 'case registry identity differs')
        native = read(review/key/'report.json')
        for field in ('baseline_comparison', 'reference_comparison', 'context_added_pixel_occurrences',
                      'context_added_nonzero_error', 'context_added_max_error', 'context_exactness_failed',
                      'regression_detected', 'regression_reasons', 'worst'):
            require(summary['cases'][key][field] == native[field], 'pack/case aggregation differs')
        results[key] = result
        save(output/(key+'.json'), result); bindings.bind(output/(key+'.json'))
        print(key+': added='+str(result['reference_counts']['support_gained'])
            +', nonzero added='+str(result['added_nonzero_error'])+', maximum='+str(result['added_max_error']), flush=True)
    failures = [key for key, row in sorted(results.items()) if row['regression_detected']]
    exactness = verify_pack_exactness(summary, results)
    require(sorted(summary['cases_with_regressions']) == failures, 'pack fixed-gate failures differ')
    totals = {}
    for condition in ('clean', 'grain'):
        selected = [row for row in results.values() if row['condition'] == condition]
        counts = Counter()
        for row in selected:
            counts.update(row['reference_counts'])
        maxima = [row['added_max_error'] for row in selected if row['added_max_error'] is not None]
        totals[condition] = dict(reference_counts=dict(counts), added_max_error=max(maxima) if maxima else None,
            added_nonzero_error=sum(row['added_nonzero_error'] for row in selected),
            context_added_source_anchor_occurrences=sum(row['context_added_source_anchor_occurrences'] for row in selected),
            context_added_intermediate_occurrences=sum(row['context_added_intermediate_occurrences'] for row in selected))
    reels = None
    if args.assemble_reels:
        bindings.bind(ASSEMBLER, ASSEMBLER_SHA); bindings.bind(WRAPPER)
        command = [sys.executable, str(WRAPPER), '--run', str(review.parent)]
        subprocess.run(command, check=True)
        path = review.parent/'reels'/'report.json'
        reels = dict(path=str(path), sha256=bindings.bind(path), command=command)
        reel_report = read(path)
        require(reel_report['status'] == 'complete' and set(reel_report['outputs']) == {'clean', 'grain'}, 'reel registry differs')
        for item in reel_report['outputs'].values():
            require(item['frames'] == 726 and item['all_frames_array_equal'] is True
                and item['exact_rational_timestamps'] is True, 'reel decoded pixels or timing unverified')
            bindings.bind(inside(path.parent, item['path']), item['file_sha256'])
    bindings.verify()
    save(output/'report.json', dict(status='complete', review=str(review), reference=str(reference), totals=totals,
        cases={key: dict(path=key+'.json', sha256=digest(output/(key+'.json')), worst=row['worst']) for key, row in sorted(results.items())},
        cases_with_regressions=failures, cases_with_nonzero_added_error=exactness,
        all_added_support_exact=not exactness, frames_verified=1452, canonical_arrays_verified=144,
        all_bound_files_unchanged=True, bindings=bindings.files, reels=reels, elapsed_seconds=time.monotonic()-start,
        limitations=['Exact observed context under supplied clean/artwork/geometry contracts, not inferred alpha.',
            'Inherited V23 shape prior remains conditional; its camouflage ambiguity is unchanged.',
            'Full accepted-reference error/support maps recounted; no independent float32 source/truth rerender.',
            'Permanent-baseline counts are bound report aggregation only.',
            'Known-pixel RGB preservation relies on native audit; grain/coincident-source full-RGB hashes are compared.',
            'Support added at coincident originals is reported separately from intermediate-frame gains.',
            'Zero-error added support is a separate check from unchanged four-code gates; other existing defects may remain.',
            'Current-only reels preserve decoded lossy previews, not float32 source precision.']))
    print('Complete singleton-context review; fixed-gate failures='+str(failures)+'; nonzero-added cases='+str(exactness), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--assemble-reels', action='store_true')
    run(parser.parse_args())

