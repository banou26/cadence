"""Independently recount a completed V21 pack and package current-only previews.

This post-render review checks full archived error/support maps, canonical array
bytes and report bindings. It is not a second source fitter or oracle renderer.
Video assembly reuses the preserved, hash-checked six-scene stream-copy helper,
which independently checks every decoded preview frame and rational timestamp.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
CASES = {scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain')}
FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio', 'state')
ASSEMBLER = ROOT/'work/regression/runs/v16-context-v1/reels/assemble_reels.py'
ASSEMBLER_SHA = 'e6353fe7dfa1243e42cec2dda5ea987d7af8304531e618af1e54da82f7339e5e'
WRAPPER = ROOT/'work/regression/v17-diagnostics/build_reels.py'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as target:
        json.dump(value, target, indent=2, allow_nan=False)
        target.write('\n')


def inside(root, relative):
    root = Path(root).resolve()
    result = (root/relative).resolve()
    require(result.is_relative_to(root), 'archive path escapes its directory')
    return result


def array_digest(value):
    array = np.ascontiguousarray(value)
    result = hashlib.sha256(array.dtype.str.encode()+str(array.shape).encode())
    result.update(memoryview(array).cast('B'))
    return result.hexdigest()


def same_bytes(first, second):
    return (first.dtype == second.dtype and first.shape == second.shape
        and first.tobytes() == second.tobytes())


def recount(error, known, old_error, old_known):
    for e, k in ((error, known), (old_error, old_known)):
        require(e.ndim == 2 and e.dtype == np.float32 and k.shape == e.shape
            and k.dtype == bool and np.isfinite(e).all() and not (e < 0).any(), 'invalid archived error/support map')
    require(error.shape == old_error.shape, 'reference map shape differs')
    common = known & old_known
    gained, lost = known & ~old_known, old_known & ~known
    bad, old_bad = error > 4, old_error > 4
    counts = dict(current_bad=int((known & bad).sum()), previous_bad=int((old_known & old_bad).sum()),
        common_newly_bad=int((common & bad & ~old_bad).sum()),
        common_resolved=int((common & ~bad & old_bad).sum()),
        common_already_bad_amplified=int((common & old_bad
            & (error.astype(np.float64)-old_error.astype(np.float64) > 1e-4)).sum()),
        common_supported=int(common.sum()), support_gained=int(gained.sum()), support_lost=int(lost.sum()),
        newly_supported_bad=int((gained & bad).sum()), lost_supported_previously_bad=int((lost & old_bad).sum()),
        current_supported=int(known.sum()), previous_supported=int(old_known.sum()),
        current_unknown=int((~known).sum()), previous_unknown=int((~old_known).sum()),
        unknown_current_over4=int((~known & bad).sum()), total_screen_pixels=int(known.size))
    details = dict(added_max_error=float(error[gained].max()) if gained.any() else None,
        added_nonzero_error=int((gained & (error != 0)).sum()),
        errors_outside_added_support_byte_equal=same_bytes(error[~gained], old_error[~gained]))
    return counts, details


class Bindings:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None):
        name = str(Path(path).resolve())
        actual = digest(name)
        require(expected is None or actual == expected, 'file hash differs: '+name)
        require(name not in self.files or self.files[name] == actual, 'bound file changed: '+name)
        self.files[name] = actual
        return actual

    def verify(self):
        for path, expected in self.files.items():
            require(digest(path) == expected, 'bound input changed during review: '+path)


def load_map(path, item, bindings):
    target = inside(path.parent, item['path'])
    bindings.bind(target, item['sha256'])
    with np.load(target, allow_pickle=False) as archive:
        require(set(archive.files) == {'error', 'known'}, 'unexpected error map fields')
        return archive['error'], archive['known']


def inspect_case(path, old_path, bindings):
    report, previous = read(path), read(old_path)
    require(report.get('status') == previous.get('status') == 'complete', 'incomplete case')
    for key in ('scene_id', 'condition', 'fixture_kwargs', 'fixture_spec', 'source_hashes', 'clock', 'regression_policy'):
        require(report[key] == previous[key], 'case input or policy differs: '+key)
    require(report['clock'] == dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), 'unexpected clock')
    require(report['regression_policy']['error_threshold'] == 4
        and report['regression_policy']['common_already_bad_amplification_allowance'] == 1e-4,
        'fixed four-code/amplification gate differs')
    require(len(report['frames']) == len(previous['frames']) == 121, 'incomplete frame maps')
    require(set(report['canonical_files']) == set(previous['canonical_files']) == {'a', 'b'}, 'canonical identities differ')
    canonical = {}
    for identity in ('a', 'b'):
        files = []
        for location, row in ((path, report), (old_path, previous)):
            item = row['canonical_files'][identity]
            target = inside(location.parent, item['path'])
            bindings.bind(target, item['sha256'])
            files.append(target)
        with np.load(files[0], allow_pickle=False) as current, np.load(files[1], allow_pickle=False) as old:
            require(set(current.files) == set(old.files) == set(FIELDS), 'canonical fields differ')
            for name in FIELDS:
                require(same_bytes(current[name], old[name]), 'canonical field changed: '+identity+'/'+name)
        canonical[identity] = dict(fields=list(FIELDS), all_array_bytes_equal=True)
    require([row['source_id'] for row in report['source_anchors']] == list(range(49))
        and all(row['original_exact'] is True for row in report['source_anchors']), '49 reported source anchors required')
    totals, baseline_sum = Counter(), Counter()
    frame_details, maximum, nonzero_added = [], None, 0
    for index, (row, old) in enumerate(zip(report['frames'], previous['frames'])):
        require(row['output_index'] == old['output_index'] == index, 'frame index differs')
        for key in ('source_id', 'drawing_id', 'query_translation', 'baseline_sha256', 'baseline_support_sha256'):
            require(row[key] == old[key], 'frame geometry or baseline binding differs: '+key)
        error, known = load_map(path, row['error_map'], bindings)
        old_error, old_known = load_map(old_path, old['error_map'], bindings)
        require(array_digest(known) == row['support_sha256'] and array_digest(old_known) == old['support_sha256'],
            'map support hash differs from frame record')
        counts, details = recount(error, known, old_error, old_known)
        require(counts == row['reference_comparison'], 'frame reference counts differ from full maps')
        require(counts['support_gained'] == row['bucket_added_pixels']
            and counts['newly_supported_bad'] == row['bucket_added_bad'], 'bucket-added counts differ')
        require(counts['support_lost'] == 0 and details['errors_outside_added_support_byte_equal'],
            'accepted output error/support changed outside new support')
        current_max = float(error[known].max()) if known.any() else None
        require(current_max == row['current_max'], 'frame supported maximum differs')
        if report['condition'] == 'grain':
            require(same_bytes(error, old_error) and same_bytes(known, old_known)
                and row['current_sha256'] == old['current_sha256'], 'grain maps or recorded RGB hash changed')
        if index % 5 == 0:
            require(row['current_sha256'] == old['current_sha256'], 'coincident source RGB hash differs')
        if details['added_max_error'] is not None:
            maximum = max(maximum or 0., details['added_max_error'])
        nonzero_added += details['added_nonzero_error']
        totals.update(counts)
        baseline_sum.update(row['baseline_comparison'])
        frame_details.append(dict(output_index=index, **details, added_pixels=counts['support_gained']))
    require(dict(totals) == report['reference_comparison'], 'case aggregate reference counts differ')
    require(dict(baseline_sum) == report['baseline_comparison'], 'case baseline aggregation differs')
    require(totals['support_gained'] == report['bucket_added_pixel_occurrences'], 'case added count differs')
    return dict(scene_id=report['scene_id'], condition=report['condition'], frames_verified=121,
        reference_counts=dict(totals), added_max_error=maximum, added_nonzero_error=nonzero_added,
        canonical=canonical, errors_outside_added_support_byte_equal=True,
        grain_maps_and_recorded_rgb_hashes_unchanged=report['condition'] == 'grain',
        reported_source_anchor_flags_checked=49, coincident_source_rgb_hashes_matched=25,
        baseline_counts_report_aggregation_only=dict(baseline_sum), frames=frame_details)


def run(args):
    start = time.monotonic()
    review, output = args.review.resolve(), args.out.resolve()
    require(not output.exists(), 'fresh review output directory required')
    summary = read(review/'report.json')
    marker = read(review.parent/'all-fits-frozen.json')
    require(summary.get('status') == marker.get('status') == 'complete'
        and set(summary.get('cases', {})) == set(marker.get('cases', {})) == CASES
        and marker.get('all_candidates_fixed_before_any_oracle_scoring') is True,
        'all twelve cases must be globally frozen and completed before review')
    reference = Path(summary['reference']).resolve()
    old_summary = read(reference/'report.json')
    require(old_summary.get('status') == 'complete' and set(old_summary.get('cases', {})) == CASES,
        'complete six-scene clean/grain accepted reference required')
    bindings = Bindings()
    for path in (Path(__file__), ROOT/'eval/test_bucket_pack_review.py', review/'report.json',
                 review.parent/'all-fits-frozen.json', reference/'report.json'):
        bindings.bind(path)
    bindings.bind(review.parent/'suite-design.json', marker['suite_design_sha256'])
    bindings.bind(review/'audit-inputs-frozen.json', summary['audit_inputs_sha256'])
    frozen = read(review/'audit-inputs-frozen.json')
    require(frozen['producers'] == marker['producers'], 'native/audit producer binding differs')
    for field in ('files', 'reference_files'):
        for path, expected in frozen[field].items():
            bindings.bind(path, expected)
    for path, expected in marker['producers'].items():
        bindings.bind(ROOT/path, expected)
        bindings.bind(review.parent/'producers'/path, expected)
    for key in sorted(CASES):
        for directory, pack in ((review, summary), (reference, old_summary)):
            item = pack['cases'][key]
            require(item['report_path'] == key+'/report.json', 'case report path/identity differs')
            bindings.bind(directory/item['report_path'], item['report_sha256'])
    output.mkdir(parents=True)
    save(output/'inputs-frozen.json', dict(status='frozen_before_postrender_review', review=str(review),
        reference=str(reference), bindings=bindings.files, full_maps_per_case=121,
        scope='post-render archive recount, not source fitting or new prospective native provenance'))
    results = {}
    for key in sorted(CASES):
        result = inspect_case(review/key/'report.json', reference/key/'report.json', bindings)
        require(result['scene_id']+'-'+result['condition'] == key, 'case report identity differs from complete registry')
        results[key] = result
        for name in ('baseline_comparison', 'reference_comparison', 'bucket_added_pixel_occurrences'):
            require(summary['cases'][key][name] == read(review/key/'report.json')[name], 'pack/case total differs')
        save(output/(key+'.json'), result)
        print(key+': added='+str(result['reference_counts']['support_gained'])
            +', added max error='+str(result['added_max_error']), flush=True)
    totals = {}
    for condition in ('clean', 'grain'):
        selected = [row for row in results.values() if row['condition'] == condition]
        counts = Counter()
        for row in selected:
            counts.update(row['reference_counts'])
        maxima = [row['added_max_error'] for row in selected if row['added_max_error'] is not None]
        totals[condition] = dict(reference_counts=dict(counts),
            added_max_error=max(maxima) if maxima else None,
            added_nonzero_error=sum(row['added_nonzero_error'] for row in selected))
    reels = None
    if args.assemble_reels:
        bindings.bind(ASSEMBLER, ASSEMBLER_SHA)
        bindings.bind(WRAPPER)
        command = [sys.executable, str(WRAPPER), '--run', str(review.parent)]
        subprocess.run(command, check=True)
        reel_path = review.parent/'reels'/'report.json'
        reels = dict(report_path=str(reel_path), sha256=bindings.bind(reel_path), command=command)
    bindings.verify()
    save(output/'report.json', dict(status='complete', input_review=str(review), reference=str(reference),
        totals=totals, cases={key: dict(path=key+'.json', sha256=digest(output/(key+'.json')))
            for key in sorted(results)}, frames_verified=12*121, canonical_arrays_verified=12*2*len(FIELDS),
        bindings=bindings.files, all_bound_files_unchanged=True, reels=reels,
        elapsed_seconds=time.monotonic()-start,
        limitations=['Error/support maps recounted independently; no new oracle rendering or source-fit replay.',
            'Full floating RGB is not archived. RGB preservation uses native frame hashes, not independently recomputed float32 images.',
            '49 source-anchor flags per case are report checks; 25 coincident frame hashes per case match the accepted report.',
            'Permanent-baseline totals are summed from case frame reports; only accepted V16 comparisons are independently recounted from maps.',
            'Reels, when requested, preserve every decoded pixel of existing lossy previews and compare original/current only.']))
    print('All twelve post-render archive reviews complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--assemble-reels', action='store_true')
    run(parser.parse_args())
