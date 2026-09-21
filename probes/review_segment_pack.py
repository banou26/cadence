"""Post-render V22 full-map recount and current-only review exports.

Accepted-reference and V16 error/support maps are independently recounted.
Permanent-baseline totals and floating RGB preservation rely on bound native
reports; this tool does not rerender float32 source/truth images or fit artwork.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction
import hashlib
from pathlib import Path
import subprocess
import sys
import time

import av
import cv2
import numpy as np

from probes.hd_video import CheckedVideo, compatible_preview
from probes.review_bucket_pack import (ROOT, CASES, FIELDS, ASSEMBLER, ASSEMBLER_SHA,
    WRAPPER, Bindings, array_digest, digest, inside, load_map, read, recount,
    require, same_bytes, save)


FAILURES = ('common_newly_bad', 'common_already_bad_amplified', 'newly_supported_bad', 'support_lost')


def change_location(error, known, previous, direction, frame):
    """Largest supported error increase/decrease, with stable row-major ties."""
    require(direction in ('worse', 'better'), 'known change direction required')
    difference = error.astype(np.float64)-previous.astype(np.float64)
    score = difference if direction == 'worse' else -difference
    eligible = known & (score > 1e-4)
    if not eligible.any():
        return None
    y, x = np.unravel_index(np.where(eligible, score, -np.inf).argmax(), score.shape)
    return dict(output_index=frame, screen_xy=[int(x), int(y)], magnitude=float(score[y, x]),
        current_error=float(error[y, x]), accepted_error=float(previous[y, x]), direction=direction)


def inspect_case(path, reference_path, v16_path, bindings):
    report, previous, v16 = map(read, (path, reference_path, v16_path))
    require(all(value.get('status') == 'complete' for value in (report, previous, v16)), 'incomplete case')
    require(report['condition'] in ('clean', 'grain'), 'known clean/grain condition required')
    for name in ('scene_id', 'condition', 'fixture_kwargs', 'fixture_spec', 'source_hashes', 'clock', 'regression_policy'):
        require(report[name] == previous[name] == v16[name], 'case input or fixed gate differs: '+name)
    require(report['clock'] == dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), 'unexpected source/output clock')
    require(report['regression_policy']['error_threshold'] == 4
        and report['regression_policy']['common_already_bad_amplification_allowance'] == 1e-4, 'fixed gate changed')
    require(all(len(value['frames']) == 121 for value in (report, previous, v16)), '121 complete frame records required')
    canonical = {}
    require(all(set(value['canonical_files']) == {'a', 'b'} for value in (report, previous, v16)), 'canonical registry differs')
    for identity in ('a', 'b'):
        archives = []
        for location, meta in ((path, report), (reference_path, previous), (v16_path, v16)):
            item = meta['canonical_files'][identity]
            target = inside(location.parent, item['path'])
            bindings.bind(target, item['sha256'])
            with np.load(target, allow_pickle=False) as source:
                require(set(source.files) == set(FIELDS), 'canonical archive schema differs')
                archives.append({name: source[name] for name in FIELDS})
        current, accepted, original = archives
        require(all(same_bytes(accepted[name], original[name]) for name in FIELDS),
            'accepted clean-support extension unexpectedly changed V16 canonical arrays')
        for name in FIELDS:
            require(current[name].shape == original[name].shape and current[name].dtype == original[name].dtype,
                'candidate canonical field shape/type differs')
            if name not in ('premultiplied', 'alpha') or report['condition'] == 'clean':
                require(same_bytes(current[name], original[name]), 'standing canonical field changed: '+name)
        changed = np.any(current['premultiplied'].view(np.uint32) != original['premultiplied'].view(np.uint32), axis=-1)
        changed |= current['alpha'].view(np.uint32) != original['alpha'].view(np.uint32)
        require(not np.any(changed & ~original['supported']), 'unsupported canonical coefficient changed')
        canonical[identity] = dict(changed_coefficient_texels=int(changed.sum()),
            support_count_information_and_historical_state_bytes_equal=True)
    require([row['source_id'] for row in report['source_anchors']] == list(range(49))
        and all(row['original_exact'] is True for row in report['source_anchors']), '49 reported source anchors required')
    totals = {name: Counter() for name in ('reference', 'v16', 'baseline')}
    changes = {'worse': None, 'better': None}
    worst = None
    inherited_occurrences = 0
    for index, (row, old, original) in enumerate(zip(report['frames'], previous['frames'], v16['frames'])):
        require(row['output_index'] == old['output_index'] == original['output_index'] == index, 'frame index differs')
        for name in ('source_id', 'drawing_id', 'query_translation', 'baseline_sha256', 'baseline_support_sha256'):
            require(row[name] == old[name] == original[name], 'source geometry or permanent-baseline hash differs: '+name)
        require(row['v16_sha256'] == original['current_sha256']
            and row['v16_support_sha256'] == original['support_sha256'], 'native V16 frame binding differs')
        error, known = load_map(path, row['error_map'], bindings)
        previous_error, previous_known = load_map(reference_path, old['error_map'], bindings)
        v16_error, v16_known = load_map(v16_path, original['error_map'], bindings)
        for mask, frame in ((known, row), (previous_known, old), (v16_known, original)):
            require(array_digest(mask) == frame['support_sha256'], 'archived support/frame hash differs')
        require(same_bytes(known, previous_known), 'native support differs from accepted V21 support')
        inherited = int((known & ~v16_known).sum())
        require(row['inherited_clean_support_pixels'] == inherited, 'inherited clean-support count differs')
        inherited_occurrences += inherited
        if report['condition'] == 'grain':
            require(same_bytes(previous_error, v16_error) and same_bytes(previous_known, v16_known)
                and old['current_sha256'] == original['current_sha256'], 'grain accepted reference differs from V16')
        for name, old_error, old_known in (('reference', previous_error, previous_known), ('v16', v16_error, v16_known)):
            counts, _ = recount(error, known, old_error, old_known)
            require(counts == row[name+'_comparison'], 'independent '+name+' frame counts differ')
            totals[name].update(counts)
        totals['baseline'].update(row['baseline_comparison'])
        if report['condition'] == 'clean':
            require(same_bytes(error, previous_error) and row['current_sha256'] == old['current_sha256'],
                'clean errors or recorded full-RGB hash changed from accepted V21')
        if index % 5 == 0:
            require(row['current_sha256'] == old['current_sha256'] == original['current_sha256'],
                'coincident original source RGB hash changed')
        maximum = float(error[known].max()) if known.any() else None
        require(maximum == row['current_max'], 'supported maximum differs')
        if maximum is not None and (worst is None or maximum > worst['maximum']):
            y, x = np.unravel_index(np.where(known, error, -1).argmax(), known.shape)
            worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)])
        for direction in changes:
            location = change_location(error, known, previous_error, direction, index)
            if location is not None and (changes[direction] is None or location['magnitude'] > changes[direction]['magnitude']):
                changes[direction] = location
    for name, values in totals.items():
        require(dict(values) == report[name+'_comparison'], 'case '+name+' aggregation differs')
    require(report['accepted_clean_added_pixel_occurrences'] == inherited_occurrences,
        'case inherited clean-support aggregation differs')
    for name, value in (worst or {}).items():
        require(report['worst'][name] == value, 'case worst location or value differs')
    reasons = [name+':'+field for name in ('baseline', 'reference', 'v16') for field in FAILURES if totals[name][field]]
    require(report['regression_detected'] == bool(reasons) and set(report['regression_reasons']) == set(reasons),
        'reported case regression status differs from recounted gates')
    return dict(scene_id=report['scene_id'], condition=report['condition'], frames_verified=121,
        reference_counts=dict(totals['reference']), v16_counts=dict(totals['v16']),
        baseline_counts_report_aggregation_only=dict(totals['baseline']), worst=worst,
        inherited_clean_support_occurrences=inherited_occurrences,
        regression_detected=bool(reasons), regression_reasons=reasons, canonical=canonical,
        largest_supported_changes=changes, native_support_exact_accepted_reference=True,
        clean_errors_and_recorded_rgb_hashes_unchanged=report['condition'] == 'clean',
        reported_source_anchor_flags_checked=49, coincident_source_rgb_hashes_matched=25)


def crop_panel(frame, screen_xy, side=384):
    """Copy matching original/current regions at native pixel scale; no resize."""
    require(frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[-1] == 3
        and frame.shape[0] > 48 and frame.shape[1] % 2 == 0, 'native comparison master shape required')
    height, width = frame.shape[0]-48, frame.shape[1]//2
    x, y = screen_xy
    require(0 <= x < width and 0 <= y < height, 'crop event lies outside screen')
    side = min(side, height, width)
    require(type(side) is int and side > 0, 'positive crop side required')
    x0, y0 = max(0, min(x-side//2, width-side)), max(0, min(y-side//2, height-side))
    panel = np.zeros((48+side, 2*side, 3), np.uint8)
    panel[48:, :side] = frame[48+y0:48+y0+side, x0:x0+side]
    panel[48:, side:] = frame[48+y0:48+y0+side, width+x0:width+x0+side]
    return panel, [x0, y0, side, side]


def export_crop(review, output, key, event, bindings):
    """Encode only the new lossless original/current master, after map review."""
    report = read(review/key/'report.json')
    item = report['exports']['comparison']
    source_path = review/key/'comparison-rgb8.mp4'
    require(Path(item['path']).resolve() == source_path.resolve(), 'crop input is not current comparison master')
    bindings.bind(source_path, item['file_sha256'])
    output.mkdir(parents=True, exist_ok=False)
    target = output/'comparison-rgb8.mp4'
    source_hash = hashlib.sha256()
    rectangle = None
    with av.open(str(source_path)) as source, ExitStack() as stack:
        require(len(source.streams) == 1 and len(source.streams.video) == 1, 'one source video stream required')
        stream = source.streams.video[0]; stream.codec_context.thread_count = 2
        writer = None
        for index, frame in enumerate(source.decode(stream)):
            require(index < 121 and frame.pts is not None
                and frame.pts*frame.time_base == Fraction(index, 60), 'source master clock differs')
            pixels = np.ascontiguousarray(frame.to_ndarray(format='bgr24'))
            source_hash.update(memoryview(pixels).cast('B'))
            panel, rectangle = crop_panel(pixels, event['screen_xy'])
            if writer is None:
                writer = stack.enter_context(CheckedVideo(target, panel.shape[:2], rate=60, expected_frames=121))
            side = panel.shape[1]//2
            cv2.putText(panel, key+': ORIGINAL', (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(panel, 'CURRENT (60fps)', (side+8, 17), cv2.FONT_HERSHEY_SIMPLEX, .4, (235, 235, 235), 1, cv2.LINE_AA)
            label = ('Largest supported error '+('increase' if event['direction'] == 'worse' else 'decrease')
                +'; event frame '+str(event['output_index'])+'; red = unresolved')
            cv2.putText(panel, label, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, .4, (235, 235, 235), 1, cv2.LINE_AA)
            writer.write(panel)
        require(writer is not None, 'empty current comparison master')
        require(source_hash.hexdigest() == item['decoded_pixel_sha256'] == item['input_pixel_sha256'],
            'decoded current master differs from native export hash')
    preview = compatible_preview(target, output/'comparison-preview.mp4')
    result = dict(case=key, selected_after_all_twelve_map_reviews=True, event=event, screen_rectangle=rectangle,
        source_path=str(source_path), source_sha256=item['file_sha256'], source_decoded_sha256=source_hash.hexdigest(),
        crop_pixel_scale='1:1 original/current pixels; only header is new', master=writer.report, preview=preview,
        limitation='RGB8 native-master crop; preview is lossy; no older candidate pixels included')
    save(output/'report.json', result)
    for artifact in (result['master'], result['preview']):
        bindings.bind(inside(output, artifact['path']), artifact['file_sha256'])
    bindings.bind(output/'report.json')
    return result


def run(args):
    start = time.monotonic()
    review, output = args.review.resolve(), args.out.resolve()
    require(not output.exists(), 'fresh post-render review directory required')
    summary, marker = read(review/'report.json'), read(review.parent/'all-fits-frozen.json')
    require(summary.get('status') == marker.get('status') == 'complete'
        and set(summary.get('cases', {})) == set(marker.get('cases', {})) == CASES
        and marker.get('all_candidates_fixed_before_any_oracle_scoring') is True,
        'all twelve candidates must be frozen and rendered before review')
    reference, v16 = Path(summary['reference']).resolve(), Path(summary['v16_reference']).resolve()
    packs = {location: read(location/'report.json') for location in (reference, v16)}
    require(all(pack.get('status') == 'complete' and set(pack.get('cases', {})) == CASES for pack in packs.values()),
        'complete accepted-reference and V16 packs required')
    bindings = Bindings()
    for path in (Path(__file__), ROOT/'eval/test_segment_pack_review.py', ROOT/'probes/review_bucket_pack.py',
                 ROOT/'probes/hd_video.py', review/'report.json', review.parent/'all-fits-frozen.json',
                 reference/'report.json', v16/'report.json'):
        bindings.bind(path)
    bindings.bind(review.parent/'suite-design.json', marker['suite_design_sha256'])
    bindings.bind(review/'audit-inputs-frozen.json', summary['audit_inputs_sha256'])
    frozen = read(review/'audit-inputs-frozen.json')
    require(frozen['producers'] == marker['producers'], 'native/audit producer closure differs')
    for name in ('files', 'reference_files', 'v16_reference_files'):
        for path, expected in frozen[name].items():
            bindings.bind(path, expected)
    for path, expected in marker['producers'].items():
        bindings.bind(ROOT/path, expected)
        bindings.bind(review.parent/'producers'/path, expected)
    for key in sorted(CASES):
        for location, pack in ((review, summary), *packs.items()):
            item = pack['cases'][key]
            require(item['report_path'] == key+'/report.json', 'case path/identity differs')
            bindings.bind(location/item['report_path'], item['report_sha256'])
    output.mkdir(parents=True)
    save(output/'inputs-frozen.json', dict(status='frozen_before_postrender_review', bindings=bindings.files,
        review=str(review), reference=str(reference), v16=str(v16),
        scope='archive recount and display packaging, not a new fit or float32 renderer'))
    results = {}
    for key in sorted(CASES):
        result = inspect_case(review/key/'report.json', reference/key/'report.json', v16/key/'report.json', bindings)
        require(result['scene_id']+'-'+result['condition'] == key, 'case registry identity differs')
        for mode in ('baseline', 'reference', 'v16'):
            actual = result['baseline_counts_report_aggregation_only'] if mode == 'baseline' else result[mode+'_counts']
            require(summary['cases'][key][mode+'_comparison'] == actual, 'top-level case '+mode+' counts differ')
        require(summary['cases'][key]['regression_detected'] == result['regression_detected'], 'pack/case status differs')
        results[key] = result
        save(output/(key+'.json'), result)
        bindings.bind(output/(key+'.json'))
        print(key+': current bad='+str(result['reference_counts']['current_bad'])
            +', reasons='+str(result['regression_reasons']), flush=True)
    failures = [key for key, row in sorted(results.items()) if row['regression_detected']]
    require(sorted(summary['cases_with_regressions']) == failures, 'aggregate case failure list differs')
    totals = {}
    for condition in ('clean', 'grain'):
        totals[condition] = {}
        for mode in ('reference', 'v16'):
            values = Counter()
            for row in results.values():
                if row['condition'] == condition:
                    values.update(row[mode+'_counts'])
            totals[condition][mode] = dict(values)
    reels, crops = None, {}
    if args.assemble_reels:
        bindings.bind(ASSEMBLER, ASSEMBLER_SHA); bindings.bind(WRAPPER)
        command = [sys.executable, str(WRAPPER), '--run', str(review.parent)]
        subprocess.run(command, check=True)
        path = review.parent/'reels'/'report.json'
        reels = dict(path=str(path), sha256=bindings.bind(path), command=command)
        reel_report = read(path)
        require(reel_report['status'] == 'complete' and set(reel_report['outputs']) == {'clean', 'grain'},
            'complete two-condition reel registry required')
        for artifact in reel_report['outputs'].values():
            require(artifact['frames'] == 726 and artifact['all_frames_array_equal'] is True
                and artifact['exact_rational_timestamps'] is True, 'reel pixel/clock verification incomplete')
            bindings.bind(inside(path.parent, artifact['path']), artifact['file_sha256'])
    if args.crops:
        for direction in ('worse', 'better'):
            eligible = [(key, row['largest_supported_changes'][direction]) for key, row in sorted(results.items())
                if row['largest_supported_changes'][direction] is not None]
            if eligible:
                key, event = max(eligible, key=lambda item: item[1]['magnitude'])
                crops[direction] = export_crop(review, output/('crop-'+direction), key, event, bindings)
    bindings.verify()
    save(output/'report.json', dict(status='complete', review=str(review), reference=str(reference), v16=str(v16),
        totals=totals, cases={key: dict(path=key+'.json', sha256=digest(output/(key+'.json')),
            worst=row['worst'], regression_reasons=row['regression_reasons']) for key, row in sorted(results.items())},
        cases_with_regressions=failures, frames_verified=12*121, all_bound_files_unchanged=True,
        bindings=bindings.files, reels=reels, crops=crops, elapsed_seconds=time.monotonic()-start,
        limitations=['Accepted-reference and V16 full error/support maps recounted; no independent float32 oracle rerender.',
            'Permanent-baseline counts are report aggregation only; its per-frame image/support hashes match accepted V16 records.',
            'Clean full-RGB and coincident-source preservation use native float32 hashes; these images are not archived independently.',
            '49 source-anchor flags per case are report checks; 25 coincident frame hashes match both accepted references.',
            'Reels preserve decoded lossy previews. Targeted crops use only the new lossless RGB8 comparison masters.']))
    print('All twelve segment archive reviews and requested exports complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--assemble-reels', action='store_true')
    parser.add_argument('--crops', action='store_true')
    run(parser.parse_args())
