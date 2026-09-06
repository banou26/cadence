"""Independent frozen-map and preservation audit of the V17 profile trial."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'work/regression/runs/v17-profile-v1'
OLD = ROOT / 'work/regression/runs/v16-context-v2-gates'
OUT = Path(__file__).resolve().parent
SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
CASES = tuple(f'{scene}-{condition}' for scene in SCENES for condition in ('clean', 'grain'))
FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')
GEOMETRY = ('output_index', 'source_id', 'drawing_id', 'query_translation')
ALLOWANCE = .0001


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def equal(a, b, name):
    if a != b:
        raise ValueError('independent audit mismatch: '+name)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as target:
        json.dump(value, target, indent=2, allow_nan=False)
        target.write('\n')


def arrays(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def full_counts(error, old_error, known, old_known):
    common = known & old_known
    bad, old_bad = error > 4, old_error > 4
    delta = error.astype(float)-old_error.astype(float)
    masks = dict(newly_bad=common & bad & ~old_bad,
                 amplified=common & old_bad & (delta > ALLOWANCE),
                 resolved=common & old_bad & ~bad)
    counts = dict(current_bad=int((known & bad).sum()), previous_bad=int((old_known & old_bad).sum()),
        common_newly_bad=int(masks['newly_bad'].sum()), common_resolved=int(masks['resolved'].sum()),
        common_already_bad_amplified=int(masks['amplified'].sum()), common_supported=int(common.sum()),
        support_gained=int((known & ~old_known).sum()), support_lost=int((~known & old_known).sum()),
        newly_supported_bad=int((known & ~old_known & bad).sum()),
        lost_supported_previously_bad=int((~known & old_known & old_bad).sum()),
        current_supported=int(known.sum()), previous_supported=int(old_known.sum()),
        current_unknown=int((~known).sum()), previous_unknown=int((~old_known).sum()),
        unknown_current_over4=int((~known & bad).sum()), total_screen_pixels=int(known.size))
    return counts, masks, delta


def main():
    started = time.monotonic()
    if (OUT / 'report.json').exists():
        raise FileExistsError('independent audit report already exists')
    print('Waiting for complete twelve-fit freeze; no V17 quality artifacts read yet.', flush=True)
    while not (RUN / 'all-fits-frozen.json').exists():
        time.sleep(30)
    marker_path = RUN / 'all-fits-frozen.json'
    marker = read(marker_path)
    equal(marker['status'], 'complete', 'global freeze status')
    equal(set(marker['cases']), set(CASES), 'twelve frozen cases')
    bindings = {str(marker_path): sha(marker_path), str(Path(__file__)): sha(__file__)}
    def bind(path, expected):
        path = Path(path).resolve()
        equal(sha(path), expected, str(path))
        if str(path) in bindings:
            equal(bindings[str(path)], expected, 'consistent duplicate binding')
        bindings[str(path)] = expected
    old_summary = read(OLD / 'review/report.json')
    bind(OLD / 'review/report.json', sha(OLD / 'review/report.json'))
    equal(old_summary['status'], 'complete', 'previous complete pack')
    for name, digest in marker['producers'].items():
        bind(RUN / 'producers' / name, digest)
    save(OUT / 'inputs-started.json', dict(global_fit_marker_sha256=sha(marker_path),
        helper_sha256=sha(__file__), previous_review_sha256=sha(OLD / 'review/report.json'),
        twelve_fit_freeze_checked_before_v17_quality=True))
    finished = {}
    while len(finished) < len(CASES):
        progress = False
        for key in CASES:
            path = RUN / 'review' / key / 'report.json'
            if key in finished or not path.exists():
                continue
            report = read(path)
            if report.get('status') != 'complete':
                continue
            progress = True
            bind(path, sha(path))
            old_path = OLD / 'review' / old_summary['cases'][key]['report_path']
            bind(old_path, old_summary['cases'][key]['report_sha256'])
            prior = read(old_path)
            fit_entry = marker['cases'][key]
            fit_path = RUN / fit_entry['fit_path']
            bind(fit_path, fit_entry['fit_sha256'])
            fit = read(fit_path)
            equal(report['source_hashes'], prior['source_hashes'], key+' source hashes')
            equal(report['source_hashes'], fit['source_hashes'], key+' frozen source hashes')
            equal(set(report['source_hashes']), {str(i) for i in range(49)}, key+' all49 sources')
            equal(report['source_anchors'], prior['source_anchors'], key+' source anchors')
            equal(len(report['frames']), 121, key+' all121 frames')
            equal(report['regression_policy']['common_already_bad_amplification_allowance'],
                  ALLOWANCE, 'fixed amplification allowance')
            canonical, current_arrays, prior_arrays = {}, {}, {}
            for identity in ('a', 'b'):
                fresh_item, old_item = report['canonical_files'][identity], prior['canonical_files'][identity]
                fresh_path, previous_path = path.parent / fresh_item['path'], old_path.parent / old_item['path']
                bind(fresh_path, fresh_item['sha256']); bind(previous_path, old_item['sha256'])
                new, old = arrays(fresh_path), arrays(previous_path)
                current_arrays[identity], prior_arrays[identity] = new, old
                for field in FIELDS[2:]:
                    if not same(new[field], old[field]):
                        raise ValueError(key+' changed canonical source support/count/information')
                changed = (new['alpha'].view(np.uint32) != old['alpha'].view(np.uint32))
                changed |= (new['premultiplied'].view(np.uint32) != old['premultiplied'].view(np.uint32)).any(axis=-1)
                protected = (old['state'] == 3) | (old['alpha'] == 0) | ~old['supported']
                if changed[protected].any() or not same(new['state'][protected], old['state'][protected]):
                    raise ValueError(key+' changed protected canonical pixels')
                if changed.any() and (np.any(old['state'][changed] != 1) or np.any(old['alpha'][changed] != 1)
                                     or np.any(new['state'][changed] != 4)):
                    raise ValueError(key+' non-opaque-to-profile change')
                indep_name = fit['profile_recovery']['inputs'][identity]['independent']
                indep_item = fit['files'][indep_name]
                indep_path = fit_path.parent / indep_item['path']
                bind(indep_path, indep_item['sha256'])
                independent = arrays(indep_path)
                for field in FIELDS[:2]:
                    if not same(new[field][changed], independent[field][changed]):
                        raise ValueError(key+' emitted profile differs from fixed source coefficients')
                if key.endswith('-clean') and (changed.any() or not same(new['state'], old['state'])):
                    raise ValueError(key+' clean canonical bytes changed')
                canonical[identity] = dict(changed_pixels=int(changed.sum()), protected_pixels=int(protected.sum()),
                    protected_exact=True, support_count_information_exact=True,
                    independent_profile_bytes_exact=True, state4_pixels=int((new['state'] == 4).sum()),
                    profile_report=fit['profile_recovery']['reports'][identity])
            details_by_frame = defaultdict(list)
            for row in report['error_rows']:
                details_by_frame[row['output_index']].append(row)
            totals = Counter()
            sampled = {kind: dict(count=0, query_material=Counter(), donor_material=Counter(),
                mechanism=Counter(), changed_location=Counter(), marked_thin=0, examples=[])
                for kind in ('newly_bad', 'amplified')}
            max_increase, max_increase_coordinate, exact_render_rows = 0., None, 0
            map_pixels = 0
            for row, before in zip(report['frames'], prior['frames']):
                for field in GEOMETRY:
                    equal(row[field], before[field], key+' geometry '+field)
                equal(row['support_sha256'], before['support_sha256'], key+' query support')
                equal(row['baseline_support_sha256'], before['baseline_support_sha256'], key+' baseline support')
                equal(row['baseline_sha256'], before['baseline_sha256'], key+' baseline RGB')
                rgb_exact = row['current_sha256'] == before['current_sha256']
                exact_render_rows += int(rgb_exact)
                if row['output_index'] % 5 == 0 or key.endswith('-clean'):
                    if not rgb_exact:
                        raise ValueError(key+' clean/coincident-source RGB changed')
                pair = []
                for base, item in ((path.parent, row['error_map']), (old_path.parent, before['error_map'])):
                    p = base / item['path']; bind(p, item['sha256']); pair.append(arrays(p))
                current_map, old_map = pair
                if not same(current_map['known'], old_map['known']):
                    raise ValueError(key+' actual decoded support map differs')
                counts, masks, delta = full_counts(current_map['error'], old_map['error'],
                                                   current_map['known'], old_map['known'])
                equal(counts, row['reference_comparison'], key+' independently recounted frame metrics')
                totals.update(counts)
                map_pixels += current_map['known'].size
                for kind, mask in masks.items():
                    if kind == 'resolved' or not mask.any():
                        continue
                    increase = np.where(mask, delta, -np.inf)
                    flat = int(np.argmax(increase))
                    value = float(increase.ravel()[flat])
                    if value > max_increase:
                        y, x = np.unravel_index(flat, delta.shape)
                        max_increase = value
                        max_increase_coordinate = dict(output_index=row['output_index'], screen_xy=[int(x), int(y)],
                            kind=kind, old_error=float(old_map['error'][y, x]), new_error=float(current_map['error'][y, x]))
                for detail in details_by_frame[row['output_index']]:
                    x, y = detail['screen_xy']
                    for kind in sampled:
                        if not masks[kind][y, x]:
                            continue
                        record = sampled[kind]
                        record['count'] += 1
                        for name in ('query_material', 'donor_material', 'mechanism'):
                            record[name][detail[name]] += 1
                        record['marked_thin'] += int(detail['query_marked_thin'])
                        changed_at = []
                        art = detail['drawing_id']
                        for label in ('query', 'donor'):
                            lx, ly = detail[label+'_local_xy']
                            a, b = current_arrays[art], prior_arrays[art]
                            inside = 0 <= ly < a['alpha'].shape[0] and 0 <= lx < a['alpha'].shape[1]
                            if inside and (a['alpha'][ly, lx] != b['alpha'][ly, lx]
                                    or np.any(a['premultiplied'][ly, lx] != b['premultiplied'][ly, lx])):
                                changed_at.append(label)
                        label = '+'.join(changed_at) if changed_at else 'neither_sampled_art_texel'
                        record['changed_location'][label] += 1
                        if len(record['examples']) < 8:
                            record['examples'].append(dict(detail, previous_candidate_error=float(old_map['error'][y, x]),
                                increase=float(delta[y, x]), changed_location=label))
            equal(dict(totals), report['reference_comparison'], key+' full-case reference totals')
            result = dict(case=key, source_hashes_equal=True, source_count=49, source_anchor_rows_equal=49,
                canonical=canonical, full_frame_reference_counts=dict(totals), independently_counted_query_pixels=map_pixels,
                query_support_exact_all121=True, geometry_exact_all121=True, current_rgb_exact_rows=exact_render_rows,
                clean_rgb_exact_all121=key.endswith('-clean') and exact_render_rows == 121,
                maximum_regression_error_increase=max_increase, maximum_increase_coordinate=max_increase_coordinate,
                bounded_regression_detail_samples=sampled,
                sample_limitation='Causes use only the existing bounded per-frame diagnostic rows; counts above cover every pixel. '
                                  'Sample cause frequencies are not whole-frame frequencies or independent validation.',
                canonical_truth_risks=report['canonical_risks'], previous_candidate_truth_risks=report['reference_canonical_risks'],
                material_totals=report['materials'], worst=report['worst'],
                report_path=str(path), report_sha256=sha(path), prior_report_sha256=sha(old_path))
            save(OUT / (key+'.json'), result)
            finished[key] = result
            print(json.dumps(dict(case=key, changed=sum(v['changed_pixels'] for v in canonical.values()),
                bad=totals['current_bad'], old_bad=totals['previous_bad'], new=totals['common_newly_bad'],
                amplified=totals['common_already_bad_amplified'], resolved=totals['common_resolved'],
                support_exact=True)), flush=True)
        if len(finished) < len(CASES) and not progress:
            time.sleep(30)
    while not (RUN / 'review/report.json').exists():
        time.sleep(30)
    summary = read(RUN / 'review/report.json')
    equal(summary['status'], 'complete', 'new full review status')
    equal(set(summary['cases']), set(CASES), 'new full review denominator')
    bind(RUN / 'review/report.json', sha(RUN / 'review/report.json'))
    for key, result in finished.items():
        equal(summary['cases'][key]['report_sha256'], result['report_sha256'], key+' final completion binding')
    for path, digest in bindings.items():
        equal(sha(path), digest, 'unchanged final input '+path)
    aggregate = Counter()
    for result in finished.values():
        aggregate.update(result['full_frame_reference_counts'])
    save(OUT / 'report.json', dict(status='complete', global_fit_freeze_preceded_quality=True,
        cases=finished, counts=dict(cases=12, source_rows=588, query_rows=1452,
            independently_recounted_query_pixels=sum(v['independently_counted_query_pixels'] for v in finished.values())),
        aggregate_full_frame_reference_counts=dict(aggregate), input_bindings=bindings,
        producer_and_inputs_unchanged=True, no_new_fixture_or_oracle_construction=True,
        elapsed_seconds=time.monotonic()-started))
    print('Independent full-map and preservation audit complete.', flush=True)


if __name__ == '__main__':
    main()
