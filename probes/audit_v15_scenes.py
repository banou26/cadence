"""Independent post-freeze six-case audit and original/current video exporter.

All scene fits and the shared experiment design must be frozen before any
fixture is constructed. Scene roles never depend on results. Supplied clean
backgrounds/occluders and exact integer geometry remain controlled inputs.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from fractions import Fraction
import multiprocessing
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.audit_occupancy_graph import composite, rgb8, array_sha
from probes.audit_v12_candidate import canonical_risks, error_rows
from probes.audit_v14_candidate import array_summary
from probes.audit_v11_complexity import FIELDS
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _observation_hash

ROLES = {'platform': 'development', 'desk': 'heldout', 'coast': 'heldout'}
CASE_KEYS = {scene+'-'+condition for scene in ROLES for condition in ('clean', 'grain')}
MAX_ERROR_ROWS_PER_FRAME = 8
REQUIRED_PRODUCERS = {'probes/audit_v15_scenes.py', 'eval/test_v15_scenes_audit.py',
    'eval/multiscene_fixture.py', 'probes/audit_v14_candidate.py', 'probes/audit_v12_candidate.py',
    'probes/audit_occupancy_graph.py', 'probes/hd_video.py'}


def normalized_role(role):
    if role in ('heldout', 'holdout'):
        return 'heldout'
    if role == 'development':
        return role
    raise ValueError('unrecognized fixed scene role')


def inside(path, parent):
    resolved = (parent/path).resolve()
    if not resolved.is_relative_to(parent.resolve()):
        raise ValueError('suite-owned path escapes its directory')
    return resolved


def verify_suite(run):
    run = run.resolve()
    marker = read(run/'all-fits-frozen.json')
    if set(marker.get('cases', {})) != CASE_KEYS or not marker.get('all_candidates_fixed_before_any_oracle_scoring'):
        raise ValueError('all six fixed scene/condition fits must freeze before oracle access')
    if not REQUIRED_PRODUCERS.issubset(marker.get('producers', {})):
        raise ValueError('auditor, factory and rendering producers must be bound before evaluation')
    checked = {}
    def check(path, expected):
        path = Path(path).resolve()
        actual = sha(path)
        if actual != expected:
            raise ValueError('frozen input or producer changed: '+str(path))
        checked[str(path)] = actual
    design = inside(marker['suite_design_path'], run)
    check(design, marker['suite_design_sha256'])
    for filename, expected in marker['producers'].items():
        check(inside(filename, ROOT), expected)
        check(inside(filename, run/'producers'), expected)
    cases = {}
    for key in sorted(CASE_KEYS):
        record = marker['cases'][key]
        path = inside(record['fit_path'], run)
        check(path, record['fit_sha256'])
        fit = read(path)
        scene, condition = key.rsplit('-', 1)
        if (fit['scene_id'] != scene or fit['condition'] != condition or normalized_role(fit['role']) != ROLES[scene]
                or fit['fixture_kwargs']['scene_id'] != scene):
            raise ValueError('scene identity, condition or fixed holdout role changed')
        sigma = fit['fixture_kwargs']['noise_sigma']
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not np.isfinite(sigma) or (sigma != 0 if condition == 'clean' else sigma <= 0):
            raise ValueError('clean/grain condition disagrees with declared fixture')
        if set(fit['source_hashes']) != {str(i) for i in range(49)}:
            raise ValueError('all49 original source identities required')
        required = {stage+'-'+identity for stage in ('baseline', 'current') for identity in ('a', 'b')}
        required |= {stage+'-diagnostics-'+identity for stage in ('baseline', 'current') for identity in ('a', 'b')}
        if not required.issubset(fit['files']):
            raise ValueError('both full drawings and state diagnostics required')
        if set(fit['outside_known']) != {'a', 'b'} or any(type(x) is not bool for x in fit['outside_known'].values()):
            raise ValueError('explicit per-drawing outside-canvas support declarations required')
        for item in fit['files'].values():
            check(inside(item['path'], path.parent), item['sha256'])
        for filename, expected in fit['imported_files'].items():
            check(Path(filename), expected)
        cases[key] = (path, fit)
    checked[str(run/'all-fits-frozen.json')] = sha(run/'all-fits-frozen.json')
    return marker, cases, checked


def load_arrays(path, fit):
    drawings, states = {}, {}
    for stage in ('baseline', 'current'):
        drawings[stage], states[stage] = {}, {}
        for identity in ('a', 'b'):
            with np.load(path.parent/fit['files'][stage+'-'+identity]['path'], allow_pickle=False) as archive:
                drawings[stage][identity] = {key: archive[key] for key in FIELDS}
            with np.load(path.parent/fit['files'][stage+'-diagnostics-'+identity]['path'], allow_pickle=False) as archive:
                states[stage][identity] = archive['state']
    return drawings, states


def geometry(index, matrices, identities):
    sample = Fraction(index*24, 60)
    source_id = sample.numerator//sample.denominator
    fraction = float(sample-source_id)
    first, second = matrices[source_id][:2, 2], matrices[min(48, source_id+1)][:2, 2]
    return source_id, identities[source_id], np.rint((1-fraction)*first+fraction*second).astype(int)


def compose(drawing, translation, background, front_p, front_a, outside_known):
    result, known = composite(drawing, translation, background, front_p, front_a)
    if not outside_known:
        extent = screen_field(np.ones(drawing['alpha'].shape, bool), translation, known.shape, default=False)
        known &= extent | (front_a == 1)
    return result, known


def screen_field(local, translation, shape, default=0):
    h, w = local.shape
    H, W = shape
    dx, dy = map(int, translation)
    x0, x1, y0, y1 = max(0, -dx), min(w, W-dx), max(0, -dy), min(h, H-dy)
    result = np.full(shape, default, dtype=local.dtype)
    if x0 < x1 and y0 < y1:
        result[y0+dy:y1+dy, x0+dx:x1+dx] = local[y0:y1, x0:x1]
    return result


def add_observed_count(count, visible, translation):
    h, w = count.shape
    H, W = visible.shape
    dx, dy = map(int, translation)
    x0, x1, y0, y1 = max(0, -dx), min(w, W-dx), max(0, -dy), min(h, H-dy)
    if x0 < x1 and y0 < y1:
        count[y0:y1, x0:x1] += visible[y0+dy:y1+dy, x0+dx:x1+dx]


def bounded_bad_mask(bad, error, limit=MAX_ERROR_ROWS_PER_FRAME):
    if limit < 1:
        raise ValueError('positive detail-row limit required')
    locations = np.flatnonzero(bad)
    selected = np.zeros(bad.shape, bool)
    if len(locations) > limit:
        # Stable ordering breaks equal-error ties by screen position.
        locations = locations[np.argsort(-error.ravel()[locations], kind='stable')[:limit]]
    selected.ravel()[locations] = True
    return selected


def frame_counts(current_error, previous_error, fit_error, known, truth_alpha, query_error, held_error):
    bad = known & (current_error > 4)
    old_bad = known & (previous_error > 4)
    new = bad & ~old_bad
    query_large = np.abs(query_error).max(-1) > 4
    held_large = np.abs(held_error).max(-1) > 4
    counts = dict(current_bad=int(bad.sum()), baseline_bad=int(old_bad.sum()),
        newly_bad=int(new.sum()), resolved=int((old_bad & ~bad).sum()),
        current_fit_bad=int((known & (fit_error > 4)).sum()), supported=int(known.sum()), unknown=int((~known).sum()),
        unknown_current_over4=int((~known & (current_error > 4)).sum()),
        total_screen_pixels=int(known.size))
    materials, new_materials, regions = {}, {}, {}
    for name, mask in (('transparent', truth_alpha == 0), ('fractional', (truth_alpha > 0) & (truth_alpha < 1)), ('opaque', truth_alpha == 1)):
        materials[name], new_materials[name] = int((bad & mask).sum()), int((new & mask).sum())
        region = known & mask
        regions[name] = dict(supported=int(region.sum()), unknown=int((~known & mask).sum()),
            current_error_sum=float(current_error[region].sum(dtype=np.float64)),
            baseline_error_sum=float(previous_error[region].sum(dtype=np.float64)),
            current_max=float(current_error[region].max()) if region.any() else None)
    mechanisms = dict(query_only=int((bad & query_large & ~held_large).sum()),
        held_residual_only=int((bad & ~query_large & held_large).sum()),
        both_query_and_held=int((bad & query_large & held_large).sum()),
        two_subthreshold_terms=int((bad & ~query_large & ~held_large).sum()))
    return counts, materials, new_materials, regions, mechanisms, bad, new


def audit_case(key, path, fit, output, factory, *, video):
    case = factory(**fit['fixture_kwargs'])
    if normalized_role(case.scene_role) != normalized_role(fit['role']) or list(case.source_ids) != list(range(49)) or case.source_fps != 24:
        raise ValueError('factory changed source clock, identity set or holdout role')
    drawings, states = load_arrays(path, fit)
    summaries = {identity: array_summary(drawings['current'][identity], drawings['baseline'][identity],
        states['current'][identity], states['baseline'][identity], clean=fit['condition'] == 'clean') for identity in ('a', 'b')}
    if any(drawings['current'][i]['alpha'].shape != tuple(case.local_shape) for i in ('a', 'b')):
        raise ValueError('factory and fitted canonical canvas differ')
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    if any(not np.array_equal(m[:2, :2], np.eye(2)) or not np.array_equal(m[2], [0, 0, 1])
           or not np.array_equal(m[:2, 2], np.rint(m[:2, 2])) for m in matrices):
        raise ValueError('this auditor requires exact source integer translations')
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    front_p, front_a = case.truth._occluder
    canonical = {identity: canonical_risks(drawings['current'][identity], drawings['baseline'][identity],
        case.truth.alpha[identity], case.truth.thin_appendage[identity]) for identity in ('a', 'b')}
    for identity in ('a', 'b'):
        canonical[identity]['unknown_canonical_pixels'] = int((~drawings['current'][identity]['supported']).sum())
        delta = drawings['current'][identity]['alpha'] != drawings['baseline'][identity]['alpha']
        canonical[identity]['changed_true_transparent'] = int((delta & (case.truth.alpha[identity] == 0)).sum())
        canonical[identity]['changed_true_opaque'] = int((delta & (case.truth.alpha[identity] == 1)).sum())
        canonical[identity]['changed_true_fractional'] = int((delta & (case.truth.alpha[identity] > 0) & (case.truth.alpha[identity] < 1)).sum())
    output.mkdir(parents=True)
    H, W = case.screen_shape
    totals, materials, new_materials, mechanisms = Counter(), Counter(), Counter(), Counter()
    region_totals = {name: dict(supported=0, unknown=0, current_error_sum=0., baseline_error_sum=0., current_max=None)
                     for name in ('transparent', 'fractional', 'opaque')}
    frames, details, anchors, worst = [], [], [], dict(maximum=None)
    worst_images, previous = None, None
    observed_counts = {identity: np.zeros(case.local_shape, np.int64) for identity in ('a', 'b')}
    with ExitStack() as stack:
        writers = {} if not video else {
            'original': stack.enter_context(CheckedVideo(output/'original-rgb8.mp4', (H, W), rate=24, expected_frames=49)),
            'result': stack.enter_context(CheckedVideo(output/'result-rgb8.mp4', (H, W), rate=60, expected_frames=121)),
            'comparison': stack.enter_context(CheckedVideo(output/'comparison-rgb8.mp4', (H+48, 2*W), rate=60, expected_frames=121)),
        }
        for index in range(121):
            source_id, identity, position = geometry(index, matrices, identities)
            active = {stage: drawings[stage][identity] for stage in drawings}
            if previous != source_id:
                previous = source_id
                source = case.source_observation(source_id)
                if _observation_hash(source) != fit['source_hashes'][str(source_id)]:
                    raise ValueError('original source fingerprint mismatch: '+key+'/'+str(source_id))
                add_observed_count(observed_counts[identity], source.unoccluded, matrices[source_id][:2, 2])
                source_fits = {stage: compose(value, matrices[source_id][:2, 2], source.background,
                    front_p, front_a, fit['outside_known'][identity]) for stage, value in active.items()}
                if not np.array_equal(source_fits['current'][1], source_fits['baseline'][1]):
                    raise ValueError('source support changed')
                residuals = {stage: source.image.astype(float)-value[0] for stage, value in source_fits.items()}
                source_truth = case.truth.render(source.time)
                observed_grain = source.image.astype(float)-source_truth
                for stage in active:
                    restored = np.clip(source_fits[stage][0].astype(float)+residuals[stage], 0, 255).astype(np.float32)
                    if not np.array_equal(restored, source.image):
                        raise ValueError('source-anchor original RGB changed')
                anchors.append(dict(source_id=source_id, drawing_id=identity, source_sha256=_observation_hash(source),
                    original_exact=True, known_pixels=int(source_fits['current'][1].sum()),
                    unknown_pixels=int((~source_fits['current'][1]).sum())))
                if video:
                    writers['original'].write(rgb8(source.image))
            background = case.truth.background_at(index/60)
            query = {stage: compose(value, position, background, front_p, front_a, fit['outside_known'][identity])
                     for stage, value in active.items()}
            if not np.array_equal(query['current'][1], query['baseline'][1]):
                raise ValueError('query support changed')
            known = query['current'][1] & source_fits['current'][1]
            results = {stage: np.clip(value[0].astype(float)+residuals[stage], 0, 255).astype(np.float32) for stage, value in query.items()}
            if index % 5 == 0 and not np.array_equal(results['current'], source.image):
                raise ValueError('coincident60fps source anchor changed')
            clean = case.truth.render(index/60)
            reference = np.clip(clean.astype(float)+observed_grain, 0, 255).astype(np.float32)
            errors = {stage: np.abs(value-reference).max(-1) for stage, value in results.items()}
            fit_error = np.abs(query['current'][0]-clean).max(-1)
            truth_alpha = screen_field(case.truth.alpha[identity], position, (H, W))
            counts, mats, fresh, regions, causes, bad, new = frame_counts(errors['current'], errors['baseline'],
                fit_error, known, truth_alpha, query['current'][0].astype(float)-clean,
                source_truth.astype(float)-source_fits['current'][0])
            totals.update(counts); materials.update(mats); new_materials.update(fresh); mechanisms.update(causes)
            for name, values in regions.items():
                for field, value in values.items():
                    if field == 'current_max':
                        if value is not None:
                            old_max = region_totals[name][field]
                            region_totals[name][field] = value if old_max is None else max(old_max, value)
                    else:
                        region_totals[name][field] += value
            maximum = float(errors['current'][known].max()) if known.any() else None
            frames.append(dict(output_index=index, source_id=source_id, drawing_id=identity,
                current_sha256=array_sha(results['current']), baseline_sha256=array_sha(results['baseline']),
                support_sha256=array_sha(known), current_max=maximum, **counts))
            selected = bounded_bad_mask(bad, errors['current'])
            details.extend(error_rows(index, source_id, identity, selected, new, errors,
                query['current'][0], source_fits['current'][0], clean, source_truth, source.image,
                position, matrices[source_id][:2, 2], active['current'], active['baseline'],
                case.truth.alpha[identity], case.truth.thin_appendage[identity], states['current'][identity]))
            if maximum is not None and (worst['maximum'] is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(known, errors['current'], -1).argmax(), known.shape)
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)],
                    drawing_id=identity, canonical_xy=(np.array([x, y])-position).tolist())
                worst_images = (rgb8(source.image), rgb8(reference), rgb8(results['current']))
            if video:
                shown = rgb8(results['current']); shown[~known] = [25, 25, 255]
                writers['result'].write(shown)
                panel = np.zeros((H+48, 2*W, 3), np.uint8)
                panel[48:, :W], panel[48:, W:] = rgb8(source.image), shown
                for x, label in ((12, key.upper()+': ORIGINAL SOURCE (24fps hold)'),
                                 (W+12, 'CURRENT RESULT (60fps); red = unresolved support')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .65, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4')) for name, row in exports.items()}
    for identity in ('a', 'b'):
        for stage in ('baseline', 'current'):
            if not np.array_equal(observed_counts[identity], drawings[stage][identity]['observation_count']):
                raise ValueError('archived observation counts disagree with original visibility and geometry')
    for name, values in region_totals.items():
        values['current_mean_max_channel_error'] = values['current_error_sum']/values['supported'] if values['supported'] else None
        values['baseline_mean_max_channel_error'] = values['baseline_error_sum']/values['supported'] if values['supported'] else None
    if worst_images is not None:
        for name, image in zip(('original', 'oracle', 'result'), worst_images, strict=True):
            if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
                raise RuntimeError('failed to write worst-frame PNG')
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role=normalized_role(fit['role']),
        fixture_spec=case.spec(), canonical_arrays=summaries, canonical_risks=canonical,
        totals=dict(totals), error_materials=dict(materials), new_error_materials=dict(new_materials),
        error_mechanisms=dict(mechanisms), material_regions=region_totals, worst=worst, frames=frames,
        source_anchors=anchors, all49_original_sources_verified=len(anchors) == 49,
        original_observation_counts_reproduced=True,
        error_rows=details, error_rows_retained=len(details), error_rows_total=totals['current_bad'],
        error_rows_selection='At most eight largest supported errors per output; aggregate counts include every pixel.',
        full_render_supported=totals['unknown'] == 0, exports=exports, previews=previews,
        baseline_shown_in_video=False,
        limitations=['Known background, front occlusion, drawing identity and geometry are supplied controls, not automatically recovered.',
            'Scene holdout means shared algorithm parameters were fixed; each scene uses all49 original observations for inference.',
            'Unknown pixels are not counted as correct; they retain separate coverage/error counts and red video markers.',
            'Oracle/reference artwork is used only after all6fits freeze; the candidate uses original-source residuals, not oracle grain.',
            'Original49@24 and current121@60 include the same final2second source anchor, with different final-frame durations.'])
    write(output/'report.json', report)
    return report


def verify_audit_producers(output, producers):
    checked = {}
    for filename, expected in producers.items():
        path = inside(filename, output/'producers')
        actual = sha(path)
        if actual != expected:
            raise ValueError('archived audit producer changed: '+str(path))
        checked[str(path)] = actual
    return checked


def case_worker(task):
    key, path, fit, output, video = task
    cv2.setNumThreads(2)
    from eval.multiscene_fixture import make_multiscene_case
    return key, audit_case(key, path, fit, output, make_multiscene_case, video=video)


def evaluate_cases(cases, output, *, video, workers):
    if type(workers) is not int or workers not in (1, 2, 3):
        raise ValueError('case workers must be an integer from1 through3')
    tasks = [(key, path, fit, output/key, video) for key, (path, fit) in sorted(cases.items())]
    reports = {}
    def record(result):
        key, row = result
        reports[key] = row
        print(key, row['totals'], row['worst'], flush=True)
    if workers == 1:
        for task in tasks:
            record(case_worker(task))
    else:
        # Spawn avoids inheriting OpenCV/encoder state; each process owns one
        # case output at a time. The parent has already bound all six inputs.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(case_worker, task) for task in tasks]
            try:
                for future in as_completed(futures):
                    record(future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    return {key: reports[key] for key in sorted(reports)}


def run(args):
    if args.out.exists():
        raise ValueError('audit/export requires a fresh output directory')
    workers = getattr(args, 'workers', 1)
    if type(workers) is not int or workers not in (1, 2, 3):
        raise ValueError('case workers must be an integer from1 through3')
    marker, cases, checked = verify_suite(args.run)
    args.out.mkdir(parents=True)
    # The native driver binds all repository Python producers, including this
    # auditor and factory; copy that complete set before any fixture evaluation.
    for filename in marker['producers']:
        destination = args.out/'producers'/filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/filename, destination)
    audit_copies = verify_audit_producers(args.out, marker['producers'])
    write(args.out/'audit-inputs-frozen.json', dict(candidate=str(args.run.resolve()),
        suite_freeze_sha256=sha(args.run/'all-fits-frozen.json'), files=checked, producers=marker['producers'],
        audit_producer_copies=audit_copies, case_workers=workers,
        all_six_fits_bound_before_oracle=True, fixed_roles=ROLES, video_requested=args.video,
        maximum_error_rows_per_frame=MAX_ERROR_ROWS_PER_FRAME, error_threshold=4))
    reports = evaluate_cases(cases, args.out, video=args.video, workers=workers)
    # A changed source/model/factory invalidates the complete audit.
    _, _, final_checked = verify_suite(args.run)
    if checked != final_checked:
        raise ValueError('suite bindings changed during evaluation')
    if audit_copies != verify_audit_producers(args.out, marker['producers']):
        raise ValueError('archived audit producer bindings changed during evaluation')
    write(args.out/'report.json', dict(status='complete', producer_sha256=sha(__file__),
        audit_inputs_sha256=sha(args.out/'audit-inputs-frozen.json'), suite_freeze_sha256=sha(args.run/'all-fits-frozen.json'),
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(args.out/key/'report.json'),
            scene_id=row['scene_id'], condition=row['condition'], role=row['role'], totals=row['totals'],
            worst=row['worst'], canonical_risks=row['canonical_risks'], full_render_supported=row['full_render_supported']) for key, row in reports.items()},
        interpretation='Per-scene results only; no pooled overall PASS or holdout-dependent parameter selection.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args)
