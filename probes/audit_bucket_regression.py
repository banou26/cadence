"""Full native audit for the frozen repeated-clean-context candidate.

Reuse the standing renderer, source hashes, query clock, error/support gates and
video tools. The only candidate rule fills unresolved output with exact clean
query context, using the clean original as the exact full held composite.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import multiprocessing
from pathlib import Path
import time

import cv2
import numpy as np

from cadence.contextual_buckets import ContextualBucketEvidence
from cadence.contextual_composite import overlay_contextual_composite
from probes.audit_regression import (REGRESSION_POLICY, load_context, replay_context_sources,
    pair_counts, combined_regression_status, restore_frame, verify_reference)
from probes.audit_v15_scenes import compose, geometry, inside, load_arrays
from probes.audit_occupancy_graph import rgb8, array_sha
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json, validate_pack
from probes.run_bucket_regression import (POLICY, NEW_PRODUCERS, _frozen_suite,
    case_contract, verify_files, verify_producers)
from probes.v15_scene_pipeline import SceneStream, observation_hash


def apply_exact_bucket_fill(original, supported, source_image, bucket, *, clean_confirmed):
    """Fill only unresolved pixels; clean source-as-held makes residual exactly zero.

    ``bucket`` must come from verified same-art unoccluded context evidence.
    This function does not infer that evidence or a clean declaration from RGB.
    """
    if type(clean_confirmed) is not bool:
        raise ValueError('independent boolean clean confirmation required')
    original, supported, source_image = map(np.asarray, (original, supported, source_image))
    if (original.ndim != 3 or original.shape[-1] != 3 or original.dtype != np.float32
            or source_image.shape != original.shape or source_image.dtype != np.float32
            or supported.shape != original.shape[:2] or supported.dtype != bool
            or not np.isfinite(original).all() or not np.isfinite(source_image).all()
            or bucket.image.shape != original.shape or bucket.image.dtype != np.float32
            or bucket.supported.shape != supported.shape or bucket.supported.dtype != bool
            or not np.isfinite(bucket.image).all()
            or np.any((bucket.image < 0) | (bucket.image > 255))):
        raise ValueError('finite float32 source/result/context and same-screen boolean masks required')
    applied = bucket.supported & ~supported if clean_confirmed else np.zeros_like(supported)
    if not applied.any():
        return original, supported, applied
    corrected = restore_frame(bucket.image, source_image, source_image)
    if not np.array_equal(corrected, bucket.image):
        raise ValueError('clean held-original restoration changed exact query context')
    result, known = original.copy(), supported.copy()
    result[applied], known[applied] = corrected[applied], True
    return result, known, applied


def verify_bucket_contract(report, confirmed, provenance):
    """Bind saved evidence settings to the original contract and frozen policy."""
    if (report.get('minimum_views') != POLICY['minimum_views']
            or type(report.get('minimum_views')) is not int
            or report.get('zero_noise_confirmed') is not confirmed
            or report.get('zero_noise_provenance') != provenance):
        raise ValueError('bucket evidence differs from frozen repeat or clean-source contract')


def verify_suite(directory):
    """Bind all twelve source-only candidate archives before any oracle access."""
    marker_path, design_path = directory/'all-fits-frozen.json', directory/'suite-design.json'
    marker, design = read(marker_path), read(design_path)
    validate_pack(marker.get('cases', {}))
    validate_pack(design.get('cases', []))
    if (marker.get('status') != 'complete' or marker.get('policy') != POLICY
            or design.get('policy') != POLICY or marker.get('producers') != design.get('producers')
            or marker.get('all_candidates_fixed_before_any_oracle_scoring') is not True
            or sha(design_path) != marker.get('suite_design_sha256')):
        raise ValueError('complete fixed bucket design and producer binding required')
    base = Path(design['base']).resolve()
    base_marker, base_cases, base_bindings = _frozen_suite(base)
    required_producers = set(base_marker['producers']) | NEW_PRODUCERS
    if not required_producers.issubset(marker['producers']):
        raise ValueError('required original and bucket producers must all be bound')
    if (design['base_files'] != base_bindings or design['corpus_sha256'] != base_marker['corpus_sha256']
            or Path(design['reference']).resolve() != base/'review'):
        raise ValueError('accepted source archive, corpus or reference closure differs')
    verify_files(design['base_files'])
    verify_producers(directory, marker['producers'])
    bindings = dict(design['base_files'])
    bindings.update({str(marker_path): sha(marker_path), str(design_path): sha(design_path)})
    cases = {}
    for key, item in sorted(marker['cases'].items()):
        path = inside(item['fit_path'], directory)
        verify_files({str(path): item['fit_sha256']})
        bindings[str(path)] = item['fit_sha256']
        meta = read(path)
        base_path = Path(meta['base_fit_path']).resolve()
        if (meta.get('key') != key or meta.get('policy') != POLICY
                or meta.get('status') != 'frozen_before_any_target_scoring'
                or meta.get('source_only_observation_facade') is not True
                or meta.get('target_artwork_access_by_fitter') is not False
                or base_path != base_cases[key][0].resolve()
                or str(base_path) not in design['base_files']
                or meta['base_fit_sha256'] != design['base_files'][str(base_path)]):
            raise ValueError('bucket archive differs from its accepted source fit')
        base_fit = read(base_path)
        if (meta['source_hashes'] != base_fit['source_hashes']
                or meta['fixture_kwargs'] != base_fit['fixture_kwargs']
                or set(meta['files']) != {'a', 'b'} or set(meta['reports']) != {'a', 'b'}):
            raise ValueError('bucket identities or original inputs differ')
        confirmed, provenance = case_contract(base_path, base_fit)
        if confirmed != meta['independent_clean_confirmed']:
            raise ValueError('bucket independent clean declaration changed')
        for report in meta['reports'].values():
            verify_bucket_contract(report, confirmed, provenance)
        for value in meta['files'].values():
            target = inside(value['path'], path.parent)
            verify_files({str(target): value['sha256']})
            bindings[str(target)] = value['sha256']
        cases[key] = (path, meta, base_path, base_fit)
    return marker, design, cases, bindings


def audit_case(task):
    key, path, meta, base_path, fit, output, reference, corpus, video = task
    from eval.regression_fixture import make_regression_case, regression_case_spec
    cv2.setNumThreads(2)
    case = make_regression_case(**fit['fixture_kwargs'])
    stream = SceneStream(source_only(case))
    stream.freeze()
    if {str(i): value for i, value in stream.expected.items()} != fit['source_hashes']:
        raise ValueError('source replay differs from accepted fit')
    drawings, _ = load_arrays(base_path, fit)
    contexts = load_context(base_path, fit)
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    replay_context_sources(case, fit, contexts, identities)
    buckets = {}
    for identity in ('a', 'b'):
        with np.load(path.parent/meta['files'][identity]['path'], allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        buckets[identity] = ContextualBucketEvidence.from_arrays(arrays, meta['reports'][identity])
        if not np.array_equal(buckets[identity].candidate_mask, ~drawings['current'][identity]['supported']):
            raise ValueError('bucket candidate mask differs from accepted canonical support')
        if buckets[identity].zero_noise_confirmed != meta['independent_clean_confirmed']:
            raise ValueError('bucket clean provenance differs')
        buckets[identity].verify_sources(stream(identity))
    stream.verify()
    reference_path, prior = reference
    front_p, front_a = case.truth._occluder
    visibility = front_a == 0
    height, width = case.screen_shape
    output.mkdir(parents=True, exist_ok=False)
    (output/'maps').mkdir()
    canonical_files = {}
    for identity in ('a', 'b'):
        target = output/('current-'+identity+'.npz')
        with np.load(base_path.parent/fit['files']['current-diagnostics-'+identity]['path'], allow_pickle=False) as data:
            state = data['state']
        np.savez_compressed(target, **drawings['current'][identity], state=state)
        canonical_files[identity] = dict(path=target.name, sha256=sha(target))

    def predict(stage, identity, position, background, unoccluded):
        image, known = compose(drawings[stage][identity], position, background, front_p, front_a,
                               fit['outside_known'][identity])
        if stage == 'current':
            matrix = np.eye(3)
            matrix[:2, 2] = position
            result = overlay_contextual_composite(image, known, contexts[identity], background,
                                                  matrix, unoccluded=unoccluded)
            return result.image, result.supported
        return image, known

    totals, reference_totals = Counter(), Counter()
    frames, anchors = [], []
    held = None
    total_added = 0
    worst = dict(maximum=None)
    worst_images = None
    with ExitStack() as stack:
        writers = {} if not video else {
            'original': stack.enter_context(CheckedVideo(output/'original-rgb8.mp4', (height, width), rate=24, expected_frames=49)),
            'result': stack.enter_context(CheckedVideo(output/'result-rgb8.mp4', (height, width), rate=60, expected_frames=121)),
            'comparison': stack.enter_context(CheckedVideo(output/'comparison-rgb8.mp4', (height+48, 2*width), rate=60, expected_frames=121)),
        }
        for index in range(121):
            source_id, identity, position = geometry(index, matrices, identities)
            if source_id != held:
                held = source_id
                source = case.source_observation(source_id)
                if observation_hash(source) != fit['source_hashes'][str(source_id)]:
                    raise ValueError('original source changed before render')
                source_fit = {stage: predict(stage, identity, matrices[source_id][:2, 2],
                    source.background, source.unoccluded) for stage in drawings}
                source_truth = case.truth.render(source.time)
                grain = source.image.astype(np.float64)-source_truth
                if meta['independent_clean_confirmed'] and not np.array_equal(source.image, source_truth):
                    raise ValueError('independent clean declaration fails native audit')
                for value in source_fit.values():
                    if not np.array_equal(restore_frame(value[0], value[0], source.image), source.image):
                        raise ValueError('source anchor differs from original')
                anchors.append(dict(source_id=source_id, original_exact=True))
                if video:
                    writers['original'].write(rgb8(source.image))
            background = case.truth.background_at(index/60)
            query = {stage: predict(stage, identity, position, background, visibility) for stage in drawings}
            rendered = {stage: restore_frame(value[0], source_fit[stage][0], source.image)
                        for stage, value in query.items()}
            known = {stage: value[1] & source_fit[stage][1] for stage, value in query.items()}
            prior_row = prior['frames'][index]
            if (prior_row['source_id'] != source_id or prior_row['drawing_id'] != identity
                    or prior_row['query_translation'] != position.tolist()
                    or array_sha(rendered['current']) != prior_row['current_sha256']
                    or array_sha(known['current']) != prior_row['support_sha256']
                    or array_sha(rendered['baseline']) != prior_row['baseline_sha256']
                    or array_sha(known['baseline']) != prior_row['baseline_support_sha256']):
                raise ValueError('accepted native pixel/support replay differs')
            matrix = np.eye(3)
            matrix[:2, 2] = position
            exact = buckets[identity].query(background, matrix, unoccluded=visibility)
            current, supported, applied = apply_exact_bucket_fill(rendered['current'], known['current'],
                source.image, exact, clean_confirmed=meta['independent_clean_confirmed'])
            if (not np.array_equal(current[known['current']], rendered['current'][known['current']])
                    or np.any(known['current'] & ~supported)):
                raise ValueError('accepted supported output changed')
            if fit['condition'] == 'grain' and (not np.array_equal(current, rendered['current'])
                    or not np.array_equal(supported, known['current'])):
                raise ValueError('grain output or support changed')
            if index % 5 == 0 and not np.array_equal(current, source.image):
                raise ValueError('coincident original source anchor changed')
            clean = case.truth.render(index/60)
            oracle = np.clip(clean.astype(np.float64)+grain, 0, 255).astype(np.float32)
            error = np.abs(current-oracle).max(-1)
            baseline_error = np.abs(rendered['baseline']-oracle).max(-1)
            counts = pair_counts(error, baseline_error, supported, known['baseline'])
            with np.load(inside(prior_row['error_map']['path'], reference_path.parent), allow_pickle=False) as archive:
                old_error, old_known = archive['error'], archive['known']
                if not np.array_equal(old_known, known['current']):
                    raise ValueError('accepted support map differs from replay')
                ref = pair_counts(error, old_error, supported, old_known)
            totals.update(counts)
            reference_totals.update(ref)
            total_added += int(applied.sum())
            map_path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=error, known=supported)
            maximum = float(error[supported].max()) if supported.any() else None
            frames.append(dict(output_index=index, source_id=source_id, drawing_id=identity,
                query_translation=position.tolist(), current_sha256=array_sha(current),
                support_sha256=array_sha(supported), baseline_sha256=array_sha(rendered['baseline']),
                baseline_support_sha256=array_sha(known['baseline']), current_max=maximum,
                bucket_added_pixels=int(applied.sum()), bucket_added_bad=int((applied & (error > 4)).sum()),
                error_map=dict(path='maps/'+map_path.name, sha256=sha(map_path)),
                baseline_comparison=counts, reference_comparison=ref))
            if maximum is not None and (worst['maximum'] is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(supported, error, -1).argmax(), supported.shape)
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)], drawing_id=identity)
                worst_images = rgb8(source.image), rgb8(oracle), rgb8(current)
            if video:
                shown = rgb8(current)
                shown[~supported] = [25, 25, 255]
                writers['result'].write(shown)
                panel = np.zeros((height+48, 2*width, 3), np.uint8)
                panel[48:, :width], panel[48:, width:] = rgb8(source.image), shown
                for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'),
                                 (width+12, 'CURRENT (60fps); red = unresolved support')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4'))
                for name, row in exports.items()}
    if worst_images is not None:
        for name, image in zip(('original', 'oracle', 'result'), worst_images, strict=True):
            if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
                raise RuntimeError('failed to write worst-error image')
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression',
        corpus_sha256=corpus, fixture_kwargs=fit['fixture_kwargs'],
        fixture_spec=regression_case_spec(**fit['fixture_kwargs']), source_hashes=fit['source_hashes'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        canonical_files=canonical_files, frames=frames, source_anchors=anchors,
        baseline_comparison=dict(totals), reference_comparison=dict(reference_totals),
        regression_policy=REGRESSION_POLICY, **combined_regression_status(totals, reference_totals),
        full_render_supported=totals['current_unknown'] == 0, worst=worst,
        bucket_added_pixel_occurrences=total_added, accepted_supported_output_exact=True,
        grain_pixels_and_support_unchanged=True, canonical_coefficients_unchanged=True,
        all49_original_sources_verified=len(anchors) == 49,
        all_bucket_fields_reproduced_from_original_sources=True,
        exports=exports, previews=previews, policy=POLICY,
        limitations=['Supplied backgrounds, visibility, artwork identity, geometry and independent clean contract.',
            'Only currently unresolved exact-context clean query composites can gain support.',
            'No grain recovery, RGBA promotion, novel-background extrapolation or pose interpolation.'])
    atomic_json(output/'report.json', report, exclusive=True)
    print(key+': native bucket audit complete; added='+str(total_added), flush=True)
    return key, report


def run(args):
    """Evaluate and export every frozen case against V16 and the fixed baseline."""
    start = time.monotonic()
    directory, output = args.run.resolve(), args.out.resolve()
    if output.exists() or args.workers not in (1, 2, 3):
        raise ValueError('fresh output and one to three workers required')
    marker, design, cases, bindings = verify_suite(directory)
    references, reference_bindings = verify_reference(Path(design['reference']),
        {key: (row[2], row[3]) for key, row in cases.items()}, corpus_sha256=design['corpus_sha256'])
    output.mkdir(parents=True)
    atomic_json(output/'audit-inputs-frozen.json', dict(candidate=str(directory), files=bindings,
        reference_files=reference_bindings, reference=design['reference'], policy=POLICY,
        producers=marker['producers'], regression_policy=REGRESSION_POLICY,
        all_twelve_fits_bound_before_oracle=True, video_requested=args.video), exclusive=True)
    tasks = [(key, *row, output/key, references[key], design['corpus_sha256'], args.video)
             for key, row in sorted(cases.items())]
    reports = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(audit_case, task) for task in tasks]
        for future in as_completed(futures):
            key, report = future.result()
            reports[key] = report
    validate_pack(reports)
    verify_files(bindings)
    verify_files(reference_bindings)
    verify_producers(directory, marker['producers'])
    failed = [key for key, report in sorted(reports.items()) if report['regression_detected']]
    result = dict(status='complete', candidate=str(directory), reference=design['reference'],
        corpus_sha256=design['corpus_sha256'], policy=POLICY, regression_policy=REGRESSION_POLICY,
        audit_inputs_sha256=sha(output/'audit-inputs-frozen.json'),
        elapsed_seconds=time.monotonic()-start, cases_with_regressions=failed,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(output/key/'report.json'),
            baseline_comparison=row['baseline_comparison'], reference_comparison=row['reference_comparison'],
            regression_detected=row['regression_detected'], regression_reasons=row['regression_reasons'],
            complete_within_error_threshold=row['complete_within_error_threshold'],
            full_render_supported=row['full_render_supported'], worst=row['worst'],
            bucket_added_pixel_occurrences=row['bucket_added_pixel_occurrences']) for key, row in sorted(reports.items())})
    atomic_json(output/'report.json', result, exclusive=True)
    if failed:
        raise RuntimeError('complete bucket trial has regression cases: '+', '.join(failed))
    print('All twelve bucket cases pass unchanged regression gates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--video', action='store_true')
    run(parser.parse_args())
