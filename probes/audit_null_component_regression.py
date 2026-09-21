"""Full native trial of an explicit clean transparency component prior.

Replay accepted V21 RGB/support before each new query fill. Grain and previously
supported pixels are protected. The prior is not an identification certificate.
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
from cadence.null_component_overlay import overlay_clean_null_prior
from probes.audit_bucket_regression import apply_exact_bucket_fill
from probes.audit_regression import (REGRESSION_POLICY, load_context, replay_context_sources,
    pair_counts, combined_regression_status, restore_frame, verify_reference)
from probes.audit_v15_scenes import compose, geometry, inside, load_arrays
from probes.audit_occupancy_graph import rgb8, array_sha
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json, validate_pack
from probes.run_bucket_regression import verify_files, verify_producers
from probes.v15_scene_pipeline import SceneStream, observation_hash


def same_bytes(first, second):
    return first.shape == second.shape and first.dtype == second.dtype and first.tobytes() == second.tobytes()


def verify_reference_frame(index, source_id, identity, position, image, known,
                           baseline, baseline_known, row):
    if (row['output_index'] != index or row['source_id'] != source_id
            or row['drawing_id'] != identity or row['query_translation'] != position.tolist()
            or row['current_sha256'] != array_sha(image)
            or row['support_sha256'] != array_sha(known)
            or row['baseline_sha256'] != array_sha(baseline)
            or row['baseline_support_sha256'] != array_sha(baseline_known)):
        raise ValueError('accepted original/artwork/geometry/RGB/support replay differs')


def verify_preservation(current, known, applied, previous, previous_known, *, clean):
    if (not np.array_equal(known, previous_known | applied)
            or np.any(applied & previous_known)
            or not same_bytes(current[~applied], previous[~applied])):
        raise ValueError('accepted output changed outside added support')
    if not clean and (applied.any() or not same_bytes(current, previous)
                      or not same_bytes(known, previous_known)):
        raise ValueError('grain RGB or support changed')


def apply_after_reference(index, source_id, identity, position, image, known,
                          baseline, baseline_known, row, callback, *,
                          accepted_error, reference_path):
    verify_reference_frame(index, source_id, identity, position, image, known,
        baseline, baseline_known, row)
    item = row['error_map']
    path = inside(item['path'], reference_path.parent)
    verify_files({str(path): item['sha256']})
    with np.load(path, allow_pickle=False) as archive:
        if (set(archive.files) != {'error', 'known'}
                or not same_bytes(archive['error'], accepted_error)
                or not same_bytes(archive['known'], known)):
            raise ValueError('accepted full error/support map replay differs')
    return callback()


def verify_case_outputs(output, report, *, video_requested):
    """Rebind every native report/map/canonical/video artifact after all workers."""
    if type(video_requested) is not bool:
        raise ValueError('explicit boolean video request required')
    path = output/'report.json'
    if read(path) != report or report.get('status') != 'complete':
        raise ValueError('completed case report differs from worker result')
    bindings = {str(path): sha(path)}
    if set(report['canonical_files']) != {'a', 'b'} or len(report['frames']) != 121:
        raise ValueError('complete canonical and output-frame registries required')
    for identity, item in report['canonical_files'].items():
        if item['path'] != 'current-'+identity+'.npz':
            raise ValueError('canonical artifact identity differs')
        bindings[str(inside(item['path'], output))] = item['sha256']
    for index, row in enumerate(report['frames']):
        item = row['error_map']
        if row['output_index'] != index or item['path'] != f'maps/{index:05d}.npz':
            raise ValueError('frame-map identity or order differs')
        bindings[str(inside(item['path'], output))] = item['sha256']
    expected = {'original', 'result', 'comparison'} if video_requested else set()
    if set(report.get('exports', {})) != expected or set(report.get('previews', {})) != expected:
        raise ValueError('complete requested video registries required')
    for name in sorted(expected):
        raw, preview = report['exports'][name], report['previews'][name]
        raw_path, preview_path = inside(raw['path'], output), inside(preview['path'], output)
        if (raw_path != output.resolve()/(name+'-rgb8.mp4')
                or preview_path != output.resolve()/(name+'-preview.mp4')
                or Path(preview['source']).resolve() != raw_path
                or preview['source_file_sha256'] != raw['file_sha256']):
            raise ValueError('video role or preview-source binding differs')
        bindings[str(raw_path)], bindings[str(preview_path)] = raw['file_sha256'], preview['file_sha256']
    verify_files(bindings)
    return bindings


def completion_failures(reports):
    """Keep standing regression gates separate from exact clean-prior validity."""
    regressions, nonexact = [], []
    for key, report in sorted(reports.items()):
        if report['regression_detected']:
            regressions.append(key)
        if report['prior_exactness_failed'] is not (report['prior_added_nonzero_error'] != 0):
            raise ValueError('clean-prior exactness status differs from added errors')
        if report['prior_exactness_failed']:
            nonexact.append(key)
    return regressions, nonexact


def replay_buckets(path, meta, drawings, stream):
    buckets = {}
    for identity in ('a', 'b'):
        item = meta['files'][identity]
        target = inside(item['path'], path.parent)
        verify_files({str(target): item['sha256']})
        with np.load(target, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        bucket = ContextualBucketEvidence.from_arrays(arrays, meta['reports'][identity])
        if (not same_bytes(bucket.candidate_mask, ~drawings[identity]['supported'])
                or bucket.zero_noise_confirmed is not meta['independent_clean_confirmed']):
            raise ValueError('accepted bucket canonical or clean contract differs')
        bucket.verify_sources(stream(identity))
        buckets[identity] = bucket
    return buckets


def audit_case(task):
    from eval.regression_fixture import make_regression_case, regression_case_spec
    from probes.run_null_component_regression import POLICY, verify_case_sources
    key, path, meta, bucket_path, bucket_meta, base_path, fit, output, reference, corpus, video = task
    cv2.setNumThreads(2)
    case = make_regression_case(**fit['fixture_kwargs'])
    if list(case.source_ids) != list(range(49)) or case.source_fps != 24:
        raise ValueError('fixed original source clock differs')
    clean_confirmed = bucket_meta['independent_clean_confirmed']
    if clean_confirmed is not (fit['condition'] == 'clean'):
        raise ValueError('independent clean contract differs from fixed condition')
    facade = source_only(case)
    proposals, source_replay = verify_case_sources(path, meta, base_path, fit, facade)
    drawings, states = load_arrays(base_path, fit)
    contexts = load_context(base_path, fit)
    stream = SceneStream(facade)
    stream.freeze()
    if {str(i): value for i, value in stream.expected.items()} != fit['source_hashes']:
        raise ValueError('original source fingerprint replay differs')
    buckets = replay_buckets(bucket_path, bucket_meta, drawings['current'], stream)
    stream.verify()
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    replay_context_sources(facade, fit, contexts, identities)
    # No query truth is accessed until every source-derived prior is replayed.
    front_p, front_a = case.truth._occluder
    visibility = front_a == 0
    height, width = case.screen_shape
    reference_path, prior = reference
    output.mkdir(parents=True, exist_ok=False)
    (output/'maps').mkdir()
    canonical_files = {}
    for identity in ('a', 'b'):
        target = output/('current-'+identity+'.npz')
        np.savez_compressed(target, **drawings['current'][identity], state=states['current'][identity])
        canonical_files[identity] = dict(path=target.name, sha256=sha(target))

    def predict(stage, identity, position, background, unoccluded):
        image, known = compose(drawings[stage][identity], position, background, front_p, front_a,
            fit['outside_known'][identity])
        if stage == 'current':
            matrix = np.eye(3); matrix[:2, 2] = position
            result = overlay_contextual_composite(image, known, contexts[identity], background,
                matrix, unoccluded=unoccluded)
            return result.image, result.supported
        return image, known

    totals, reference_totals = Counter(), Counter()
    frames, anchors = [], []
    held, total_added, total_nonzero = None, 0, 0
    added_maximum, worst, worst_images = None, dict(maximum=None), None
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
                    raise ValueError('original source changed before rendering')
                source_fit = {stage: predict(stage, identity, matrices[source_id][:2, 2],
                    source.background, source.unoccluded) for stage in drawings}
                source_truth = case.truth.render(source.time)
                grain = source.image.astype(np.float64)-source_truth
                if clean_confirmed and not same_bytes(source.image, source_truth):
                    raise ValueError('clean declaration fails native original audit')
                for image, _ in source_fit.values():
                    if not same_bytes(restore_frame(image, image, source.image), source.image):
                        raise ValueError('original restoration anchor differs')
                anchors.append(dict(source_id=source_id, original_exact=True))
                if video:
                    writers['original'].write(rgb8(source.image))
            background = case.truth.background_at(index/60)
            query = {stage: predict(stage, identity, position, background, visibility) for stage in drawings}
            rendered = {stage: restore_frame(value[0], source_fit[stage][0], source.image)
                for stage, value in query.items()}
            known = {stage: value[1] & source_fit[stage][1] for stage, value in query.items()}
            matrix = np.eye(3); matrix[:2, 2] = position
            exact = buckets[identity].query(background, matrix, unoccluded=visibility)
            accepted, accepted_known, _ = apply_exact_bucket_fill(rendered['current'], known['current'],
                source.image, exact, clean_confirmed=clean_confirmed)
            clean = case.truth.render(index/60)
            oracle = np.clip(clean.astype(np.float64)+grain, 0, 255).astype(np.float32)
            accepted_error = np.abs(accepted-oracle).max(-1)
            result = apply_after_reference(index, source_id, identity, position, accepted, accepted_known,
                rendered['baseline'], known['baseline'], prior['frames'][index],
                lambda: overlay_clean_null_prior(accepted, accepted_known, proposals[identity], background,
                    matrix, unoccluded=visibility, clean_confirmed=clean_confirmed, shape_prior_enabled=True),
                accepted_error=accepted_error, reference_path=reference_path)
            current, supported, applied = result.image, result.supported, result.applied
            verify_preservation(current, supported, applied, accepted, accepted_known, clean=clean_confirmed)
            if index % 5 == 0 and not same_bytes(current, source.image):
                raise ValueError('coincident original source RGB changed')
            error = np.abs(current-oracle).max(-1)
            baseline_error = np.abs(rendered['baseline']-oracle).max(-1)
            counts = pair_counts(error, baseline_error, supported, known['baseline'])
            ref = pair_counts(error, accepted_error, supported, accepted_known)
            totals.update(counts); reference_totals.update(ref)
            added, nonzero = int(applied.sum()), int((applied & (error != 0)).sum())
            total_added += added; total_nonzero += nonzero
            added_max = float(error[applied].max()) if added else None
            if added_max is not None:
                added_maximum = max(added_maximum or 0., added_max)
            map_path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=error, known=supported)
            maximum = float(error[supported].max()) if supported.any() else None
            frames.append(dict(output_index=index, source_id=source_id, drawing_id=identity,
                query_translation=position.tolist(), current_sha256=array_sha(current),
                support_sha256=array_sha(supported), baseline_sha256=array_sha(rendered['baseline']),
                baseline_support_sha256=array_sha(known['baseline']), current_max=maximum,
                prior_added_pixels=added, prior_added_bad=int((applied & (error > 4)).sum()),
                prior_added_nonzero=nonzero, prior_added_max_error=added_max,
                accepted_sha256=array_sha(accepted), accepted_support_sha256=array_sha(accepted_known),
                error_map=dict(path='maps/'+map_path.name, sha256=sha(map_path)),
                baseline_comparison=counts, reference_comparison=ref))
            if maximum is not None and (worst['maximum'] is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(supported, error, -1).argmax(), supported.shape)
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)], drawing_id=identity)
                worst_images = rgb8(source.image), rgb8(oracle), rgb8(current)
            if video:
                shown = rgb8(current); shown[~supported] = [25, 25, 255]
                writers['result'].write(shown)
                panel = np.zeros((height+48, 2*width, 3), np.uint8)
                panel[48:, :width], panel[48:, width:] = rgb8(source.image), shown
                for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'),
                    (width+12, 'CURRENT (60fps); conditional shape prior; red = unresolved')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4'))
        for name, row in exports.items()}
    for name, image in zip(('original', 'oracle', 'result'), worst_images or (), strict=False):
        if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
            raise RuntimeError('failed to save worst supported image')
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression',
        corpus_sha256=corpus, fixture_kwargs=fit['fixture_kwargs'],
        fixture_spec=regression_case_spec(**fit['fixture_kwargs']), source_hashes=fit['source_hashes'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        canonical_files=canonical_files, frames=frames, source_anchors=anchors,
        baseline_comparison=dict(totals), reference_comparison=dict(reference_totals),
        regression_policy=REGRESSION_POLICY, **combined_regression_status(totals, reference_totals),
        full_render_supported=totals['current_unknown'] == 0, worst=worst,
        prior_added_pixel_occurrences=total_added, prior_added_nonzero_error=total_nonzero,
        prior_exactness_failed=total_nonzero != 0,
        prior_added_max_error=added_maximum, accepted_supported_output_exact=True,
        grain_pixels_and_support_unchanged=True, canonical_coefficients_unchanged=True,
        all49_original_sources_verified=len(anchors) == 49, source_replay=source_replay,
        exports=exports, previews=previews, policy=POLICY, prior_not_proven_transparency=True,
        limitations=['Supplied background, visibility, artwork identity, integer transforms and clean declaration.',
            'Shape continuity is an extra assumption and fails on source-equivalent opaque camouflage.',
            'No noisy output changes; grain and accepted supported pixels remain exact.',
            'Passing the regression pack would not prove general anime correctness.'])
    atomic_json(output/'report.json', report, exclusive=True)
    print(key+': native clean-prior audit complete; added='+str(total_added), flush=True)
    return key, report


def run(args):
    from probes.run_null_component_regression import POLICY, verify_suite
    start = time.monotonic()
    directory, output = args.run.resolve(), args.out.resolve()
    if (output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3)
            or type(args.video) is not bool):
        raise ValueError('fresh output, one to three workers and boolean video request required')
    marker, design, cases, bindings = verify_suite(directory)
    references, reference_bindings = verify_reference(Path(design['reference']),
        {key: (row[4], row[5]) for key, row in cases.items()}, corpus_sha256=design['corpus_sha256'])
    output.mkdir(parents=True)
    atomic_json(output/'audit-inputs-frozen.json', dict(candidate=str(directory), files=bindings,
        reference_files=reference_bindings, reference=design['reference'], policy=POLICY,
        producers=marker['producers'], regression_policy=REGRESSION_POLICY,
        all_twelve_fits_bound_before_oracle=True, video_requested=args.video), exclusive=True)
    audit_inputs_sha = sha(output/'audit-inputs-frozen.json')
    tasks = [(key, *row, output/key, references[key], design['corpus_sha256'], args.video)
        for key, row in sorted(cases.items())]
    reports = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(audit_case, task) for task in tasks]):
            key, report = future.result()
            reports[key] = report
    validate_pack(reports)
    verify_files(bindings); verify_files(reference_bindings)
    verify_producers(directory, marker['producers'])
    verify_files({str(output/'audit-inputs-frozen.json'): audit_inputs_sha})
    output_bindings = {}
    for key, report in reports.items():
        output_bindings.update(verify_case_outputs(output/key, report, video_requested=args.video))
    failed, nonexact = completion_failures(reports)
    fields = ('baseline_comparison', 'reference_comparison', 'regression_detected', 'regression_reasons',
        'complete_within_error_threshold', 'full_render_supported', 'worst', 'prior_added_pixel_occurrences',
        'prior_added_nonzero_error', 'prior_added_max_error', 'prior_exactness_failed')
    result = dict(status='complete', candidate=str(directory), reference=design['reference'],
        corpus_sha256=design['corpus_sha256'], policy=POLICY, regression_policy=REGRESSION_POLICY,
        audit_inputs_sha256=audit_inputs_sha, elapsed_seconds=time.monotonic()-start,
        verified_output_bindings=output_bindings,
        cases_with_regressions=failed, prior_not_proven_transparency=True,
        cases_with_nonexact_prior_additions=nonexact,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(output/key/'report.json'),
            **{name: report[name] for name in fields}) for key, report in sorted(reports.items())})
    atomic_json(output/'report.json', result, exclusive=True)
    if failed or nonexact:
        raise RuntimeError('complete clean-prior trial failed; regressions: '+', '.join(failed)
            +'; nonexact prior additions: '+', '.join(nonexact))
    print('All twelve cases pass unchanged regression gates and exact clean-prior additions', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--video', action='store_true')
    run(parser.parse_args())
