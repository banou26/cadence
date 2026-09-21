"""Frozen scalar-segment native trial against V16 and the permanent baseline.

Original source packets, quadratic, solve and stored endpoint mixing are
replayed before truth access. Historical incoming state labels are preserved
for provenance only; they are not inferred final candidate opacity labels.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import multiprocessing
from pathlib import Path
import sys
import time

import cv2
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadence.contextual_composite import overlay_contextual_composite
from cadence.contextual_buckets import ContextualBucketEvidence
from cadence.inverse_drawing import CompositeObservation
from probes.audit_bucket_regression import apply_exact_bucket_fill
from probes.audit_regression import (REGRESSION_POLICY, load_context, replay_context_sources,
    pair_counts, combined_regression_status, regression_status, restore_frame, verify_reference)
from probes.audit_v11_complexity import FIELDS
from probes.audit_v15_scenes import compose, geometry, inside, load_arrays, add_observed_count
from probes.audit_occupancy_graph import rgb8, array_sha
from probes.fit_segment_packets import compile_packet, blend_segment_coefficients
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json, validate_pack
from probes.segment_source_packets import extract_segment_sources
from probes.v15_scene_pipeline import observation_hash


STATE_ROLE = 'historical_v16_prior_labels_not_final_candidate_opacity_states'
UNCHANGED_FIELDS = ('supported', 'observation_count', 'information_ratio')


def same_bytes(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def load_bound_arrays(parent, record):
    path = inside(record['path'], parent)
    if sha(path) != record['sha256']:
        raise ValueError('segment numerical archive hash differs')
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def load_bound_json(parent, record):
    path = inside(record['path'], parent)
    if sha(path) != record['sha256']:
        raise ValueError('segment JSON evidence hash differs')
    return read(path)


def require_array_replay(actual, expected, label):
    if set(actual) != set(expected) or any(not same_bytes(actual[name], expected[name]) for name in expected):
        raise ValueError(label+' differs from exact source replay')


def validate_candidate(candidate, base, *, clean):
    if type(clean) is not bool or set(candidate) != {'a', 'b'} or set(base) != {'a', 'b'}:
        raise ValueError('both candidate drawings and explicit clean identity required')
    for identity in ('a', 'b'):
        current, incoming = candidate[identity], base[identity]
        if set(current) != set(FIELDS):
            raise ValueError('candidate must contain exactly the five canonical fields')
        for name in FIELDS:
            value, old = np.asarray(current[name]), np.asarray(incoming[name])
            if value.shape != old.shape or value.dtype != old.dtype or not np.isfinite(value).all():
                raise ValueError('candidate canonical schema differs from V16')
        for name in UNCHANGED_FIELDS:
            if not same_bytes(current[name], incoming[name]):
                raise ValueError('candidate support, count or information changed')
        for name, maximum in (('premultiplied', 255), ('alpha', 1)):
            value = current[name]
            if value.dtype != np.float32 or np.any(value < 0) or np.any(value > maximum):
                raise ValueError('candidate requires bounded stored float32 coefficients')
            if clean and not same_bytes(value, incoming[name]):
                raise ValueError('clean canonical coefficients changed')


def verify_case_sources(path, meta, base_path, fit, facade):
    """Rebuild frozen numerical evidence from a facade with no query/truth API."""
    from probes.run_segment_regression import (load_inputs, read_case_noise, POLICY,
        SOURCE_SETTINGS, COMPILER_SETTINGS, SOLVE_SETTINGS)
    if (meta.get('status') != 'frozen_before_any_target_scoring' or meta.get('policy') != POLICY
            or meta.get('source_settings') != SOURCE_SETTINGS
            or tuple(meta['local_shape']) != tuple(facade.local_shape)
            or tuple(meta['screen_shape']) != tuple(facade.screen_shape)
            or sha(base_path) != meta['base_fit_sha256'] or meta['source_hashes'] != fit['source_hashes']
            or meta['fixture_kwargs'] != fit['fixture_kwargs'] or meta['outside_known'] != fit['outside_known']):
        raise ValueError('segment source fit or original contracts differ')
    proposal_path = Path(meta['proposal_fit_path']).resolve()
    if sha(proposal_path) != meta['proposal_fit_sha256']:
        raise ValueError('frozen proposal fit changed')
    base, proposal, selected, _ = load_inputs(base_path, fit, proposal_path, read(proposal_path))
    for identity in ('a', 'b'):
        require_array_replay(load_bound_arrays(path.parent, meta['evidence']['selected-'+identity]),
            {'selected': selected[identity]}, 'source-selected canonical mask')
    packet = extract_segment_sources(facade, expected_hashes=fit['source_hashes'], base=base,
        proposal=proposal, selected=selected, outside_known=fit['outside_known'], **meta['source_settings'])
    require_array_replay(load_bound_arrays(path.parent, meta['evidence']['source-packet']),
        packet['arrays'], 'complete original-source packet')
    packet_report = load_bound_json(path.parent, meta['evidence']['source-packet-report'])
    expected_packet_report = dict(variable_keys=[list(key) for key in packet['variable_keys']],
        drawing_ids=list(packet['drawing_ids']), report=packet['report'])
    if packet_report != expected_packet_report or meta['packet_report'] != packet['report']:
        raise ValueError('packet source identity or complete-row provenance differs')
    solve = load_bound_json(path.parent, meta['evidence']['solve'])
    if solve.get('compiler_settings') != COMPILER_SETTINGS or solve.get('solver_settings') != SOLVE_SETTINGS:
        raise ValueError('source solver/assembly settings differ from frozen policy')
    quadratic = compile_packet(packet, read_case_noise(meta['noise_model']), **solve['compiler_settings'])
    matrix = quadratic.matrix
    expected_quadratic = dict(data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
        shape=np.asarray(matrix.shape, np.int64), linear=quadratic.linear,
        constant=np.asarray(quadratic.constant, np.float64))
    require_array_replay(load_bound_arrays(path.parent, meta['evidence']['quadratic']),
        expected_quadratic, 'compiled absolute source quadratic')
    result = quadratic.solve(**solve['solver_settings'])
    require_array_replay(load_bound_arrays(path.parent, meta['evidence']['weights']),
        {'weights': result['point']}, 'frozen segment weights')
    expected_solve = {key: value for key, value in result.items() if key != 'point'}
    if meta.get('solve_summary') != expected_solve:
        raise ValueError('candidate solve summary differs from source replay')
    expected_solve.update(compile_report=quadratic.report, solver_settings=solve['solver_settings'],
        compiler_settings=solve['compiler_settings'])
    if solve != expected_solve:
        raise ValueError('source solver summary differs from deterministic replay')
    if result['status'] not in ('no_variables', 'numerical_gap'):
        raise ValueError('unresolved source solve cannot become a native candidate')
    expected = blend_segment_coefficients(base, proposal, packet['variable_keys'], result['point'])
    candidate = {identity: load_bound_arrays(path.parent, meta['files'][identity]) for identity in ('a', 'b')}
    validate_candidate(candidate, base, clean=fit['condition'] == 'clean')
    for identity in candidate:
        require_array_replay(candidate[identity], expected[identity], 'stored candidate endpoint/interior mixture')
    summary = dict(original_sources_replayed_twice=len(facade.source_ids),
        source_packet_exact=True, quadratic_exact=True, solver_weights_exact=True,
        candidate_storage_exact=True, selected_variables=len(result['point']),
        zero_weights=int((result['point'] == 0).sum()), unit_weights=int((result['point'] == 1).sum()),
        interior_weights=int(((result['point'] > 0) & (result['point'] < 1)).sum()),
        numerical_gap=result['numerical_gap'], query_truth_exposed_to_replayer=False,
        numerical_or_native_error_certificate=False)
    return candidate, summary


def verify_frame_replay(index, source_id, identity, position, rendered, known, row):
    """Verify both old outputs before any candidate query composition is invoked."""
    if (row.get('output_index') != index or row.get('source_id') != source_id
            or row.get('drawing_id') != identity or row.get('query_translation') != position.tolist()
            or row.get('current_sha256') != array_sha(rendered['v16'])
            or row.get('support_sha256') != array_sha(known['v16'])
            or row.get('baseline_sha256') != array_sha(rendered['baseline'])
            or row.get('baseline_support_sha256') != array_sha(known['baseline'])):
        raise ValueError('V16/permanent baseline native image, support or clock replay differs')


def after_verified_replay(index, source_id, identity, position, rendered, known, row, compose_candidate):
    verify_frame_replay(index, source_id, identity, position, rendered, known, row)
    return compose_candidate()


def replay_accepted_buckets(accepted, base_path, fit, base, facade):
    """Reproduce the accepted V21 evidence without exposing it to the fitter."""
    path, meta = accepted
    if (Path(meta['base_fit_path']).resolve() != base_path.resolve()
            or meta['base_fit_sha256'] != sha(base_path)
            or meta['source_hashes'] != fit['source_hashes'] or meta['fixture_kwargs'] != fit['fixture_kwargs']
            or meta['independent_clean_confirmed'] is not (fit['condition'] == 'clean')):
        raise ValueError('accepted clean-context source/base identity differs')
    buckets, summaries = {}, {}
    for identity in ('a', 'b'):
        bucket = ContextualBucketEvidence.from_arrays(
            load_bound_arrays(path.parent, meta['files'][identity]), meta['reports'][identity])
        if (not same_bytes(bucket.candidate_mask, ~base[identity]['supported'])
                or bucket.zero_noise_confirmed != meta['independent_clean_confirmed']):
            raise ValueError('accepted bucket support or clean contract differs')

        def originals():
            for source_id in facade.source_ids:
                if facade.drawing_id_at_source(source_id) == identity:
                    source = facade.source_observation(source_id)
                    if not isinstance(source, CompositeObservation):
                        source = CompositeObservation(**vars(source))
                    if observation_hash(source) != fit['source_hashes'][str(source_id)]:
                        raise ValueError('accepted bucket original source changed')
                    yield source

        bucket.verify_sources(originals())
        buckets[identity] = bucket
        summaries[identity] = dict(original_source_fields_reproduced=True,
            zero_noise_confirmed=bucket.zero_noise_confirmed)
    return buckets, summaries


def inherit_clean_reference(current, supported, v16, v16_supported, source_image, bucket, reference_row):
    """Apply only accepted V21 clean-context recovery and require exact inheritance."""
    if not same_bytes(current, v16) or not same_bytes(supported, v16_supported):
        raise ValueError('clean segment rendering changed before accepted context inheritance')
    current, supported, applied = apply_exact_bucket_fill(current, supported, source_image, bucket,
        clean_confirmed=True)
    if (array_sha(current) != reference_row['current_sha256']
            or array_sha(supported) != reference_row['support_sha256']):
        raise ValueError('accepted V21 clean pixels or support were not inherited exactly')
    return current, supported, applied


def segment_regression_status(baseline, v16, reference):
    result = combined_regression_status(baseline, reference)
    status = regression_status(v16)
    result['v16_status'] = status
    result['regression_reasons'] += ['v16:'+reason for reason in status['regression_reasons']]
    result['regression_detected'] = bool(result['regression_reasons'])
    return result


def _reference_error(reference, index, *, expected_error=None, expected_known=None):
    path, report = reference
    row = report['frames'][index]
    arrays = load_bound_arrays(path.parent, row['error_map'])
    if set(arrays) != {'error', 'known'}:
        raise ValueError('reference error map fields differ')
    if expected_error is not None and not same_bytes(arrays['error'], expected_error):
        raise ValueError('V16 oracle error map differs from independent native replay')
    if expected_known is not None and not same_bytes(arrays['known'], expected_known):
        raise ValueError('V16 native support map differs from independent replay')
    return arrays['error'], arrays['known']


def verify_video_bindings(directory, report, *, video_requested):
    expected = {'original', 'result', 'comparison'} if video_requested else set()
    if set(report.get('exports', {})) != expected or set(report.get('previews', {})) != expected:
        raise ValueError('completed video registry differs from requested deliverables')
    for name in sorted(expected):
        export, preview = report['exports'][name], report['previews'][name]
        raw_path = inside(export['path'], directory)
        preview_path = inside(preview['path'], directory)
        if (sha(raw_path) != export['file_sha256'] or sha(preview_path) != preview['file_sha256']
                or Path(preview['source']).resolve() != raw_path.resolve()
                or preview['source_file_sha256'] != export['file_sha256']):
            raise ValueError('completed video or compatibility-copy source binding changed')


def audit_case(task):
    key, path, meta, base_path, fit, output, v16_reference, reference, corpus, video, accepted_bucket = task
    from eval.regression_fixture import make_regression_case, regression_case_spec
    cv2.setNumThreads(2)
    case = make_regression_case(**fit['fixture_kwargs'])
    if list(case.source_ids) != list(range(49)) or case.source_fps != 24:
        raise ValueError('original fixture clock changed')
    incoming, states = load_arrays(base_path, fit)
    contexts = load_context(base_path, fit)
    candidate, source_replay = verify_case_sources(path, meta, base_path, fit, source_only(case))
    buckets, bucket_replay = replay_accepted_buckets(accepted_bucket, base_path, fit,
        incoming['current'], source_only(case))
    drawings = dict(baseline=incoming['baseline'], v16=incoming['current'], current=candidate)
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    if any(not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2])) for matrix in matrices):
        raise ValueError('native segment audit requires integer original translations')
    if any(drawings[stage][identity]['alpha'].shape != tuple(case.local_shape)
            for stage in drawings for identity in ('a', 'b')):
        raise ValueError('canonical drawing canvas differs from fixture')
    for identity in ('a', 'b'):
        ids = [i for i in range(49) if identities[i] == identity]
        context = contexts[identity]
        if (context.drawing_id != identity or list(context.source_ids) != ids
                or list(context.source_fingerprints) != [fit['source_hashes'][str(i)] for i in ids]
                or (fit['condition'] == 'grain' and context.zero_noise_confirmed)):
            raise ValueError('accepted contextual evidence identity or clean contract differs')
    replay_context_sources(source_only(case), fit, contexts, identities)
    for index in range(121):
        source_id, identity, position = geometry(index, matrices, identities)
        for _, prior in (v16_reference, reference):
            row = prior['frames'][index]
            if (row['source_id'] != source_id or row['drawing_id'] != identity
                    or row['query_translation'] != position.tolist()):
                raise ValueError('frozen reference original/artwork clock differs')
    # Oracle access begins only after the source-only evidence and storage replay.
    front_p, front_a = case.truth._occluder
    visibility = front_a == 0
    height, width = case.screen_shape
    output.mkdir(parents=True, exist_ok=False)
    (output/'maps').mkdir()
    canonical_files = {}
    for identity in ('a', 'b'):
        target = output/('current-'+identity+'.npz')
        np.savez_compressed(target, **candidate[identity], state=states['current'][identity])
        canonical_files[identity] = dict(path=target.name, sha256=sha(target), state_role=STATE_ROLE)

    def predict(stage, identity, position, background, unoccluded):
        image, known = compose(drawings[stage][identity], position, background, front_p, front_a,
            fit['outside_known'][identity])
        if stage != 'baseline':
            matrix = np.eye(3); matrix[:2, 2] = position
            result = overlay_contextual_composite(image, known, contexts[identity], background,
                matrix, unoccluded=unoccluded)
            return result.image, result.supported
        return image, known

    totals, v16_totals, reference_totals = Counter(), Counter(), Counter()
    source_counts = {identity: np.zeros(case.local_shape, np.int64) for identity in ('a', 'b')}
    frames, anchors = [], []
    held = None
    candidate_source = None
    changed_occurrences = 0
    inherited_occurrences = 0
    worst, worst_images = dict(maximum=None), None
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
                    raise ValueError('original source changed before native render')
                add_observed_count(source_counts[identity], source.unoccluded, matrices[source_id][:2, 2])
                source_fit = {stage: predict(stage, identity, matrices[source_id][:2, 2],
                    source.background, source.unoccluded) for stage in ('baseline', 'v16')}
                candidate_source = None
                source_truth = case.truth.render(source.time)
                grain = source.image.astype(np.float64)-source_truth
                if video:
                    writers['original'].write(rgb8(source.image))
            background = case.truth.background_at(index/60)
            query = {stage: predict(stage, identity, position, background, visibility)
                for stage in ('baseline', 'v16')}
            rendered = {stage: restore_frame(value[0], source_fit[stage][0], source.image)
                for stage, value in query.items()}
            known = {stage: value[1] & source_fit[stage][1] for stage, value in query.items()}

            def compose_candidate():
                nonlocal candidate_source
                if candidate_source is None:
                    candidate_source = predict('current', identity, matrices[source_id][:2, 2],
                        source.background, source.unoccluded)
                    for value in (*source_fit.values(), candidate_source):
                        if not same_bytes(restore_frame(value[0], value[0], source.image), source.image):
                            raise ValueError('original source anchor differs')
                    anchors.append(dict(source_id=source_id, drawing_id=identity, original_exact=True))
                current_query = predict('current', identity, position, background, visibility)
                return (restore_frame(current_query[0], candidate_source[0], source.image),
                    current_query[1] & candidate_source[1])

            current, supported = after_verified_replay(index, source_id, identity, position,
                rendered, known, v16_reference[1]['frames'][index], compose_candidate)
            if not same_bytes(supported, known['v16']):
                raise ValueError('candidate native support changed despite frozen support/context')
            inherited = np.zeros_like(supported)
            if fit['condition'] == 'clean':
                if not same_bytes(source.image, source_truth):
                    raise ValueError('accepted independent clean-source declaration differs from originals')
                matrix = np.eye(3); matrix[:2, 2] = position
                exact = buckets[identity].query(background, matrix, unoccluded=visibility)
                current, supported, inherited = inherit_clean_reference(current, supported,
                    rendered['v16'], known['v16'], source.image, exact, reference[1]['frames'][index])
            else:
                verify_frame_replay(index, source_id, identity, position, rendered, known,
                    reference[1]['frames'][index])
            inherited_occurrences += int(inherited.sum())
            if index % 5 == 0 and any(not same_bytes(value, source.image)
                    for value in (*rendered.values(), current)):
                raise ValueError('coincident original source anchor changed')
            clean = case.truth.render(index/60)
            oracle = np.clip(clean.astype(np.float64)+grain, 0, 255).astype(np.float32)
            error = np.abs(current-oracle).max(-1)
            baseline_error = np.abs(rendered['baseline']-oracle).max(-1)
            v16_error = np.abs(rendered['v16']-oracle).max(-1)
            old_error, old_known = _reference_error(v16_reference, index,
                expected_error=v16_error, expected_known=known['v16'])
            reference_error, reference_known = _reference_error(reference, index,
                expected_error=error if fit['condition'] == 'clean' else v16_error,
                expected_known=supported if fit['condition'] == 'clean' else known['v16'])
            counts = pair_counts(error, baseline_error, supported, known['baseline'])
            v16_counts = pair_counts(error, old_error, supported, old_known)
            reference_counts = pair_counts(error, reference_error, supported, reference_known)
            totals.update(counts); v16_totals.update(v16_counts); reference_totals.update(reference_counts)
            changed = int(np.any(current != rendered['v16'], axis=-1).sum())
            changed_occurrences += changed
            map_path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=error, known=supported)
            maximum = float(error[supported].max()) if supported.any() else None
            frames.append(dict(output_index=index, source_id=source_id, drawing_id=identity,
                query_translation=position.tolist(), current_sha256=array_sha(current),
                support_sha256=array_sha(supported), baseline_sha256=array_sha(rendered['baseline']),
                baseline_support_sha256=array_sha(known['baseline']), v16_sha256=array_sha(rendered['v16']),
                v16_support_sha256=array_sha(known['v16']), current_max=maximum,
                inherited_clean_support_pixels=int(inherited.sum()),
                changed_pixel_occurrences=changed, error_map=dict(path='maps/'+map_path.name, sha256=sha(map_path)),
                baseline_comparison=counts, v16_comparison=v16_counts, reference_comparison=reference_counts))
            if maximum is not None and (worst['maximum'] is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(supported, error, -1).argmax(), supported.shape)
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)], drawing_id=identity,
                    canonical_xy=(np.array([x, y])-position).tolist())
                worst_images = rgb8(source.image), rgb8(oracle), rgb8(current)
            if video:
                shown = rgb8(current); shown[~supported] = [25, 25, 255]
                writers['result'].write(shown)
                panel = np.zeros((height+48, 2*width, 3), np.uint8)
                panel[48:, :width], panel[48:, width:] = rgb8(source.image), shown
                for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'),
                        (width+12, 'CURRENT (60fps); red = unresolved support')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
    for identity in ('a', 'b'):
        if not same_bytes(source_counts[identity], contexts[identity].count):
            raise ValueError('accepted context original-source visibility count differs')
        for stage in drawings:
            if not same_bytes(source_counts[identity], drawings[stage][identity]['observation_count']):
                raise ValueError('candidate/base original observation counts differ')
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4'))
        for name, row in exports.items()}
    if worst_images is not None:
        for name, image in zip(('original', 'oracle', 'result'), worst_images, strict=True):
            if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
                raise RuntimeError('failed to write worst-error image')
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression',
        corpus_sha256=corpus, fixture_kwargs=fit['fixture_kwargs'], fixture_spec=regression_case_spec(**fit['fixture_kwargs']),
        source_hashes=fit['source_hashes'], clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        canonical_files=canonical_files, canonical_state_role=STATE_ROLE, source_replay=source_replay,
        accepted_bucket_source_replay=bucket_replay,
        frames=frames, source_anchors=anchors, baseline_comparison=dict(totals), v16_comparison=dict(v16_totals),
        reference_comparison=dict(reference_totals), regression_against=dict(baseline='permanent upstream baseline',
            v16=str(v16_reference[0]), reference=str(reference[0])), regression_policy=REGRESSION_POLICY,
        **segment_regression_status(totals, v16_totals, reference_totals),
        full_render_supported=totals['current_unknown'] == 0, worst=worst,
        changed_pixel_occurrences=changed_occurrences, canonical_support_count_information_exact=True,
        native_support_exact_v16=inherited_occurrences == 0,
        clean_pixels_and_support_exact_v21=fit['condition'] == 'clean',
        accepted_clean_added_pixel_occurrences=inherited_occurrences,
        all49_original_sources_verified=len(anchors) == 49, original_observation_counts_reproduced=True,
        contextual_evidence_reproduced_from_original_sources=True,
        v16_and_permanent_baseline_images_reproduced_before_candidate_queries=True,
        exports=exports, previews=previews, policy=meta['policy'],
        limitations=['Supplied backgrounds, visibility, artwork identity and integer geometry.',
            'Frozen empirical covariance and inactive V16 artwork remain model assumptions.',
            'Historical incoming state labels are not newly inferred candidate opacity states.',
            'Clean exact-context coverage is inherited unchanged from accepted V21, not new RGBA recovery.',
            'Unresolved support remains explicit; passing gates is not pixel perfection.',
            'Original/current videos contain no obsolete candidate comparison.'])
    atomic_json(output/'report.json', report, exclusive=True)
    print(key+': native segment audit complete; changed='+str(changed_occurrences), flush=True)
    return key, report


def run(args):
    from probes.run_segment_regression import verify_suite, verify_files, verify_producers
    start = time.monotonic()
    directory, output = args.run.resolve(), args.out.resolve()
    if (output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3)
            or type(args.video) is not bool):
        raise ValueError('fresh output and one to three workers required')
    marker, design, cases, bindings = verify_suite(directory)
    base_cases = {key: (row[2], row[3]) for key, row in cases.items()}
    v16_directory = Path(design['base']).resolve()/'review'
    v16, v16_bindings = verify_reference(v16_directory, base_cases, corpus_sha256=design['corpus_sha256'])
    reference_directory = Path(design['reference']).resolve()
    references, reference_bindings = (v16, v16_bindings) if reference_directory == v16_directory else verify_reference(
        reference_directory, base_cases, corpus_sha256=design['corpus_sha256'])
    output.mkdir(parents=True)
    frozen_path = output/'audit-inputs-frozen.json'
    atomic_json(frozen_path, dict(candidate=str(directory), files=bindings, v16_reference_files=v16_bindings,
        reference_files=reference_bindings, reference=str(reference_directory), policy=marker['policy'],
        producers=marker['producers'], regression_policy=REGRESSION_POLICY,
        all_twelve_fits_bound_before_oracle=True, video_requested=args.video), exclusive=True)
    frozen_sha = sha(frozen_path)
    tasks = [(key, *row, output/key, v16[key], references[key], design['corpus_sha256'], args.video)
        for key, row in sorted(cases.items())]
    accepted = {}
    for key, item in design['clean_context_fits'].items():
        path = Path(item['fit_path'])
        accepted[key] = (path, load_bound_json(Path(design['clean_context_run']),
            dict(path=str(path), sha256=item['fit_sha256'])))
    tasks = [(*task, accepted[task[0]]) for task in tasks]
    reports = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(audit_case, task) for task in tasks]
        for future in as_completed(futures):
            key, report = future.result()
            reports[key] = report
    validate_pack(reports)
    if sha(frozen_path) != frozen_sha:
        raise ValueError('frozen audit inputs changed')
    verify_files(bindings); verify_files(v16_bindings); verify_files(reference_bindings)
    verify_producers(directory, marker['producers'])
    for key, report in reports.items():
        if read(output/key/'report.json') != report:
            raise ValueError('completed segment case report changed')
        for row in report['frames']:
            load_bound_arrays(output/key, row['error_map'])
        for row in report['canonical_files'].values():
            load_bound_arrays(output/key, row)
        verify_video_bindings(output/key, report, video_requested=args.video)
    failed = [key for key, report in sorted(reports.items()) if report['regression_detected']]
    result = dict(status='complete', candidate=str(directory), reference=str(reference_directory),
        v16_reference=str(v16_directory), corpus_sha256=design['corpus_sha256'], policy=marker['policy'],
        regression_policy=REGRESSION_POLICY, audit_inputs_sha256=frozen_sha,
        elapsed_seconds=time.monotonic()-start, cases_with_regressions=failed,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(output/key/'report.json'),
            baseline_comparison=row['baseline_comparison'], v16_comparison=row['v16_comparison'],
            reference_comparison=row['reference_comparison'], regression_detected=row['regression_detected'],
            regression_reasons=row['regression_reasons'], complete_within_error_threshold=row['complete_within_error_threshold'],
            full_render_supported=row['full_render_supported'], worst=row['worst'],
            changed_pixel_occurrences=row['changed_pixel_occurrences'],
            accepted_clean_added_pixel_occurrences=row['accepted_clean_added_pixel_occurrences'])
            for key, row in sorted(reports.items())})
    atomic_json(output/'report.json', result, exclusive=True)
    if failed:
        raise RuntimeError('complete segment trial has regression cases: '+', '.join(failed))
    print('All twelve segment cases pass unchanged regression gates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--video', action='store_true')
    run(parser.parse_args())
