"""One-case evaluator for a post-accepted support-only overlay.

No source collection, global acceptance loader, candidate policy or native
launcher lives here. The caller owns those fixed twelve-case contracts.
"""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np

from cadence.contextual_composite import ContextualCompositeResult
from probes.accepted_context_stream import (
    AcceptedContextFrame, CandidateContextView, PreparedAcceptedContext, _plain)
from probes.audit_null_component_regression import same_bytes, verify_case_outputs, verify_preservation
from probes.audit_occupancy_graph import array_sha, rgb8
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, pair_counts
from probes.audit_v15_scenes import geometry
from probes.hd_video import CheckedVideo, compatible_preview
from probes.regression_profile_stage import sha
from probes.run_bucket_regression import verify_files
from probes.run_regression import atomic_json


def _image(value, shape):
    return (isinstance(value, np.ndarray) and value.shape == (*shape, 3)
        and value.dtype == np.float32 and np.isfinite(value).all()
        and not np.any((value < 0) | (value > 255)))


def _mask(value, shape):
    return isinstance(value, np.ndarray) and value.shape == shape and value.dtype == bool


def _frame(frame, index, prepared):
    if not isinstance(frame, AcceptedContextFrame) or not isinstance(frame.candidate, CandidateContextView):
        raise ValueError('accepted referee packet with a separate candidate view required')
    view, shape = frame.candidate, tuple(prepared.source.screen_shape)
    source_id, identity, position = geometry(index, prepared.matrices, prepared.identities)
    expected_changed = index == 0 or source_id != (index-1)*24//60
    if (type(view.output_index) is not int or view.output_index != index
            or type(view.source_id) is not int or view.source_id != source_id
            or view.drawing_id != identity or not same_bytes(view.position, position)
            or type(frame.source_changed) is not bool or frame.source_changed is not expected_changed
            or type(frame.coincident_original) is not bool or frame.coincident_original is not (index % 5 == 0)
            or frame.source_time != source_id/24
            or any(not _image(value, shape) for value in
                (view.image, view.background, frame.original_rgb, frame.oracle, frame.baseline_rgb))
            or any(not _mask(value, shape) for value in
                (view.supported, view.unoccluded, frame.baseline_supported))
            or not isinstance(frame.accepted_error, np.ndarray)
            or frame.accepted_error.shape != shape or frame.accepted_error.dtype != np.float32
            or not same_bytes(frame.accepted_error, np.abs(view.image-frame.oracle).max(-1))):
        raise ValueError('accepted packet clock, geometry, arrays or referee error differs')
    if any(value.flags.writeable for value in
            (view.image, view.supported, view.background, view.unoccluded, view.position)):
        raise ValueError('candidate input arrays must own immutable accepted bytes')
    if frame.coincident_original and not same_bytes(view.image, frame.original_rgb):
        raise ValueError('accepted coincident original anchor differs before candidate')
    return view


def _result(value, view, *, clean):
    shape = view.supported.shape
    if (not isinstance(value, ContextualCompositeResult) or not _image(value.image, shape)
            or not _mask(value.supported, shape) or not _mask(value.applied, shape)
            or np.any(value.applied & ~view.unoccluded)):
        raise ValueError('finite native overlay result and visible support mask required')
    verify_preservation(value.image, value.supported, value.applied,
        view.image, view.supported, clean=clean)


def _canonical(prepared, output):
    files = {}
    required = {'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'}
    for identity in ('a', 'b'):
        arrays = dict(prepared.drawings['current'][identity])
        if set(arrays) != required:
            raise ValueError('unchanged five-field accepted canonical arrays required')
        arrays['state'] = prepared.states['current'][identity]
        path = output/('current-'+identity+'.npz')
        np.savez_compressed(path, **arrays)
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(arrays) or any(
                    not same_bytes(archive[name], value) for name, value in arrays.items()):
                raise ValueError('saved canonical or historical state bytes changed')
        files[identity] = dict(path=path.name, sha256=sha(path))
    return files


def completion_failures(reports):
    regressions, nonexact = [], []
    for key, report in sorted(reports.items()):
        counts = ('added_pixel_occurrences', 'added_nonzero_error',
            'added_source_anchor_occurrences', 'added_intermediate_occurrences')
        if (report['status'] != 'complete' or type(report['regression_detected']) is not bool
                or any(type(report[name]) is not int or report[name] < 0 for name in counts)
                or report['added_nonzero_error'] > report['added_pixel_occurrences']
                or report['added_exactness_failed'] is not (report['added_nonzero_error'] != 0)
                or report['added_pixel_occurrences'] != report['added_source_anchor_occurrences']
                    + report['added_intermediate_occurrences']):
            raise ValueError('completed overlay quality/count status is inconsistent')
        if report['regression_detected']:
            regressions.append(key)
        if report['added_exactness_failed']:
            nonexact.append(key)
    return regressions, nonexact


def audit_post_accepted_case(prepared, frames, candidate, output, *, key,
                            corpus_sha256, policy, video=False):
    """Evaluate all121 frames; quality failure is reported, integrity failure raises.

    The callback receives ONLY CandidateContextView, never AcceptedContextFrame,
    its oracle/error fields, prepared source state or the evaluator's metadata.
    Original-anchor RGB violations are integrity failures, not accepted changes.
    The outer runner must complete/verify the whole twelve-case pack and reject
    every failed ordinary or strict clean-added-error gate.
    """
    output = Path(output).resolve()
    if (not isinstance(prepared, PreparedAcceptedContext) or not callable(candidate)
            or type(video) is not bool or output.exists() or not isinstance(policy, dict)
            or not isinstance(corpus_sha256, str) or len(corpus_sha256) != 64
            or any(c not in '0123456789abcdef' for c in corpus_sha256)):
        raise ValueError('prepared accepted source, callback, fresh output and fixed policy required')
    policy = json.loads(json.dumps(policy, allow_nan=False))
    fit = _plain(prepared.fit)
    if key != fit['scene_id']+'-'+fit['condition'] or prepared.clean_confirmed is not (fit['condition'] == 'clean'):
        raise ValueError('accepted case identity or clean declaration differs')
    verify_files(prepared.input_bindings)
    output.mkdir(parents=True, exist_ok=False)
    (output/'maps').mkdir()
    canonical_files = _canonical(prepared, output)
    height, width = prepared.source.screen_shape
    totals, reference_totals = Counter(), Counter()
    rows, anchors = [], []
    added_by_time = {name: dict(pixel_occurrences=0, nonzero_error=0, maximum_error=None)
        for name in ('source_anchor', 'intermediate')}
    worst, worst_images = dict(maximum=None), None
    with ExitStack() as stack:
        writers = {} if not video else {
            'original': stack.enter_context(CheckedVideo(output/'original-rgb8.mp4',
                (height, width), rate=24, expected_frames=49)),
            'result': stack.enter_context(CheckedVideo(output/'result-rgb8.mp4',
                (height, width), rate=60, expected_frames=121)),
            'comparison': stack.enter_context(CheckedVideo(output/'comparison-rgb8.mp4',
                (height+48, 2*width), rate=60, expected_frames=121)),
        }
        for index, frame in enumerate(frames):
            if index >= 121:
                raise ValueError('accepted stream has extra output frames')
            view = _frame(frame, index, prepared)
            before = {name: array_sha(getattr(view, name))
                for name in ('image', 'supported', 'background', 'unoccluded', 'position')}
            result = candidate(view)
            if any(array_sha(getattr(view, name)) != digest for name, digest in before.items()):
                raise ValueError('candidate modified immutable accepted input')
            _result(result, view, clean=prepared.clean_confirmed)
            current, supported, applied = result.image, result.supported, result.applied
            if frame.coincident_original and not same_bytes(current, frame.original_rgb):
                raise ValueError('candidate changed coincident original anchor RGB')
            if frame.source_changed:
                anchors.append(dict(source_id=view.source_id, original_exact=True))
                if video:
                    writers['original'].write(rgb8(frame.original_rgb))
            error = np.abs(current-frame.oracle).max(-1)
            baseline_error = np.abs(frame.baseline_rgb-frame.oracle).max(-1)
            counts = pair_counts(error, baseline_error, supported, frame.baseline_supported)
            ref = pair_counts(error, frame.accepted_error, supported, view.supported)
            totals.update(counts)
            reference_totals.update(ref)
            added, nonzero = int(applied.sum()), int((applied & (error != 0)).sum())
            added_maximum = float(error[applied].max()) if added else None
            group = added_by_time['source_anchor' if frame.coincident_original else 'intermediate']
            group['pixel_occurrences'] += added
            group['nonzero_error'] += nonzero
            if added_maximum is not None:
                group['maximum_error'] = max(group['maximum_error'] or 0., added_maximum)
            map_path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=error, known=supported)
            maximum = float(error[supported].max()) if supported.any() else None
            rows.append(dict(output_index=index, source_id=view.source_id, drawing_id=view.drawing_id,
                query_translation=view.position.tolist(), current_sha256=array_sha(current),
                support_sha256=array_sha(supported), baseline_sha256=array_sha(frame.baseline_rgb),
                baseline_support_sha256=array_sha(frame.baseline_supported), current_max=maximum,
                added_pixels=added, added_nonzero=nonzero, added_max_error=added_maximum,
                added_bad=int((applied & (error > 4)).sum()), coincident_original=frame.coincident_original,
                accepted_sha256=array_sha(view.image), accepted_support_sha256=array_sha(view.supported),
                error_map=dict(path='maps/'+map_path.name, sha256=sha(map_path)),
                baseline_comparison=counts, reference_comparison=ref))
            if maximum is not None and (worst['maximum'] is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(supported, error, -1).argmax(), supported.shape)
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)], drawing_id=view.drawing_id)
                worst_images = rgb8(frame.original_rgb), rgb8(frame.oracle), rgb8(current)
            if video:
                shown = rgb8(current)
                shown[~supported] = [25, 25, 255]
                writers['result'].write(shown)
                panel = np.zeros((height+48, 2*width, 3), np.uint8)
                panel[48:, :width], panel[48:, width:] = rgb8(frame.original_rgb), shown
                for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'),
                        (width+12, 'CURRENT (60fps); red = unresolved')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
        if len(rows) != 121 or [row['source_id'] for row in anchors] != list(range(49)):
            raise ValueError('accepted stream ended before all121 outputs and49 originals')
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4'))
        for name, row in exports.items()}
    for name, image in zip(('original', 'oracle', 'result'), worst_images or (), strict=False):
        if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
            raise RuntimeError('failed to save diagnostic image')
    added_total = sum(row['pixel_occurrences'] for row in added_by_time.values())
    added_nonzero = sum(row['nonzero_error'] for row in added_by_time.values())
    maxima = [row['maximum_error'] for row in added_by_time.values() if row['maximum_error'] is not None]
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression',
        corpus_sha256=corpus_sha256, fixture_kwargs=fit['fixture_kwargs'], source_hashes=fit['source_hashes'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        canonical_files=canonical_files, frames=rows, source_anchors=anchors,
        baseline_comparison=dict(totals), reference_comparison=dict(reference_totals),
        regression_policy=REGRESSION_POLICY, **combined_regression_status(totals, reference_totals),
        full_render_supported=totals['current_unknown'] == 0, worst=worst,
        added_pixel_occurrences=added_total, added_nonzero_error=added_nonzero,
        added_max_error=max(maxima) if maxima else None, added_exactness_failed=added_nonzero != 0,
        added_source_anchor_occurrences=added_by_time['source_anchor']['pixel_occurrences'],
        added_intermediate_occurrences=added_by_time['intermediate']['pixel_occurrences'],
        added_by_time=added_by_time, accepted_supported_output_exact=True,
        grain_pixels_and_support_unchanged=True, canonical_coefficients_unchanged=True,
        canonical_state_scope='unchanged historical accepted labels, not new inferred opacity',
        all49_original_sources_verified=True, all121_accepted_frames_consumed=True,
        source_replay=_plain(prepared.source_report), candidate_received_only_candidate_view=True,
        exports=exports, previews=previews, policy=policy,
        limitations=['Global all-twelve acceptance/source/producer closure is the outer runner contract.',
            'Supplied background, visibility, artwork identity, integer geometry and clean declaration.',
            'Conditional support additions do not identify opacity or prove general anime correctness.'])
    completion_failures({key: report})
    verify_files(prepared.input_bindings)
    atomic_json(output/'report.json', report, exclusive=True)
    verify_case_outputs(output, report, video_requested=video)
    return report
