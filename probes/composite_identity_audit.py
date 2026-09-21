"""Prospective exact-source identity audit after fully guarded accepted V25.

The frozen V25 clean-only evaluator remains unchanged. This evaluator permits
grain output-support additions under a separately verified identity condition.
"""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np

from cadence.contextual_composite import ContextualCompositeResult, observation_fingerprint
from cadence.inverse_drawing import CompositeObservation
from probes.accepted_context_stream import PreparedAcceptedContext, _plain
from probes.accepted_opaque_stream import IdentityCandidateView
from probes.audit_null_component_regression import same_bytes, verify_case_outputs
from probes.audit_occupancy_graph import array_sha, rgb8
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, pair_counts
from probes.hd_video import CheckedVideo, compatible_preview
from probes.post_accepted_overlay_audit import _canonical, _frame, _image, _mask, completion_failures
from probes.regression_profile_stage import sha
from probes.run_bucket_regression import verify_files
from probes.run_regression import atomic_json


def _identity_view(packet, frame, prepared):
    if (not isinstance(packet, IdentityCandidateView) or packet.accepted is not frame.candidate
            or not isinstance(packet.source, CompositeObservation)):
        raise ValueError('restricted authenticated identity view must match the accepted packet')
    source, view = packet.source, packet.accepted
    if (packet.source_fingerprint != prepared.fit['source_hashes'][str(view.source_id)]
            or observation_fingerprint(source) != packet.source_fingerprint
            or source.source_id != view.source_id or source.drawing_id != view.drawing_id
            or source.time != frame.source_time or not same_bytes(source.image, frame.original_rgb)
            or not same_bytes(source.local_to_screen, prepared.matrices[view.source_id])):
        raise ValueError('identity source differs from complete accepted original contract')
    return packet


def _result(value, packet, *, anchor):
    view, source = packet.accepted, packet.source
    shape = view.supported.shape
    if (not isinstance(value, ContextualCompositeResult) or not _image(value.image, shape)
            or not _mask(value.supported, shape) or not _mask(value.applied, shape)):
        raise ValueError('finite native identity output and boolean masks required')
    same_mapping = (source.drawing_id == view.drawing_id
        and np.array_equal(source.local_to_screen[:2, 2], view.position))
    same_background = np.all(view.background.view(np.uint32) == source.background.view(np.uint32), axis=-1)
    if anchor:
        if (not same_mapping or not same_background.all()
                or not np.array_equal(view.unoccluded, source.unoccluded)
                or not same_bytes(view.image, source.image)):
            raise ValueError('original-anchor source context or accepted RGB differs')
        eligible = np.ones(shape, bool)
    else:
        eligible = same_background & view.unoccluded & source.unoccluded & same_mapping
    expected = eligible & ~view.supported
    if (not np.array_equal(value.applied, expected)
            or not np.array_equal(value.supported, view.supported | expected)
            or not same_bytes(value.image[~expected], view.image[~expected])
            or not same_bytes(value.image[expected], source.image[expected])):
        raise ValueError('identity output must copy exact source bits on the full eligible unknown mask only')


def audit_composite_identity_case(prepared, frames, candidate, output, *, key,
                                 corpus_sha256, policy, video=False):
    """Evaluate all121 V25-guarded pairs; callbacks never receive referee pixels.

    Exact additions are mandatory for both clean and grain. Integrity failure
    aborts; ordinary/nonzero-error quality failure still exports the full case.
    The outer runner owns all12 acceptance/source/producer closure and review.
    """
    output = Path(output).resolve()
    if (not isinstance(prepared, PreparedAcceptedContext) or not callable(candidate)
            or type(video) is not bool or output.exists() or not isinstance(policy, dict)
            or not isinstance(corpus_sha256, str) or len(corpus_sha256) != 64
            or any(c not in '0123456789abcdef' for c in corpus_sha256)):
        raise ValueError('prepared V25 source, callback, fresh output and fixed policy required')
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
        for index, (frame, packet) in enumerate(frames):
            if index >= 121:
                raise ValueError('accepted V25 stream has extra output frames')
            view = _frame(frame, index, prepared)
            packet = _identity_view(packet, frame, prepared)
            before = {name: array_sha(getattr(view, name))
                for name in ('image', 'supported', 'background', 'unoccluded', 'position')}
            result = candidate(packet)
            if (observation_fingerprint(packet.source) != packet.source_fingerprint
                    or any(array_sha(getattr(view, name)) != digest for name, digest in before.items())):
                raise ValueError('candidate modified immutable accepted or source inputs')
            _result(result, packet, anchor=frame.coincident_original)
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
            raise ValueError('accepted V25 stream ended before all121 outputs and49 originals')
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
        grain_supported_pixels_unchanged=True, canonical_coefficients_unchanged=True,
        canonical_state_scope='unchanged historical accepted labels; direct output observation is not alpha',
        all49_original_sources_verified=True, all121_accepted_frames_consumed=True,
        source_replay=_plain(prepared.source_report), candidate_received_only_identity_view=True,
        eligibility_independently_recounted=True, added_original_bits_verified=True,
        exports=exports, previews=previews, policy=policy,
        limitations=['Global all-twelve V25 acceptance/source/producer closure is the outer runner contract.',
            'Supplied background, visibility, artwork identity, integer geometry and held screen residual.',
            'Original-anchor support gains are not interpolation gains; no recovered alpha or general-anime claim.'])
    completion_failures({key: report})
    verify_files(prepared.input_bindings)
    atomic_json(output/'report.json', report, exclusive=True)
    verify_case_outputs(output, report, video_requested=video)
    return report
