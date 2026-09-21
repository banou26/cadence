"""Supported-region original-GLS ablation, evaluated against accepted V26.

This changes supported RGB intentionally. It neither adds support nor claims
that a retrospective stage comparison is held-out validation or promotion.
"""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np

from cadence.contextual_composite import ContextualCompositeResult, observation_fingerprint
from cadence.inverse_drawing import _readonly
from probes.accepted_context_stream import PreparedAcceptedContext, _plain
from probes.audit_null_component_regression import same_bytes, verify_case_outputs
from probes.audit_occupancy_graph import array_sha, rgb8
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, pair_counts, restore_frame
from probes.audit_v15_scenes import compose, inside
from probes.composite_identity_audit import _identity_view
from probes.hd_video import CheckedVideo, compatible_preview
from probes.post_accepted_overlay_audit import _frame, _image, _mask
from probes.regression_profile_stage import sha
from probes.run_bucket_regression import verify_files
from probes.run_regression import atomic_json


FIELDS = {'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'}


def freeze_stage(stage, prepared):
    """Take private referee copies of the archive-bound original-GLS drawings.

    Original-stage provenance is authenticated by the outer input loader, not
    inferred from coefficient values or refitted here. No prior-state label is
    borrowed from V26's later model for these original coefficients.
    """
    if (set(stage['drawings']) != {'a', 'b'} or set(stage['outside_known']) != {'a', 'b'}
            or tuple(stage['source_ids']) != tuple(range(49))
            or dict(stage['source_hashes']) != dict(prepared.fit['source_hashes'])
            or [stage['source_roster'][str(i)] for i in range(49)] != list(prepared.identities)
            or tuple(stage['local_shape']) != tuple(prepared.source.local_shape)
            or tuple(stage['screen_shape']) != tuple(prepared.source.screen_shape)):
        raise ValueError('original GLS stage must match the complete accepted source case')
    drawings, hashes = {}, {}
    for art, fields in stage['drawings'].items():
        if set(fields) != FIELDS or type(stage['outside_known'][art]) is not bool:
            raise ValueError('five original canonical fields and explicit exterior flags required')
        drawings[art] = {name: _readonly(value) for name, value in fields.items()}
        hashes[art] = {name: array_sha(value) for name, value in fields.items()}
    return drawings, dict(stage['outside_known']), hashes


def expected_replacement(packet, drawings, outside_known):
    """Independent integer composition and unchanged held-residual arithmetic.

    Selection uses no referee/error data. Compose both original-GLS predictions
    without foreground pixels, then retain only jointly visible, jointly known,
    already-supported nonanchors. The supplied foreground stays in V26 elsewhere.
    """
    view, source = packet.accepted, packet.source
    mask = np.zeros(view.supported.shape, bool)
    if view.output_index % 5 == 0:
        return None, mask
    art = view.drawing_id
    foreground = np.zeros_like(view.image)
    alpha = np.zeros(view.supported.shape, np.float32)
    query, qknown = compose(drawings[art], view.position, view.background,
        foreground, alpha, outside_known[art])
    held, hknown = compose(drawings[art], source.local_to_screen[:2, 2], source.background,
        foreground, alpha, outside_known[art])
    mask = view.supported & qknown & hknown & view.unoccluded & source.unoccluded
    return restore_frame(query, held, source.image), mask


def check_result(result, packet, expected, selected):
    """Require the exact full replacement rule while preserving support and anchors."""
    view = packet.accepted
    shape = view.supported.shape
    if (not isinstance(result, ContextualCompositeResult) or not _image(result.image, shape)
            or not _mask(result.supported, shape) or not _mask(result.applied, shape)
            or not same_bytes(result.supported, view.supported)
            or not np.array_equal(result.applied, selected)
            or not same_bytes(result.image[~selected], view.image[~selected])
            or selected.any() and (expected is None or not same_bytes(result.image[selected], expected[selected]))):
        raise ValueError('only the full original-GLS supported-region replacement may change')
    if view.output_index % 5 == 0 and not same_bytes(result.image, packet.source.image):
        raise ValueError('original-anchor RGB changed')


def completion_failures(reports):
    """Validate replacement accounting and preserve both standing comparison gates."""
    failed = []
    empty = np.zeros((1, 1), np.float32)
    known = np.ones((1, 1), bool)
    count_fields = set(pair_counts(empty, empty, known, known))
    for key, report in sorted(reports.items()):
        rows = report['frames']
        if (len(rows) != 121
                or report['clock'] != dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121)
                or any(type(value) is not int for value in report['clock'].values())
                or type(report['coincident_originals_verified']) is not int
                or report['coincident_originals_verified'] != 25
                or report['source_anchors'] != [dict(source_id=i, original_export_exact=True) for i in range(49)]
                or any(type(row['source_id']) is not int or row['original_export_exact'] is not True
                    for row in report['source_anchors'])
                or report['all49_original_sources_verified'] is not True
                or report['all121_accepted_frames_consumed'] is not True):
            raise ValueError('complete original GLS frame and original-source accounting differs')
        aggregate = {name: Counter() for name in ('baseline_comparison', 'reference_comparison')}
        for index, row in enumerate(rows):
            fields = ('applied_pixels', 'changed_pixels', 'applied_nonzero', 'applied_bad')
            if (type(row['output_index']) is not int or type(row['source_id']) is not int
                    or row['output_index'] != index or row['source_id'] != index*24//60
                    or row['coincident_original'] is not (index % 5 == 0)
                    or any(type(row[name]) is not int or row[name] < 0 for name in fields)
                    or row['changed_pixels'] > row['applied_pixels']
                    or row['applied_nonzero'] > row['applied_pixels']
                    or row['applied_bad'] > row['applied_nonzero']
                    or index % 5 == 0 and row['applied_pixels'] != 0):
                raise ValueError('original GLS per-frame clock or replacement accounting differs')
            maximum = row['applied_max_error']
            if ((row['applied_pixels'] == 0 and maximum is not None)
                    or (row['applied_pixels'] > 0 and (type(maximum) not in (float, int)
                        or not np.isfinite(maximum) or not 0 <= maximum <= 255
                        or (maximum > 0) != (row['applied_nonzero'] > 0)
                        or (maximum > REGRESSION_POLICY['error_threshold']) != (row['applied_bad'] > 0)))):
                raise ValueError('original GLS per-frame maximum error differs')
            for name, total in aggregate.items():
                counts = row[name]
                if set(counts) != count_fields or any(type(v) is not int or v < 0 for v in counts.values()):
                    raise ValueError('complete original GLS pair-count fields required')
                if (counts['current_supported']+counts['current_unknown'] != counts['total_screen_pixels']
                        or counts['previous_supported']+counts['previous_unknown'] != counts['total_screen_pixels']
                        or counts['common_supported']+counts['support_gained'] != counts['current_supported']
                        or counts['common_supported']+counts['support_lost'] != counts['previous_supported']
                        or counts['current_bad'] > counts['current_supported']
                        or counts['previous_bad'] > counts['previous_supported']
                        or counts['newly_supported_bad'] > counts['support_gained']
                        or counts['lost_supported_previously_bad'] > counts['support_lost']
                        or counts['common_newly_bad'] > counts['common_supported']
                        or counts['common_resolved'] > counts['common_supported']
                        or counts['common_already_bad_amplified'] > counts['previous_bad']-counts['lost_supported_previously_bad']
                        or counts['unknown_current_over4'] > counts['current_unknown']
                        or counts['current_bad']-counts['previous_bad'] != counts['common_newly_bad']-counts['common_resolved']
                            +counts['newly_supported_bad']-counts['lost_supported_previously_bad']):
                    raise ValueError('original GLS pair-count partitions are inconsistent')
                total.update(counts)
            current_facts = ('current_bad', 'current_supported', 'current_unknown', 'unknown_current_over4', 'total_screen_pixels')
            if (any(row['baseline_comparison'][name] != row['reference_comparison'][name] for name in current_facts)
                    or row['applied_bad'] > row['reference_comparison']['current_bad']):
                raise ValueError('original GLS current-pixel accounting differs across comparisons')
            if (row['reference_comparison']['support_gained'] != 0
                    or row['reference_comparison']['support_lost'] != 0
                    or row['applied_pixels'] > row['reference_comparison']['current_supported']):
                raise ValueError('original GLS replacement must preserve accepted support')
        sums = dict(applied_pixel_occurrences='applied_pixels', changed_pixel_occurrences='changed_pixels',
            applied_nonzero_error='applied_nonzero', applied_bad='applied_bad')
        maxima = [row['applied_max_error'] for row in rows if row['applied_max_error'] is not None]
        if (any(report[name] != sum(row[field] for row in rows) for name, field in sums.items())
                or any(report[name] != dict(total) for name, total in aggregate.items())
                or any(type(value) is not int for name in aggregate for value in report[name].values())
                or report['applied_max_error'] != (max(maxima) if maxima else None)
                or maxima and type(report['applied_max_error']) not in (float, int)
                or report['full_render_supported'] is not (aggregate['baseline_comparison']['current_unknown'] == 0)):
            raise ValueError('original GLS complete frame aggregation differs')
        numeric = ('applied_pixel_occurrences', 'changed_pixel_occurrences',
            'applied_nonzero_error', 'applied_bad', 'applied_source_anchor_occurrences')
        reference = report['reference_comparison']
        if (report['status'] != 'complete' or type(report['regression_detected']) is not bool
                or report['regression_policy'] != REGRESSION_POLICY
                or any(type(report[name]) is not int or report[name] < 0 for name in numeric)
                or report['applied_source_anchor_occurrences'] != 0
                or report['changed_pixel_occurrences'] > report['applied_pixel_occurrences']
                or report['applied_nonzero_error'] > report['applied_pixel_occurrences']
                or report['applied_bad'] > report['applied_nonzero_error']
                or reference['support_gained'] != 0 or reference['support_lost'] != 0
                or report['accepted_support_unchanged'] is not True
                or report['rgb_outside_replacement_exact'] is not True
                or report['original_anchors_exact'] is not True
                or any(report[name] != value for name, value in combined_regression_status(
                    report['baseline_comparison'], reference).items())):
            raise ValueError('complete original-GLS replacement accounting differs')
        if report['regression_detected']:
            failed.append(key)
    return failed


def verify_artifacts_before_completion(output, report, *, video):
    """Rehash earlier outputs before publishing any completed case report."""
    bound = {}
    for item in report['canonical_files'].values():
        bound[str(inside(item['path'], output))] = item['sha256']
    for row in report['frames']:
        item = row['error_map']
        bound[str(inside(item['path'], output))] = item['sha256']
    expected = {'original', 'result', 'comparison'} if video else set()
    if set(report['exports']) != expected or set(report['previews']) != expected:
        raise ValueError('complete requested original GLS video registries required')
    for name in expected:
        raw, preview = report['exports'][name], report['previews'][name]
        raw_path, preview_path = inside(raw['path'], output), inside(preview['path'], output)
        if (raw_path != output/(name+'-rgb8.mp4') or preview_path != output/(name+'-preview.mp4')
                or Path(preview['source']).resolve() != raw_path
                or preview['source_file_sha256'] != raw['file_sha256']):
            raise ValueError('original GLS video role or preview source differs')
        bound[str(raw_path)], bound[str(preview_path)] = raw['file_sha256'], preview['file_sha256']
    verify_files(bound)


def audit_original_gls_case(prepared, frames, candidate, stage, output, *, key,
                            corpus_sha256, policy, video=False):
    """Export all121 frames even on ordinary quality failure; integrity failures raise.

    The callback receives only the source-only identity packet. All12 original
    stages and original-source replays must be frozen by the outer runner before
    it constructs any target iterator. This evaluator never chooses a threshold.
    """
    output = Path(output).resolve()
    if (not isinstance(prepared, PreparedAcceptedContext) or not callable(candidate)
            or type(video) is not bool or output.exists() or not isinstance(policy, dict)
            or not isinstance(corpus_sha256, str) or len(corpus_sha256) != 64
            or any(c not in '0123456789abcdef' for c in corpus_sha256)):
        raise ValueError('prepared V26 sources, callback, fresh output and fixed policy required')
    policy, fit = json.loads(json.dumps(policy, allow_nan=False)), _plain(prepared.fit)
    if key != fit['scene_id']+'-'+fit['condition'] or prepared.clean_confirmed is not (fit['condition'] == 'clean'):
        raise ValueError('accepted case identity or condition differs')
    drawings, exterior, model_hashes = freeze_stage(stage, prepared)
    original_bindings = dict(stage['bindings'])
    bindings = dict(prepared.input_bindings)
    for path, digest in original_bindings.items():
        if path in bindings and bindings[path] != digest:
            raise ValueError('original and accepted stage bindings conflict')
        bindings[path] = digest
    verify_files(bindings)
    output.mkdir(parents=True)
    (output/'maps').mkdir()
    canonical_files = {}
    for art, arrays in drawings.items():
        path = output/('current-'+art+'.npz')
        np.savez_compressed(path, **arrays)
        canonical_files[art] = dict(path=path.name, sha256=sha(path))
    height, width = prepared.source.screen_shape
    totals, reference_totals = Counter(), Counter()
    rows, anchors, worst = [], [], dict(maximum=None)
    worst_images = None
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
                raise ValueError('accepted V26 stream has extra output frames')
            view = _frame(frame, index, prepared)
            packet = _identity_view(packet, frame, prepared)
            expected, selected = expected_replacement(packet, drawings, exterior)
            before = {name: array_sha(getattr(view, name)) for name in
                ('image', 'supported', 'background', 'unoccluded', 'position')}
            result = candidate(packet)
            if (observation_fingerprint(packet.source) != packet.source_fingerprint
                    or any(array_sha(getattr(view, name)) != digest for name, digest in before.items())):
                raise ValueError('candidate modified immutable accepted or original inputs')
            check_result(result, packet, expected, selected)
            current, supported = result.image, result.supported
            if frame.source_changed:
                anchors.append(dict(source_id=view.source_id, original_export_exact=True))
                if video:
                    writers['original'].write(rgb8(frame.original_rgb))
            error = np.abs(current-frame.oracle).max(-1)
            baseline_error = np.abs(frame.baseline_rgb-frame.oracle).max(-1)
            counts = pair_counts(error, baseline_error, supported, frame.baseline_supported)
            reference = pair_counts(error, frame.accepted_error, supported, view.supported)
            totals.update(counts); reference_totals.update(reference)
            applied = int(selected.sum())
            changed = int(np.any(current.view(np.uint32) != view.image.view(np.uint32), axis=-1).sum())
            path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(path, error=error, known=supported)
            maximum = float(error[supported].max()) if supported.any() else None
            rows.append(dict(output_index=index, source_id=view.source_id, drawing_id=view.drawing_id,
                query_translation=view.position.tolist(), current_sha256=array_sha(current),
                support_sha256=array_sha(supported), accepted_sha256=array_sha(view.image),
                accepted_support_sha256=array_sha(view.supported), baseline_sha256=array_sha(frame.baseline_rgb),
                baseline_support_sha256=array_sha(frame.baseline_supported), current_max=maximum,
                coincident_original=frame.coincident_original, applied_pixels=applied, changed_pixels=changed,
                applied_nonzero=int((selected & (error != 0)).sum()),
                applied_bad=int((selected & (error > REGRESSION_POLICY['error_threshold'])).sum()),
                applied_max_error=float(error[selected].max()) if applied else None,
                applied_mask_sha256=array_sha(selected),
                error_map=dict(path='maps/'+path.name, sha256=sha(path)),
                baseline_comparison=counts, reference_comparison=reference))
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
                        (width+12, 'ORIGINAL-GLS ABLATION (60fps); red = unresolved')):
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
    _, final_exterior, final_hashes = freeze_stage(stage, prepared)
    if (final_hashes != model_hashes or final_exterior != exterior
            or dict(stage['bindings']) != original_bindings):
        raise ValueError('original GLS stage or binding registry changed during evaluation')
    maxima = [row['applied_max_error'] for row in rows if row['applied_max_error'] is not None]
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression',
        corpus_sha256=corpus_sha256, fixture_kwargs=fit['fixture_kwargs'], source_hashes=fit['source_hashes'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        canonical_files=canonical_files, canonical_scope='original GLS ablation coefficients, no prior-state labels',
        original_gls_array_hashes=model_hashes, original_gls_outside_known=exterior,
        original_gls_source_bindings=original_bindings, frames=rows, source_anchors=anchors,
        baseline_comparison=dict(totals), reference_comparison=dict(reference_totals),
        regression_policy=REGRESSION_POLICY, **combined_regression_status(totals, reference_totals),
        full_render_supported=totals['current_unknown'] == 0, worst=worst,
        applied_pixel_occurrences=sum(row['applied_pixels'] for row in rows),
        changed_pixel_occurrences=sum(row['changed_pixels'] for row in rows),
        applied_nonzero_error=sum(row['applied_nonzero'] for row in rows),
        applied_bad=sum(row['applied_bad'] for row in rows), applied_max_error=max(maxima) if maxima else None,
        applied_source_anchor_occurrences=sum(row['applied_pixels'] for row in rows if row['coincident_original']),
        accepted_support_unchanged=True, rgb_outside_replacement_exact=True, original_anchors_exact=True,
        coincident_originals_verified=sum(row['coincident_original'] for row in rows),
        all49_original_sources_verified=True, all121_accepted_frames_consumed=True,
        source_replay=_plain(prepared.source_report), candidate_received_only_identity_view=True,
        exports=exports, previews=previews, policy=policy,
        limitations=['Mixed output: original GLS inside the fixed supported region, accepted V26 elsewhere.',
            'Original sources and their grain are retained; held residual also carries model error.',
            'Supplied background, visibility, artwork identity and integer transforms, not automatic decomposition.',
            'Retrospective all-case stage ablation, not held-out validation, promotion or an artifact-free guarantee.'])
    completion_failures({key: report})
    verify_files(bindings)
    verify_artifacts_before_completion(output, report, video=video)
    atomic_json(output/'report.json', report, exclusive=True)
    verify_case_outputs(output, report, video_requested=video)
    return report
