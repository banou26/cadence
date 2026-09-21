"""Prospective grain-only mean-overlay audit after authenticated accepted V26.

The outer runner binds all12 sources, mean tables, calibration and per-frame
admitted keys before targets. This evaluator never chooses a threshold or uses
target errors to select pixels. Existing frozen evaluators remain unchanged.
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from cadence.contextual_composite import ContextualCompositeResult, observation_fingerprint
from cadence.observed_context_means import ObservedContextMeans
from probes.accepted_context_stream import PreparedAcceptedContext, _plain
from probes.audit_null_component_regression import same_bytes, verify_case_outputs
from probes.audit_occupancy_graph import array_sha, rgb8
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, pair_counts
from probes.composite_identity_audit import _identity_view
from probes.hd_video import CheckedVideo, compatible_preview
from probes.post_accepted_overlay_audit import _canonical, _frame, _image, _mask
from probes.regression_profile_stage import sha
from probes.run_bucket_regression import verify_files
from probes.run_regression import atomic_json


MEAN_ARRAYS = ('source_times', 'translations', 'visible', 'background', 'image', 'censored')


def freeze_contract(prepared, means, admitted):
    """Copy decisions and authenticate table metadata, not source pixel contents.

    Complete table collection/fingerprints and all12 source-before-query closure
    remain mandatory outer-runner responsibilities. Both artwork tables are
    required even for a clean case, whose decisions must all be empty.
    """
    if (set(means) != {'a', 'b'} or set(admitted) != set(range(121))
            or any(type(index) is not int for index in admitted)):
        raise ValueError('both artwork tables and complete all121 decisions required')
    tables, decisions, bindings = dict(means), {}, {}
    for art, table in tables.items():
        ids = tuple(i for i in range(49) if prepared.identities[i] == art)
        if (not isinstance(table, ObservedContextMeans) or table.drawing_id != art
                or table.source_ids != ids
                or table.source_fingerprints != tuple(prepared.fit['source_hashes'][str(i)] for i in ids)
                or table.screen_shape != tuple(prepared.source.screen_shape)
                or table.local_shape != tuple(prepared.source.local_shape)
                or table.source_times.tolist() != [i/24 for i in ids]
                or not np.array_equal(table.translations,
                    np.array([prepared.matrices[i][:2, 2] for i in ids], np.int64))
                or table.outside_known is not prepared.fit['outside_known'][art]):
            raise ValueError('mean artwork, original hashes, clock, geometry or exterior contract differs')
        bindings[art] = {name: array_sha(getattr(table, name)) for name in MEAN_ARRAYS}
    for index in range(121):
        if not isinstance(admitted[index], (set, frozenset)):
            raise ValueError('per-frame admitted keys must be explicit sets')
        keys = frozenset(admitted[index])
        art = prepared.identities[index*24//60]
        allowed = sum(1 << sid for sid in tables[art].source_ids)
        for key in keys:
            if (not isinstance(key, tuple) or len(key) != 4
                    or any(type(bit) is not int or bit < 0 or bit & ~allowed for bit in key[:2])
                    or any(type(flag) is not bool for flag in key[2:])
                    or any((bits != 0 if exterior else bits == 0)
                        for bits, exterior in zip(key[:2], key[2:], strict=True))
                    or any(key[2:]) and not tables[art].outside_known):
                raise ValueError('exact same-art source-bit/exterior admission key required')
        if keys and (prepared.clean_confirmed or index % 5 == 0):
            raise ValueError('clean cases and coincident originals require empty decisions')
        decisions[index] = keys
    return tables, decisions, bindings


def expected_fill(packet, table, admitted, *, clean, anchor):
    """Recount the complete eligible mask independently of the overlay helper."""
    view = packet.accepted
    if clean or anchor or not admitted:
        return None, np.zeros(view.supported.shape, bool)
    pair = table.compose_pair(packet.source, view.background, view.position,
        unoccluded=view.unoccluded)
    possible = ~view.supported & view.unoccluded & pair.query.available & pair.held.available
    mask = np.zeros(possible.shape, bool)
    if possible.any():
        q, h = pair.query, pair.held
        keys = np.column_stack((q.source_bits[possible], h.source_bits[possible],
            q.exterior[possible], h.exterior[possible])).astype(np.uint64)
        keys[keys[:, 2] != 0, 0] = 0
        keys[keys[:, 3] != 0, 1] = 0
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        hits = np.array([(int(row[0]), int(row[1]), bool(row[2]), bool(row[3])) in admitted
            for row in unique], bool)
        mask[possible] = hits[inverse]
    return pair, mask


def check_result(value, packet, pair, expected, *, clean, anchor):
    view = packet.accepted
    shape = view.supported.shape
    if (not isinstance(value, ContextualCompositeResult) or not _image(value.image, shape)
            or not _mask(value.supported, shape) or not _mask(value.applied, shape)
            or not np.array_equal(value.applied, expected)
            or not np.array_equal(value.supported, view.supported | expected)
            or not same_bytes(value.image[~expected], view.image[~expected])
            or expected.any() and (clean or anchor or pair is None
                or not same_bytes(value.image[expected], pair.image[expected]))):
        raise ValueError('only the complete admitted unknown paired-mean overlay may change')
    if anchor and not same_bytes(value.image, packet.source.image):
        raise ValueError('original-anchor RGB changed')


def completion_failures(reports):
    """Keep the unchanged dual-baseline four-code gates; no empirical guarantee."""
    failed = []
    for key, report in sorted(reports.items()):
        counts = ('added_pixel_occurrences', 'added_nonzero_error', 'added_bad',
            'added_source_anchor_occurrences', 'added_intermediate_occurrences')
        if (report['status'] != 'complete' or type(report['regression_detected']) is not bool
                or any(type(report[n]) is not int or report[n] < 0 for n in counts)
                or report['added_source_anchor_occurrences'] != 0
                or report['added_intermediate_occurrences'] != report['added_pixel_occurrences']
                or report['added_nonzero_error'] > report['added_pixel_occurrences']
                or report['added_all_zero_error'] is not (report['added_nonzero_error'] == 0)
                or report['added_bad'] > report['added_nonzero_error']
                or report['condition'] == 'clean' and report['added_pixel_occurrences'] != 0
                or report['regression_policy'] != REGRESSION_POLICY
                or any(report[name] != value for name, value in combined_regression_status(
                    report['baseline_comparison'], report['reference_comparison']).items())):
            raise ValueError('complete paired-mean quality/count contract differs')
        if report['regression_detected']:
            failed.append(key)
    return failed


def audit_paired_mean_case(prepared, frames, candidate, means, admitted, output, *, key,
                           corpus_sha256, policy, video=False):
    """Consume all121 accepted V26 pairs, exporting even ordinary quality failures.

    Candidate callbacks receive only the authenticated source-only identity
    packet. Mean tables and decisions are source-only constructor dependencies.
    Replaying the unchanged mean estimator is a numerical equality check, not
    an independent proof of grain reliability or a new estimator implementation.
    """
    output = Path(output).resolve()
    if (not isinstance(prepared, PreparedAcceptedContext) or not callable(candidate)
            or type(video) is not bool or output.exists() or not isinstance(policy, dict)
            or not isinstance(corpus_sha256, str) or len(corpus_sha256) != 64
            or any(c not in '0123456789abcdef' for c in corpus_sha256)):
        raise ValueError('prepared V26 sources, callback, fresh output and fixed policy required')
    policy = json.loads(json.dumps(policy, allow_nan=False))
    fit = _plain(prepared.fit)
    if key != fit['scene_id']+'-'+fit['condition'] or prepared.clean_confirmed is not (fit['condition'] == 'clean'):
        raise ValueError('accepted case identity or clean declaration differs')
    caller_tables, decisions, mean_hashes = freeze_contract(prepared, means, admitted)
    # The callback may retain its own table objects. Constructor copies keep
    # transient callback mutations from changing the referee's expectations.
    tables = {art: replace(table) for art, table in caller_tables.items()}
    verify_files(prepared.input_bindings)
    output.mkdir(parents=True)
    (output/'maps').mkdir()
    canonical_files = _canonical(prepared, output)
    height, width = prepared.source.screen_shape
    totals, reference_totals = Counter(), Counter()
    rows, anchors = [], []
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
                raise ValueError('accepted V26 stream has extra output frames')
            view = _frame(frame, index, prepared)
            packet = _identity_view(packet, frame, prepared)
            pair, expected = expected_fill(packet, tables[view.drawing_id], decisions[index],
                clean=prepared.clean_confirmed, anchor=frame.coincident_original)
            before = {name: array_sha(getattr(view, name))
                for name in ('image', 'supported', 'background', 'unoccluded', 'position')}
            result = candidate(packet)
            if (observation_fingerprint(packet.source) != packet.source_fingerprint
                    or any(array_sha(getattr(view, name)) != digest for name, digest in before.items())):
                raise ValueError('candidate modified immutable accepted or source inputs')
            check_result(result, packet, pair, expected,
                clean=prepared.clean_confirmed, anchor=frame.coincident_original)
            current, supported, applied = result.image, result.supported, result.applied
            if frame.source_changed:
                anchors.append(dict(source_id=view.source_id, original_exact=True))
                if video:
                    writers['original'].write(rgb8(frame.original_rgb))
            error = np.abs(current-frame.oracle).max(-1)
            baseline_error = np.abs(frame.baseline_rgb-frame.oracle).max(-1)
            counts = pair_counts(error, baseline_error, supported, frame.baseline_supported)
            ref = pair_counts(error, frame.accepted_error, supported, view.supported)
            totals.update(counts); reference_totals.update(ref)
            added, nonzero = int(applied.sum()), int((applied & (error != 0)).sum())
            added_maximum = float(error[applied].max()) if added else None
            map_path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=error, known=supported)
            maximum = float(error[supported].max()) if supported.any() else None
            rows.append(dict(output_index=index, source_id=view.source_id, drawing_id=view.drawing_id,
                query_translation=view.position.tolist(), current_sha256=array_sha(current),
                support_sha256=array_sha(supported), baseline_sha256=array_sha(frame.baseline_rgb),
                baseline_support_sha256=array_sha(frame.baseline_supported), current_max=maximum,
                added_pixels=added, added_nonzero=nonzero, added_max_error=added_maximum,
                added_bad=int((applied & (error > REGRESSION_POLICY['error_threshold'])).sum()),
                coincident_original=frame.coincident_original,
                admitted_key_count=len(decisions[index]), accepted_sha256=array_sha(view.image),
                accepted_support_sha256=array_sha(view.supported),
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
                        (width+12, 'CURRENT TRIAL (60fps); red = unresolved')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
        if len(rows) != 121 or [row['source_id'] for row in anchors] != list(range(49)):
            raise ValueError('accepted V26 stream ended before all121 outputs and49 originals')
    freeze_contract(prepared, caller_tables, decisions)
    if any(array_sha(getattr(caller_tables[art], name)) != digest
            for art, bound in mean_hashes.items() for name, digest in bound.items()):
        raise ValueError('source mean tables changed during native evaluation')
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4'))
        for name, row in exports.items()}
    for name, image in zip(('original', 'oracle', 'result'), worst_images or (), strict=False):
        if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
            raise RuntimeError('failed to save diagnostic image')
    added_total = sum(row['added_pixels'] for row in rows)
    added_nonzero = sum(row['added_nonzero'] for row in rows)
    maxima = [row['added_max_error'] for row in rows if row['added_max_error'] is not None]
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression',
        corpus_sha256=corpus_sha256, fixture_kwargs=fit['fixture_kwargs'], source_hashes=fit['source_hashes'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        canonical_files=canonical_files, frames=rows, source_anchors=anchors,
        baseline_comparison=dict(totals), reference_comparison=dict(reference_totals),
        regression_policy=REGRESSION_POLICY, **combined_regression_status(totals, reference_totals),
        full_render_supported=totals['current_unknown'] == 0, worst=worst,
        added_pixel_occurrences=added_total, added_nonzero_error=added_nonzero,
        added_bad=sum(row['added_bad'] for row in rows), added_all_zero_error=added_nonzero == 0,
        added_max_error=max(maxima) if maxima else None, added_source_anchor_occurrences=0,
        added_intermediate_occurrences=added_total, accepted_supported_output_exact=True,
        clean_pixels_and_support_unchanged=True, canonical_coefficients_unchanged=True,
        canonical_state_scope='unchanged historical accepted labels; mean evidence is not alpha',
        all49_original_sources_verified=True, all121_accepted_frames_consumed=True,
        source_replay=_plain(prepared.source_report), candidate_received_only_identity_view=True,
        full_admitted_unknown_mask_recounted=True, paired_estimator_output_bits_verified=True,
        source_mean_array_hashes=mean_hashes, exports=exports, previews=previews, policy=policy,
        limitations=['Global all12 V26, source-table and frozen admission closure is the outer runner contract.',
            'Supplied background, visibility, artwork identity, integer geometry and held screen residual.',
            'Retrospective empirical grain calibration is not a probability or artifact-free guarantee.',
            'Nonzero grain errors are reported, not called exact; unchanged four-code quality gates apply.'])
    completion_failures({key: report})
    verify_files(prepared.input_bindings)
    atomic_json(output/'report.json', report, exclusive=True)
    verify_case_outputs(output, report, video_requested=video)
    return report
