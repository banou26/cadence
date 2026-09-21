"""Replay accepted V26 identity support before exposing a new candidate view.

The caller authenticates all twelve accepted cases and supplies the unchanged,
fully guarded V25 iterator. This module has no loader, candidate policy or launch.
"""
from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from cadence.inverse_drawing import _readonly
from probes.accepted_context_stream import PreparedAcceptedContext, _plain
from probes.accepted_opaque_stream import IdentityCandidateView
from probes.audit_null_component_regression import apply_after_reference
from probes.audit_occupancy_graph import array_sha
from probes.audit_regression import validate_reference_metadata
from probes.audit_v15_scenes import inside
from probes.composite_identity_audit import _identity_view, _result
from probes.post_accepted_overlay_audit import _frame
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_composite_identity_trial import identity_candidate


def _reference(item, bindings, prepared):
    path, report = item
    path = Path(path).resolve()
    validate_reference_metadata(report, _plain(prepared.fit))
    if (bindings.get(str(path)) != sha(path) or read(path) != report
            or report.get('status') != 'complete'
            or report.get('source_hashes') != dict(prepared.fit['source_hashes'])
            or report.get('fixture_kwargs') != _plain(prepared.fit['fixture_kwargs'])
            or len(report.get('frames', [])) != 121):
        raise ValueError('bound complete accepted V26 reference required')
    local = {str(path): bindings[str(path)]}
    for index, row in enumerate(report['frames']):
        item = row['error_map']
        target = inside(item['path'], path.parent)
        if row['output_index'] != index or bindings.get(str(target)) != item['sha256']:
            raise ValueError('complete ordered V26 error-map bindings required')
        local[str(target)] = item['sha256']
    verify_files(local)
    return path, json.loads(json.dumps(report, allow_nan=False)), local


def iter_accepted_identity(prepared, v25_pairs, *, v26_reference, reference_bindings):
    """Yield guarded V26 referee frames and separate source-only candidate views.

    ``v25_pairs`` must be ``iter_accepted_opaque`` after its caller's complete
    accepted/source preflight. ``v26_reference`` is the independently accepted
    case (path, report) pair, fully present in ``reference_bindings``. This
    one-case adapter does not independently establish that all12 acceptance.

    Exhaust the iterator before publishing success: the upstream completeness
    and final file checks run only then. No next-stage callback is invoked here.
    """
    if not isinstance(prepared, PreparedAcceptedContext) or not isinstance(reference_bindings, Mapping):
        raise ValueError('prepared original replay and bound V26 reference required')
    verify_files(prepared.input_bindings)
    path, report, local = _reference(v26_reference, dict(reference_bindings), prepared)
    count, source_ids = 0, []
    for index, (frame, packet) in enumerate(v25_pairs):
        if index >= 121:
            raise ValueError('accepted V25 iterator has extra frames')
        view = _frame(frame, index, prepared)
        packet = _identity_view(packet, frame, prepared)
        row = report['frames'][index]
        if (row['accepted_sha256'] != array_sha(view.image)
                or row['accepted_support_sha256'] != array_sha(view.supported)
                or row['coincident_original'] is not frame.coincident_original):
            raise ValueError('V26 incoming V25 RGB, support or original clock differs')
        result = identity_candidate(packet)
        _result(result, packet, anchor=frame.coincident_original)
        error = np.abs(result.image-frame.oracle).max(-1)
        added = int(result.applied.sum())
        if (type(row['added_pixels']) is not int or row['added_pixels'] != added
                or type(row['added_nonzero']) is not int or row['added_nonzero'] != 0
                or np.any(error[result.applied] != 0)
                or row['added_max_error'] != (0. if added else None)):
            raise ValueError('accepted V26 additions must reproduce exact zero-error support')
        apply_after_reference(index, view.source_id, view.drawing_id, view.position,
            result.image, result.supported, frame.baseline_rgb, frame.baseline_supported,
            row, lambda: None, accepted_error=error, reference_path=path)
        updated = replace(frame,
            candidate=replace(view, image=_readonly(result.image), supported=_readonly(result.supported)),
            accepted_error=_readonly(error))
        _frame(updated, index, prepared)
        next_packet = IdentityCandidateView(updated.candidate, packet.source, packet.source_fingerprint)
        _identity_view(next_packet, updated, prepared)
        if frame.source_changed:
            source_ids.append(view.source_id)
        count += 1
        yield updated, next_packet
    if count != 121 or source_ids != list(range(49)):
        raise ValueError('accepted V26 replay requires all121 frames and all49 originals')
    verify_files(local)
    verify_files(prepared.input_bindings)
