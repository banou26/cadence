"""Guarded accepted V25 replay with a separate original-only identity view.

The outer runner must authenticate the entire independently accepted V25 pack
and complete ``prepare_trial_case`` before entering this one-case iterator.
This module does not admit, evaluate or launch a new candidate.
"""
from collections.abc import Mapping
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from cadence.clean_opaque_components import CleanOpaqueComponentResult
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation, _readonly
from probes.accepted_context_stream import (
    CandidateContextView, PreparedAcceptedContext, _plain, iter_accepted_context)
from probes.audit_null_component_regression import apply_after_reference, same_bytes
from probes.audit_occupancy_graph import array_sha
from probes.audit_regression import validate_reference_metadata
from probes.audit_v15_scenes import inside
from probes.post_accepted_overlay_audit import _frame, _result
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_opaque_component_trial import opaque_candidate


@dataclass(frozen=True, slots=True)
class IdentityCandidateView:
    """Candidate data only; never attach a referee packet or target capability."""

    accepted: CandidateContextView
    source: CompositeObservation
    source_fingerprint: str


def _reference(item, bindings, prepared):
    path, report = item
    path = Path(path).resolve()
    validate_reference_metadata(report, _plain(prepared.fit))
    if (bindings.get(str(path)) != sha(path) or read(path) != report
            or report.get('status') != 'complete'
            or report.get('source_hashes') != dict(prepared.fit['source_hashes'])
            or report.get('fixture_kwargs') != _plain(prepared.fit['fixture_kwargs'])
            or len(report.get('frames', [])) != 121):
        raise ValueError('bound complete accepted V25 reference required')
    local = {str(path): bindings[str(path)]}
    for index, frame in enumerate(report['frames']):
        item = frame['error_map']
        target = inside(item['path'], path.parent)
        if frame['output_index'] != index or bindings.get(str(target)) != item['sha256']:
            raise ValueError('complete ordered V25 error-map bindings required')
        local[str(target)] = item['sha256']
    verify_files(local)
    return path, json.loads(json.dumps(report, allow_nan=False)), local


def _source(prepared, frame):
    view = frame.candidate
    source = prepared.source.source_observation(view.source_id)
    fingerprint = prepared.fit['source_hashes'][str(view.source_id)]
    if (type(source) is not CompositeObservation
            or source.source_id != view.source_id or source.drawing_id != view.drawing_id
            or source.time != view.source_id/24 or source.time != frame.source_time
            or observation_fingerprint(source) != fingerprint
            or not same_bytes(source.image, frame.original_rgb)
            or not same_bytes(source.local_to_screen, prepared.matrices[view.source_id])
            or source.known_opaque.any() or source.known_transparent.any()):
        raise ValueError('held original clock, art, geometry, labels or fingerprint differs')
    # Reconstruct the ordinary source type to expose only its immutable fields.
    source = CompositeObservation(source.source_id, source.drawing_id, source.time,
        source.image, source.background, source.local_to_screen, source.unoccluded,
        source.known_opaque, source.known_transparent)
    return source, fingerprint


def iter_accepted_opaque(prepared, referee, references, *, reference_bindings,
                         proposals, opaque_bindings, v25_reference):
    """Yield ``(AcceptedContextFrame, IdentityCandidateView)`` after V25 guards.

    ``prepared``, ``proposals`` and ``opaque_bindings`` are the unmodified
    outputs of ``prepare_trial_case`` (ten complete original-only passes).
    ``references`` contains the V16/V21/V23/V24 case pairs. ``v25_reference``
    is its independently accepted V25 ``(path, report)`` pair, whose full
    report/map bindings must also occur in ``reference_bindings``.

    The complete all-twelve acceptance and producer closure belongs to the
    caller. Exhaust the iterator: its final file and completeness checks are
    mandatory before declaring success. A partial iteration is not a receipt.
    """
    if (not isinstance(prepared, PreparedAcceptedContext)
            or not isinstance(reference_bindings, Mapping)
            or not isinstance(opaque_bindings, Mapping) or not opaque_bindings
            or not isinstance(proposals, Mapping) or set(proposals) != {'a', 'b'}
            or any(type(item) is not CleanOpaqueComponentResult for item in proposals.values())
            or any(value.flags.writeable for item in proposals.values()
                for value in item.to_arrays().values())):
        raise ValueError('prepared original replay, immutable opaque proposals and bound references required')
    proposals, bound_opaque = dict(proposals), dict(opaque_bindings)
    bound_references = dict(reference_bindings)
    verify_files(prepared.input_bindings)
    verify_files(bound_opaque)
    path, report, local_bindings = _reference(v25_reference, bound_references, prepared)
    candidate = opaque_candidate(proposals, clean_confirmed=prepared.clean_confirmed)
    frames = iter_accepted_context(prepared, referee, references,
        reference_bindings=bound_references)
    count, original_ids, held_source, fingerprint = 0, [], None, None
    for index, frame in enumerate(frames):
        if index >= 121:
            raise ValueError('accepted V24 stream has extra output frames')
        view = _frame(frame, index, prepared)
        if frame.source_changed:
            held_source, fingerprint = _source(prepared, frame)
            original_ids.append(view.source_id)
        if (held_source.source_id != view.source_id
                or not same_bytes(held_source.image, frame.original_rgb)):
            raise ValueError('held original differs within its accepted source interval')
        result = candidate(view)
        _result(result, view, clean=prepared.clean_confirmed)
        error = np.abs(result.image-frame.oracle).max(-1)
        row = report['frames'][index]
        if (row['accepted_sha256'] != array_sha(view.image)
                or row['accepted_support_sha256'] != array_sha(view.supported)
                or row['added_pixels'] != int(result.applied.sum())
                or row['coincident_original'] is not frame.coincident_original):
            raise ValueError('accepted V25 incoming frame or added support differs')
        apply_after_reference(index, view.source_id, view.drawing_id, view.position,
            result.image, result.supported, frame.baseline_rgb, frame.baseline_supported,
            row, lambda: None, accepted_error=error, reference_path=path)
        updated = replace(frame,
            candidate=replace(view, image=_readonly(result.image), supported=_readonly(result.supported)),
            accepted_error=_readonly(error))
        _frame(updated, index, prepared)
        count += 1
        yield updated, IdentityCandidateView(updated.candidate, held_source, fingerprint)
    if count != 121 or original_ids != list(range(49)):
        raise ValueError('accepted V25 replay requires all121 outputs and all49 originals')
    verify_files(local_bindings)
    verify_files(bound_opaque)
    verify_files(prepared.input_bindings)
