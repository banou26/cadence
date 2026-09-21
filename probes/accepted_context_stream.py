"""Explicit V16 -> V21 -> V23 -> V24 replay, without an evaluator or candidate.

The outer runner must first verify the complete twelve-case native/independent
V24 acceptance closure. A source-only fit marker is not native acceptance.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from cadence.contextual_composite import ContextualCompositeResult, overlay_contextual_composite
from cadence.inverse_drawing import CompositeObservation, _readonly
from cadence.null_component_overlay import overlay_clean_null_prior
from cadence.singleton_context_overlay import overlay_singleton_context
from probes.audit_bucket_regression import apply_exact_bucket_fill
from probes.audit_null_component_regression import (
    apply_after_reference, replay_buckets, same_bytes, verify_preservation)
from probes.audit_regression import (
    load_context, replay_context_sources, restore_frame, validate_reference_metadata)
from probes.audit_v15_scenes import compose, geometry, inside, load_arrays
from probes.probe_v15_multiscene import SourceOnlyCase
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import verify_case_sources as verify_prior_sources
from probes.run_singleton_context_regression import case_metadata
from probes.v15_scene_pipeline import SceneStream, observation_hash


REFERENCE_STAGES = ('v16', 'v21', 'v23', 'v24')


def _immutable(value):
    if isinstance(value, np.ndarray):
        return _readonly(value)
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_immutable(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class PreparedAcceptedContext:
    source: object
    fit: object
    drawings: object
    states: object
    contexts: object
    buckets: object
    prior: object
    matrices: np.ndarray
    identities: tuple
    clean_confirmed: bool
    clean_provenance: str | None
    source_report: object
    input_bindings: object


@dataclass(frozen=True, slots=True)
class CandidateContextView:
    """Only this view may cross the future candidate callback boundary."""
    output_index: int
    source_id: int
    drawing_id: str
    position: np.ndarray
    image: np.ndarray
    supported: np.ndarray
    background: np.ndarray
    unoccluded: np.ndarray


@dataclass(frozen=True, slots=True)
class AcceptedContextFrame:
    """Referee-side packet. Never pass this entire object to a candidate."""
    candidate: CandidateContextView
    original_rgb: np.ndarray
    oracle: np.ndarray
    baseline_rgb: np.ndarray
    baseline_supported: np.ndarray
    accepted_error: np.ndarray
    source_changed: bool
    source_time: float
    coincident_original: bool


def prepare_accepted_context(row, source_facade):
    """Replay all inherited sources without receiving any target capability.

    ``row`` is the verified V24 eight-item case tuple. Its full global closure
    and native acceptance remain outer-runner responsibilities.
    """
    if len(row) != 8 or any(hasattr(source_facade, name) for name in ('truth', 'render', 'background_at')):
        raise ValueError('verified eight-item case and restricted source facade required')
    context_path, context_meta, prior_path, prior_meta, bucket_path, bucket_meta, base_path, fit = row
    context_path, prior_path, bucket_path, base_path = map(Path,
        (context_path, prior_path, bucket_path, base_path))
    local_bindings = {}
    for path, meta in ((context_path, context_meta), (prior_path, prior_meta),
                       (bucket_path, bucket_meta), (base_path, fit)):
        local_bindings[str(path.resolve())] = sha(path)
        if read(path) != meta:
            raise ValueError('source case metadata differs from verified archive')
    for item in fit['files'].values():
        target = inside(item['path'], base_path.parent)
        local_bindings[str(target)] = item['sha256']
    verify_files(local_bindings)
    if context_meta != case_metadata(context_meta['key'], prior_path, prior_meta,
            bucket_path, bucket_meta, base_path, fit):
        raise ValueError('V24 case differs from inherited source contract')
    expected_ids = tuple(range(49))
    identities = tuple(source_facade.drawing_id_at_source(i) for i in expected_ids)
    if (tuple(source_facade.source_ids) != expected_ids or set(source_facade.drawing_ids) != {'a', 'b'}
            or {str(i): art for i, art in enumerate(identities)} != context_meta['source_roster']
            or set(fit['source_hashes']) != {str(i) for i in expected_ids}
            or tuple(source_facade.local_shape) != tuple(fit['local_shape'])
            or tuple(source_facade.screen_shape) != tuple(fit['screen_shape'])):
        raise ValueError('complete source/art roster or native geometry differs')
    matrices, calls = {}, dict.fromkeys(expected_ids, 0)
    expected_hashes = dict(fit['source_hashes'])

    def original(source_id):
        if type(source_id) is not int or source_id not in calls:
            raise ValueError('bound original source ID required')
        raw = source_facade.source_observation(source_id)
        obs = raw if isinstance(raw, CompositeObservation) else CompositeObservation(**vars(raw))
        if (obs.source_id != source_id or obs.drawing_id != identities[source_id]
                or obs.time != source_id/24 or observation_hash(obs) != expected_hashes[str(source_id)]):
            raise ValueError('original identity, clock or fingerprint differs')
        matrices[source_id] = obs.local_to_screen
        calls[source_id] += 1
        return obs

    facade = SourceOnlyCase(expected_ids, ('a', 'b'), tuple(source_facade.local_shape),
        tuple(source_facade.screen_shape), original, lambda i: identities[i])
    prior, source_report = verify_prior_sources(prior_path, prior_meta, base_path, fit, facade)
    drawings, states = load_arrays(base_path, fit)
    contexts = load_context(base_path, fit)
    stream = SceneStream(facade)
    stream.freeze()
    if {str(i): value for i, value in stream.expected.items()} != fit['source_hashes']:
        raise ValueError('complete original freeze differs from accepted source archive')
    buckets = replay_buckets(bucket_path, bucket_meta, drawings['current'], stream)
    stream.verify()
    confirmed, provenance = context_meta['clean_confirmed'], context_meta['clean_provenance']
    if (type(confirmed) is not bool or confirmed is not bucket_meta['independent_clean_confirmed']
            or confirmed is not (fit['condition'] == 'clean')
            or any(bucket.zero_noise_confirmed is not confirmed
                or bucket.zero_noise_provenance != provenance for bucket in buckets.values())):
        raise ValueError('replayed clean provenance differs from accepted metadata')
    replay_context_sources(facade, fit, contexts, identities)
    if set(matrices) != set(expected_ids) or set(calls.values()) != {7}:
        raise ValueError('all49 originals require complete seven-pass inherited replay')
    verify_files(local_bindings)
    report = dict(source_report, inherited_original_passes=7,
        all_original_clocks_and_hashes_verified=True, target_capability_received=False)
    return PreparedAcceptedContext(facade, _immutable(fit), _immutable(drawings), _immutable(states),
        _immutable(contexts), _immutable(buckets), _immutable(prior),
        _readonly(np.stack([matrices[i] for i in expected_ids])), identities,
        confirmed, provenance, _immutable(report), _immutable(local_bindings))


def _references(references, bindings, fit):
    if set(references) != set(REFERENCE_STAGES):
        raise ValueError('V16, V21, V23 and accepted V24 references are required')
    frozen, local = {}, {}
    for stage in REFERENCE_STAGES:
        path, report = references[stage]
        path = Path(path).resolve()
        validate_reference_metadata(report, _plain(fit))
        if (bindings.get(str(path)) != sha(path) or read(path) != report
                or report.get('status') != 'complete' or len(report.get('frames', [])) != 121
                or report.get('source_hashes') != dict(fit['source_hashes'])
                or report.get('fixture_kwargs') != _plain(fit['fixture_kwargs'])):
            raise ValueError('bound accepted reference report or source identity differs')
        local[str(path)] = bindings[str(path)]
        for index, frame in enumerate(report['frames']):
            item = frame['error_map']
            target = inside(item['path'], path.parent)
            if frame['output_index'] != index or bindings.get(str(target)) != item['sha256']:
                raise ValueError('complete ordered reference map binding required')
            local[str(target)] = item['sha256']
        frozen[stage] = path, json.loads(json.dumps(report))
    verify_files(local)
    return frozen, local


def _predict(prepared, stage, identity, position, background, visible, front_p, front_a):
    image, known = compose(prepared.drawings[stage][identity], position, background,
        front_p, front_a, prepared.fit['outside_known'][identity])
    if stage == 'current':
        matrix = np.eye(3)
        matrix[:2, 2] = position
        result = overlay_contextual_composite(image, known, prepared.contexts[identity],
            background, matrix, unoccluded=visible)
        return result.image, result.supported
    return image, known


def iter_accepted_context(prepared, referee, references, *, reference_bindings):
    """Yield only fully guarded accepted frames; perform no candidate or scoring.

    ``referee`` supplies the native ``_occluder``, ``background_at`` and clean
    ``render`` APIs. It is never stored in or exposed by CandidateContextView.
    References/bindings must come from the outer runner's fully verified and
    independently accepted V24 closure, not merely a source-only fit marker.
    """
    if not isinstance(prepared, PreparedAcceptedContext):
        raise ValueError('complete inherited source preparation required')
    verify_files(prepared.input_bindings)
    refs, local_bindings = _references(references, reference_bindings, prepared.fit)
    front_p, front_a = referee._occluder
    visibility = front_a == 0
    held = None
    for index in range(121):
        source_id, identity, position = geometry(index, prepared.matrices, prepared.identities)
        changed = source_id != held
        if changed:
            held = source_id
            source = prepared.source.source_observation(source_id)
            source_fit = {stage: _predict(prepared, stage, identity,
                prepared.matrices[source_id][:2, 2], source.background, source.unoccluded,
                front_p, front_a) for stage in prepared.drawings}
            source_truth = referee.render(source.time)
            grain = source.image.astype(np.float64)-source_truth
            if prepared.clean_confirmed and not same_bytes(source.image, source_truth):
                raise ValueError('clean declaration fails native original audit')
            if any(not same_bytes(restore_frame(image, image, source.image), source.image)
                   for image, _ in source_fit.values()):
                raise ValueError('original restoration anchor differs')
        background = referee.background_at(index/60)
        query = {stage: _predict(prepared, stage, identity, position, background,
            visibility, front_p, front_a) for stage in prepared.drawings}
        rendered = {stage: restore_frame(value[0], source_fit[stage][0], source.image)
            for stage, value in query.items()}
        known = {stage: value[1] & source_fit[stage][1] for stage, value in query.items()}
        clean = referee.render(index/60)
        oracle = np.clip(clean.astype(np.float64)+grain, 0, 255).astype(np.float32)
        matrix = np.eye(3)
        matrix[:2, 2] = position

        def guarded(stage, image, supported, callback):
            path, report = refs[stage]
            return apply_after_reference(index, source_id, identity, position,
                image, supported, rendered['baseline'], known['baseline'],
                report['frames'][index], callback, accepted_error=np.abs(image-oracle).max(-1),
                reference_path=path)

        def bucket_fill():
            exact = prepared.buckets[identity].query(background, matrix, unoccluded=visibility)
            image, supported, applied = apply_exact_bucket_fill(rendered['current'], known['current'],
                source.image, exact, clean_confirmed=prepared.clean_confirmed)
            return ContextualCompositeResult(image, supported, applied, {})

        bucket = guarded('v16', rendered['current'], known['current'], bucket_fill)
        verify_preservation(bucket.image, bucket.supported, bucket.applied,
            rendered['current'], known['current'], clean=prepared.clean_confirmed)
        prior = guarded('v21', bucket.image, bucket.supported,
            lambda: overlay_clean_null_prior(bucket.image, bucket.supported, prepared.prior[identity],
                background, matrix, unoccluded=visibility, clean_confirmed=prepared.clean_confirmed,
                shape_prior_enabled=True))
        verify_preservation(prior.image, prior.supported, prior.applied,
            bucket.image, bucket.supported, clean=prepared.clean_confirmed)
        current = guarded('v23', prior.image, prior.supported,
            lambda: overlay_singleton_context(prior.image, prior.supported, prepared.buckets[identity],
                background, matrix, drawing_id=identity, unoccluded=visibility,
                clean_confirmed=prepared.clean_confirmed, clean_provenance=prepared.clean_provenance,
                singleton_enabled=True))
        verify_preservation(current.image, current.supported, current.applied,
            prior.image, prior.supported, clean=prepared.clean_confirmed)
        guarded('v24', current.image, current.supported, lambda: None)
        coincident = index % 5 == 0
        if coincident and not same_bytes(current.image, source.image):
            raise ValueError('coincident original source RGB changed')
        view = CandidateContextView(index, source_id, identity, _readonly(position),
            _readonly(current.image), _readonly(current.supported),
            _readonly(background), _readonly(visibility))
        yield AcceptedContextFrame(view, _readonly(source.image), _readonly(oracle),
            _readonly(rendered['baseline']), _readonly(known['baseline']),
            _readonly(np.abs(current.image-oracle).max(-1)), changed, float(source.time), coincident)
    verify_files(local_bindings)
    verify_files(prepared.input_bindings)
