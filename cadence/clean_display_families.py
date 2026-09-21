"""Exact sets of clean source equations, separate from source multiplicity.

These are equation-family identities, not feasible coefficient sets, inferred
opacity, display guarantees or admitted output support.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType

import numpy as np

from .contextual_composite import observation_fingerprint
from .inverse_drawing import CompositeObservation, _readonly
from .observed_context_means import _extent, _shape, _translation


NOT_CANDIDATE, UNSEEN, OBSERVED, DISABLED = range(4)
DEFAULT_MAXIMUM_PIXELS = 4_194_304
DEFAULT_MAXIMUM_CANDIDATE_SAMPLES = 67_108_864


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name+' must be a positive integer')
    return value


def _array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(value.dtype.str.encode()+str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _roster(expected):
    if not isinstance(expected, Mapping) or not 1 <= len(expected) <= 64:
        raise ValueError('complete nonempty same-art source fingerprint mapping required')
    result = dict(expected)
    if any(type(sid) is not int or not 0 <= sid < 64 or not isinstance(value, str)
            or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
            for sid, value in result.items()):
        raise ValueError('source IDs in [0,63] and lowercase SHA256 fingerprints required')
    return dict(sorted(result.items()))


def _families(source_equations):
    """Canonicalize exact finite sets; no probabilistic or digest-only keys."""
    seen = (source_equations >= 0).any(axis=0)
    labels = np.full(source_equations.shape[1], -1, np.int32)
    ordered = np.sort(source_equations[:, seen].T, axis=1)
    if len(ordered):
        duplicate = ordered[:, 1:] == ordered[:, :-1]
        ordered[:, 1:][duplicate] = -1
        ordered.sort(axis=1)
        unique, inverse = np.unique(ordered, axis=0, return_inverse=True)
        labels[seen] = inverse
    else:
        unique = np.empty((0, source_equations.shape[0]), np.int32)
    counts = (unique >= 0).sum(axis=1, dtype=np.int64)
    offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum(counts, dtype=np.int64)))
    return labels, offsets, unique[unique >= 0], np.bincount(labels[seen], minlength=len(unique))


@dataclass(frozen=True)
class CleanDisplayFamilies:
    """Immutable source grouping evidence, with copied report metadata."""
    _arrays: object
    _report_json: str

    @property
    def report(self):
        return json.loads(self._report_json)

    def to_arrays(self):
        return dict(self._arrays)


def collect_clean_display_families(observations, local_shape, *, drawing_id,
                                  expected_fingerprints, candidate_mask,
                                  zero_noise_confirmed=False, zero_noise_provenance=None,
                                  maximum_pixels=DEFAULT_MAXIMUM_PIXELS,
                                  maximum_candidate_samples=DEFAULT_MAXIMUM_CANDIDATE_SAMPLES):
    """Group candidate texels by their exact set of visible original B/I pairs.

    A repeated equation contributes one deterministic constraint, regardless of
    its source count/order. Each source-to-equation assignment remains separate.
    Clipped channels and signed zeros are retained verbatim, not discarded or
    interpreted as linear equalities. The caller independently binds the clean
    declaration, complete same-art roster, geometry and canonical candidate mask.

    Nonclean calls validate every original but return DISABLED candidate states
    without collecting equation or visibility evidence. Resource limits refuse
    a complete call rather than sampling texels or original frames.
    """
    try:
        shape = _shape(local_shape)
    except TypeError as error:
        raise ValueError('two positive integer canonical dimensions required') from error
    maximum_pixels = _positive(maximum_pixels, 'maximum_pixels')
    maximum_candidate_samples = _positive(maximum_candidate_samples, 'maximum_candidate_samples')
    expected = _roster(expected_fingerprints)
    ids = tuple(expected)
    candidate = np.asarray(candidate_mask)
    if (not isinstance(drawing_id, str) or not drawing_id
            or np.prod(shape, dtype=object) > min(maximum_pixels, np.iinfo(np.int32).max)
            or candidate.dtype != bool or candidate.shape != shape):
        raise ValueError('one artwork, bounded canonical shape and matching boolean candidate mask required')
    if (type(zero_noise_confirmed) is not bool
            or zero_noise_provenance is not None and (not isinstance(zero_noise_provenance, str)
                or not zero_noise_provenance.strip())
            or zero_noise_confirmed and zero_noise_provenance is None):
        raise ValueError('independent boolean clean declaration and nonempty provenance required')
    candidate = candidate.copy()
    flat = np.flatnonzero(candidate).astype(np.int64)
    if len(ids)*len(flat) > min(maximum_candidate_samples, np.iinfo(np.int32).max):
        raise ValueError('complete source/candidate population exceeds explicit resource limit')
    source_equations = np.full((len(ids), len(flat)), -1, np.int32)
    lookup = np.full(shape, -1, np.int32)
    lookup.ravel()[flat] = np.arange(len(flat), dtype=np.int32)
    equation_blocks, times, translations, screen_shape = [], [], [], None
    provisional_count = 0
    for index, obs in enumerate(observations):
        if (index >= len(ids) or not isinstance(obs, CompositeObservation)
                or obs.drawing_id != drawing_id or int(obs.source_id) != ids[index]
                or observation_fingerprint(obs) != expected[ids[index]]):
            raise ValueError('complete chronological same-art original roster/fingerprint differs')
        if (obs.known_opaque.any() or obs.known_transparent.any()
                or times and obs.time <= times[-1]):
            raise ValueError('unlabelled originals and strictly chronological source times required')
        position = _translation(obs.local_to_screen)
        if screen_shape is None:
            screen_shape = obs.image.shape[:2]
        if obs.image.shape[:2] != screen_shape:
            raise ValueError('one source screen shape required')
        times.append(float(obs.time))
        translations.append(position)
        if not zero_noise_confirmed:
            continue
        selection = _extent(position, shape, screen_shape)
        if selection is None:
            continue
        local, screen = selection
        visible = candidate[local] & obs.unoccluded[screen]
        if not visible.any():
            continue
        background = np.ascontiguousarray(obs.background[screen][visible]).view(np.uint32)
        image = np.ascontiguousarray(obs.image[screen][visible]).view(np.uint32)
        unique, inverse = np.unique(np.concatenate((background, image), axis=1),
            axis=0, return_inverse=True)
        equation_blocks.append(unique)
        source_equations[index, lookup[local][visible]] = inverse+provisional_count
        provisional_count += len(unique)
    if len(times) != len(ids):
        raise ValueError('missing original from complete bound same-art roster')
    if equation_blocks:
        equations, global_ids = np.unique(np.concatenate(equation_blocks), axis=0, return_inverse=True)
        visible = source_equations >= 0
        source_equations[visible] = global_ids[source_equations[visible]]
    else:
        equations = np.empty((0, 6), np.uint32)
    family, offsets, family_equations, family_pixels = _families(source_equations)
    visible = source_equations >= 0
    count = visible.sum(axis=0, dtype=np.uint8)
    source_bits = np.zeros(len(flat), np.uint64)
    for index, sid in enumerate(ids):
        source_bits[visible[index]] |= np.uint64(1) << np.uint64(sid)
    state = np.full(shape, NOT_CANDIDATE, np.uint8)
    state.ravel()[flat] = np.where(count != 0, OBSERVED, UNSEEN) if zero_noise_confirmed else DISABLED
    family_map = np.full(shape, -1, np.int32)
    family_map.ravel()[flat] = family
    image_values = np.ascontiguousarray(equations[:, 3:]).view(np.float32)
    arrays = dict(candidate_mask=candidate, candidate_flat_indices=flat, state=state,
        family_id=family_map, equation_bits=equations,
        equation_clipped_channels=(image_values == 0) | (image_values == 255),
        family_offsets=offsets, family_equation_ids=family_equations,
        family_pixel_count=family_pixels, source_equation_ids=source_equations,
        source_membership_bits=source_bits, observation_count=count,
        source_ids=np.asarray(ids, np.int64), source_times=np.asarray(times, np.float64),
        translations=np.asarray(translations, np.int64))
    report = dict(schema='clean_display_equation_families_v1', drawing_id=drawing_id,
        local_shape=list(shape), screen_shape=list(screen_shape), source_ids=list(ids),
        source_hashes={str(sid): value for sid, value in expected.items()},
        all_expected_originals_verified=True, zero_noise_confirmed=zero_noise_confirmed,
        zero_noise_provenance=zero_noise_provenance, collection_enabled=zero_noise_confirmed,
        source_visibility_evidence_collected=zero_noise_confirmed,
        candidate_pixels=len(flat), observed_candidate_pixels=int((count != 0).sum()),
        unseen_candidate_pixels=int((count == 0).sum()) if zero_noise_confirmed else 0,
        disabled_candidate_pixels=len(flat) if not zero_noise_confirmed else 0,
        visible_source_occurrences=int(count.sum()), distinct_equations=len(equations),
        families=len(offsets)-1, total_family_equations=len(family_equations),
        candidate_mask_sha256=_array_sha(candidate), maximum_pixels=maximum_pixels,
        maximum_candidate_samples=maximum_candidate_samples,
        retained_array_bytes=sum(value.nbytes for value in arrays.values()),
        state_codes=dict(not_candidate=NOT_CANDIDATE, unseen=UNSEEN, observed=OBSERVED, disabled=DISABLED),
        deterministic_equations_use_multiplicity=False, equation_identity_uses_hash_only=False,
        inferred_support=False, feasible_family_compiled=False, opacity_identified=False,
        source_target_opacity_labels_used=False, native_query_access=False,
        limitations=['Caller independently binds complete scene/art roster, clean declaration, geometry and candidate mask.',
            'Family equality is identical observed B/I equation sets, not shared artwork, material or coefficients.',
            'Clipped channels and float32 composition/storage rounding still need a separately justified constraint compiler.',
            'Source-ID membership is independent of equation-set identity; duplicate observations are not independent constraints.',
            'No feasible model, nonemptiness, output interval, grain rule or native support is inferred.'])
    return CleanDisplayFamilies(MappingProxyType({name: _readonly(value) for name, value in arrays.items()}),
        json.dumps(report, sort_keys=True, allow_nan=False))
