"""Bit-exact clean composite samples indexed by canonical texel and background.

An independently clean, unchanged drawing has the same composite RGB whenever
its canonical texel sees the same background bits. Other background contexts do
not invalidate that observation. This establishes contextual RGB, never alpha.
Sources are streamed into a compact sorted table, restricted to a caller-frozen
canonical candidate mask. No full source stack or per-pixel Python dict is kept.
"""
from dataclasses import dataclass, field

import numpy as np

from .contextual_composite import (ContextualCompositeResult, _same_pixels,
    _settings, _slices, observation_fingerprint)
from .drawing_recovery import _shape
from .inverse_drawing import CompositeObservation, _readonly


DEFAULT_MINIMUM_VIEWS = 2
ARRAY_FIELDS = ('candidate_mask', 'pixel_index', 'background', 'image', 'count',
                'first_source', 'same_image')
_ROW_FIELDS = ARRAY_FIELDS[1:]
_KEY_DTYPE = np.dtype([('pixel', np.int64), ('b0', np.uint32),
                       ('b1', np.uint32), ('b2', np.uint32)])
_SCHEMA = 'exact_clean_contextual_buckets_v1'


def _minimum(confirmed, provenance, minimum_views):
    value = _settings(confirmed, provenance, minimum_views)
    if value < DEFAULT_MINIMUM_VIEWS:
        raise ValueError('at least two distinct original observations per bucket required')
    return value


def _keys(pixel_index, background):
    result = np.empty(len(pixel_index), _KEY_DTYPE)
    result['pixel'] = pixel_index
    bits = np.ascontiguousarray(background).view(np.uint32)
    for channel in range(3):
        result['b'+str(channel)] = bits[:, channel]
    return result


def _lookup(keys, query):
    indices = np.searchsorted(keys, query)
    found = indices < len(keys)
    found[found] &= keys[indices[found]] == query[found]
    return indices, found


def _empty_rows():
    return dict(pixel_index=np.empty(0, np.int64),
        background=np.empty((0, 3), np.float32), image=np.empty((0, 3), np.float32),
        count=np.empty(0, np.int64), first_source=np.empty(0, np.int64),
        same_image=np.empty(0, bool))


def _insert_rows(keys, rows, new_keys, new_rows):
    # Both tables are sorted and disjoint. Linear insertion avoids repeatedly
    # sorting all previous source records as new backgrounds become visible.
    positions = np.searchsorted(keys, new_keys) + np.arange(len(new_keys))
    fresh = np.zeros(len(keys)+len(new_keys), bool)
    fresh[positions] = True
    merged_keys = np.empty(len(fresh), _KEY_DTYPE)
    merged_keys[~fresh], merged_keys[fresh] = keys, new_keys
    for name in _ROW_FIELDS:
        old, new = rows[name], new_rows[name]
        merged = np.empty((len(fresh), *old.shape[1:]), old.dtype)
        merged[~fresh], merged[fresh] = old, new
        rows[name] = merged
    return merged_keys


@dataclass(frozen=True)
class ContextualBucketEvidence:
    drawing_id: str
    source_ids: tuple
    source_fingerprints: tuple
    candidate_mask: np.ndarray
    pixel_index: np.ndarray
    background: np.ndarray
    image: np.ndarray
    count: np.ndarray
    first_source: np.ndarray
    same_image: np.ndarray
    zero_noise_confirmed: bool = False
    zero_noise_provenance: str | None = None
    minimum_views: int = DEFAULT_MINIMUM_VIEWS
    _index: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        minimum = _minimum(self.zero_noise_confirmed, self.zero_noise_provenance, self.minimum_views)
        ids, fingerprints = tuple(self.source_ids), tuple(self.source_fingerprints)
        if (not isinstance(self.drawing_id, str) or not self.drawing_id or not ids
                or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                       or not 0 <= i <= np.iinfo(np.int64).max for i in ids)
                or any(a >= b for a, b in zip(ids, ids[1:])) or len(fingerprints) != len(ids)
                or any(not isinstance(h, str) or len(h) != 64
                       or any(c not in '0123456789abcdef' for c in h) for h in fingerprints)):
            raise ValueError('one drawing and complete chronological source fingerprints required')
        arrays = {name: np.asarray(getattr(self, name)) for name in ARRAY_FIELDS}
        mask, pixels = arrays['candidate_mask'], arrays['pixel_index']
        if mask.ndim != 2 or min(mask.shape) < 1 or mask.dtype != np.bool_:
            raise ValueError('nonempty canonical boolean candidate mask required')
        if (pixels.ndim != 1 or pixels.dtype != np.int64 or (pixels < 0).any()
                or (pixels >= mask.size).any() or not mask.ravel()[pixels].all()):
            raise ValueError('int64 bucket texels within the frozen candidate mask required')
        size = len(pixels)
        for name in ('background', 'image'):
            value = arrays[name]
            if (value.shape != (size, 3) or value.dtype != np.float32
                    or not np.isfinite(value).all() or (value < 0).any() or (value > 255).any()):
                raise ValueError('bounded float32 BGR bucket background and image required')
        count, first, consistent = arrays['count'], arrays['first_source'], arrays['same_image']
        if (count.shape != (size,) or count.dtype != np.int64 or (count < 1).any()
                or (count > len(ids)).any() or first.shape != (size,) or first.dtype != np.int64
                or not np.isin(first, ids).all() or consistent.shape != (size,)
                or consistent.dtype != np.bool_ or (~consistent[count == 1]).any()):
            raise ValueError('positive bucket counts, first-source IDs and image consistency required')
        keys = _keys(pixels, arrays['background'])
        if (not np.array_equal(np.argsort(keys, kind='stable'), np.arange(size))
                or (keys[1:] == keys[:-1]).any()):
            raise ValueError('unique sorted canonical texel/background-bit buckets required')
        if size:
            starts = np.r_[0, np.flatnonzero(pixels[1:] != pixels[:-1])+1]
            if ((np.add.reduceat(count, starts) > len(ids)).any()
                    or (count > len(ids)-np.searchsorted(ids, first)).any()):
                raise ValueError('bucket counts cannot reuse an original source at one canonical texel')
        if not self.zero_noise_confirmed and size:
            raise ValueError('unconfirmed clean evidence must not retain contextual buckets')
        object.__setattr__(self, 'source_ids', tuple(map(int, ids)))
        object.__setattr__(self, 'source_fingerprints', fingerprints)
        object.__setattr__(self, 'minimum_views', minimum)
        for name, value in arrays.items():
            object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, '_index', _readonly(keys))

    @property
    def shape(self):
        return self.candidate_mask.shape

    def to_arrays(self):
        """Immutable NPZ-ready source evidence, without fitted P or alpha."""
        return {name: getattr(self, name) for name in ARRAY_FIELDS}

    def summary(self):
        eligible = self.same_image & (self.count >= self.minimum_views)
        return dict(schema=_SCHEMA, drawing_id=self.drawing_id, shape=list(self.shape),
            source_ids=list(self.source_ids), source_fingerprints=list(self.source_fingerprints),
            zero_noise_confirmed=self.zero_noise_confirmed, zero_noise_provenance=self.zero_noise_provenance,
            minimum_views=self.minimum_views, candidate_pixels=int(self.candidate_mask.sum()),
            observed_candidate_pixels=int(len(np.unique(self.pixel_index))),
            stored_buckets=len(self.pixel_index), consistent_buckets=int(self.same_image.sum()),
            eligible_buckets=int(eligible.sum()),
            eligible_candidate_pixels=int(len(np.unique(self.pixel_index[eligible]))),
            inconsistent_image_buckets=int((~self.same_image).sum()),
            original_sample_occurrences=int(self.count.sum()),
            evidence_bytes=sum(getattr(self, key).nbytes for key in ARRAY_FIELDS),
            query_index_bytes=self._index.nbytes, retained_source_images=0,
            source_collection_disabled_without_clean_contract=True,
            equality='float32 bit-exact BGR per canonical texel and exact background; no averaging or tolerance',
            scope='contextual composite RGB only; no alpha or context-independent foreground',
            zero_noise_inferred_from_constancy=False, supplied_opacity_labels_used=False,
            limitations=['Independent zero-noise confirmation and correct supplied drawing identity, geometry, background and visibility are prerequisites.',
                'Distinct background buckets do not verify the unchanged-art model outside their original observations.',
                'Candidate mask must be frozen without query-truth or output-error selection.',
                'The caller must preserve the joint held-source/query restoration contract; this helper does not restore noise.',
                'Artifact restoration requires externally verified NPZ and metadata hashes plus original-source replay.'])

    @classmethod
    def from_arrays(cls, arrays, metadata):
        """Restore externally hash-verified evidence and its complete summary."""
        if (not isinstance(arrays, dict) or set(arrays) != set(ARRAY_FIELDS)
                or not isinstance(metadata, dict) or metadata.get('schema') != _SCHEMA):
            raise ValueError('matching contextual bucket arrays and metadata schema required')
        required = ('drawing_id', 'source_ids', 'source_fingerprints', 'zero_noise_confirmed',
                    'zero_noise_provenance', 'minimum_views')
        if any(name not in metadata for name in required):
            raise ValueError('complete contextual bucket source metadata required')
        result = cls(**{name: metadata[name] for name in required}, **arrays)
        if any(metadata.get(key) != value for key, value in result.summary().items()):
            raise ValueError('metadata summary differs from contextual bucket evidence')
        return result

    def verify_source(self, observation):
        if not isinstance(observation, CompositeObservation) or observation.drawing_id != self.drawing_id:
            raise ValueError('same drawing CompositeObservation required for replay')
        try:
            index = self.source_ids.index(observation.source_id)
        except ValueError as error:
            raise ValueError('source was not part of the contextual bucket evidence') from error
        if observation_fingerprint(observation) != self.source_fingerprints[index]:
            raise ValueError('source pixels, context or registration changed after evidence freeze')

    def verify_sources(self, observations):
        """Recompute every bucket from all original sources, not sampled rows."""
        replay = fit_contextual_buckets(observations, self.shape, candidate_mask=self.candidate_mask,
            zero_noise_confirmed=self.zero_noise_confirmed, zero_noise_provenance=self.zero_noise_provenance,
            minimum_views=self.minimum_views)
        if (replay.drawing_id != self.drawing_id or replay.source_ids != self.source_ids
                or replay.source_fingerprints != self.source_fingerprints
                or any(getattr(replay, key).tobytes() != getattr(self, key).tobytes() for key in ARRAY_FIELDS)):
            raise ValueError('complete contextual bucket source evidence did not reproduce')

    def query(self, background, matrix, *, unoccluded):
        """Query the same artwork's clean composite on exact observed contexts.

        Supplied visibility must exclude even fractional coverage by higher
        layers. Missing canonical support, single views, novel backgrounds and
        inconsistent same-background samples remain unavailable. The caller
        must select the evidence for the held artwork identity before querying.
        """
        background, visible = np.asarray(background), np.asarray(unoccluded)
        if (background.ndim != 3 or background.shape[-1] != 3 or min(background.shape[:2]) < 1
                or background.dtype != np.float32 or visible.shape != background.shape[:2]
                or visible.dtype != np.bool_ or not np.isfinite(background).all()
                or (background < 0).any() or (background > 255).any()):
            raise ValueError('bounded float32 screen BGR and independent boolean visibility required')
        selection = _slices(matrix, self.shape, visible.shape)
        image, supported = np.zeros_like(background), np.zeros(visible.shape, bool)
        if self.zero_noise_confirmed and len(self.pixel_index) and selection is not None:
            local, screen = selection
            y, x = np.nonzero(self.candidate_mask[local] & visible[screen])
            pixels = (y+local[0].start)*self.shape[1]+x+local[1].start
            sy, sx = y+screen[0].start, x+screen[1].start
            indices, found = _lookup(self._index, _keys(pixels, background[sy, sx]))
            eligible = np.zeros(len(y), bool)
            eligible[found] = (self.same_image[indices[found]]
                & (self.count[indices[found]] >= self.minimum_views))
            image[sy[eligible], sx[eligible]] = self.image[indices[eligible]]
            supported[sy[eligible], sx[eligible]] = True
        mask = _readonly(supported)
        return ContextualCompositeResult(_readonly(image), mask, mask,
            dict(scope='exact clean contextual bucket RGB, not RGBA', drawing_id=self.drawing_id,
                zero_noise_confirmed=self.zero_noise_confirmed, supported_pixels=int(supported.sum()),
                unsupported_pixels=int((~supported).sum()), reconstructed_alpha=False,
                independently_required_visibility=True, restored_source_residual=False))


def fit_contextual_buckets(observations, shape, *, candidate_mask=None,
                           zero_noise_confirmed=False, zero_noise_provenance=None,
                           minimum_views=DEFAULT_MINIMUM_VIEWS):
    """Stream one drawing's originals into exact clean background buckets.

    The candidate mask must be fixed source-only, such as the complement of an
    already frozen canonical support map. False clean confirmation still hashes
    and checks all source metadata, but stores no unusable noisy buckets.
    """
    minimum_views = _minimum(zero_noise_confirmed, zero_noise_provenance, minimum_views)
    shape = _shape(shape)
    mask = np.ones(shape, bool) if candidate_mask is None else np.asarray(candidate_mask)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError('canonical boolean candidate mask with the declared shape required')
    mask = mask.copy()
    keys, rows = np.empty(0, _KEY_DTYPE), _empty_rows()
    source_ids, fingerprints, identity = [], [], None
    for observation in observations:
        if (not isinstance(observation, CompositeObservation)
                or (identity is not None and observation.drawing_id != identity)
                or (source_ids and observation.source_id <= source_ids[-1])
                or observation.source_id > np.iinfo(np.int64).max):
            raise ValueError('one drawing and strictly chronological distinct CompositeObservations required')
        identity = observation.drawing_id
        selection = _slices(observation.local_to_screen, shape, observation.image.shape[:2])
        source_ids.append(int(observation.source_id))
        fingerprints.append(observation_fingerprint(observation))
        if zero_noise_confirmed and selection is not None:
            local, screen = selection
            y, x = np.nonzero(mask[local] & observation.unoccluded[screen])
            pixels = (y+local[0].start)*shape[1]+x+local[1].start
            sy, sx = y+screen[0].start, x+screen[1].start
            background, image = observation.background[sy, sx], observation.image[sy, sx]
            incoming = _keys(pixels, background)
            indices, found = _lookup(keys, incoming)
            matched = indices[found]
            rows['count'][matched] += 1
            rows['same_image'][matched] &= _same_pixels(rows['image'][matched], image[found])
            fresh = ~found
            if fresh.any():
                size = int(fresh.sum())
                new = dict(pixel_index=pixels[fresh], background=background[fresh], image=image[fresh],
                    count=np.ones(size, np.int64), first_source=np.full(size, observation.source_id, np.int64),
                    same_image=np.ones(size, bool))
                keys = _insert_rows(keys, rows, incoming[fresh], new)
        del observation
    if not source_ids:
        raise ValueError('at least one source observation required')
    return ContextualBucketEvidence(identity, tuple(source_ids), tuple(fingerprints), mask,
        **rows, zero_noise_confirmed=zero_noise_confirmed, zero_noise_provenance=zero_noise_provenance,
        minimum_views=minimum_views)
