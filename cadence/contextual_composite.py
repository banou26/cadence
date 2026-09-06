"""Exact clean composite evidence without claiming an identifiable RGBA layer.

For fixed artwork, I=P+(1-alpha)*B. Constant observed B and I determine the
composite at that same B even when P and alpha remain individually ambiguous.
This branch requires independent zero-noise confirmation; exact-looking source
pixels alone never establish the absence of stationary or correlated grain.
"""
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .drawing_recovery import _shape
from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly


ARRAY_FIELDS = ('count', 'first_source', 'first_background', 'first_image',
                'same_background', 'same_image')
DEFAULT_MINIMUM_VIEWS = InverseConfig().minimum_views


def observation_fingerprint(observation):
    """Match the existing native original-observation archive hash format."""
    if not isinstance(observation, CompositeObservation):
        raise ValueError('CompositeObservation required for source replay')
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(source_id=int(observation.source_id),
        drawing_id=observation.drawing_id, time=float(observation.time)), sort_keys=True).encode('ascii'))
    for name in ('image', 'background', 'unoccluded', 'local_to_screen', 'known_opaque', 'known_transparent'):
        value = np.ascontiguousarray(getattr(observation, name))
        digest.update(name.encode('ascii'))
        digest.update(value.dtype.str.encode('ascii'))
        digest.update(str(value.shape).encode('ascii'))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _settings(confirmed, provenance, minimum_views):
    if not isinstance(confirmed, bool):
        raise ValueError('explicit boolean independent zero-noise confirmation required')
    if provenance is not None and (not isinstance(provenance, str) or not provenance.strip()):
        raise ValueError('zero-noise provenance must be a nonempty string or None')
    if confirmed and provenance is None:
        raise ValueError('independent zero-noise confirmation requires provenance')
    if (isinstance(minimum_views, (bool, np.bool_)) or not isinstance(minimum_views, (int, np.integer))
            or minimum_views < 1):
        raise ValueError('positive integer minimum_views required')
    return int(minimum_views)


def _slices(matrix, shape, screen_shape):
    matrix = np.asarray(matrix)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('finite 3x3 source-to-screen transform required')
    dx, dy = _translation(matrix)
    h, w = shape
    sh, sw = screen_shape
    x0, x1, y0, y1 = max(0, -dx), min(w, sw-dx), max(0, -dy), min(h, sh-dy)
    if x1 <= x0 or y1 <= y0:
        return None
    return np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]


def _same_pixels(first, second):
    return np.all(first.view(np.uint32) == second.view(np.uint32), axis=-1)


@dataclass(frozen=True)
class ContextualCompositeResult:
    image: np.ndarray
    supported: np.ndarray
    applied: np.ndarray
    report: dict


@dataclass(frozen=True)
class ContextualCompositeEvidence:
    drawing_id: str
    source_ids: tuple
    source_fingerprints: tuple
    count: np.ndarray
    first_source: np.ndarray
    first_background: np.ndarray
    first_image: np.ndarray
    same_background: np.ndarray
    same_image: np.ndarray
    zero_noise_confirmed: bool = False
    zero_noise_provenance: str | None = None
    minimum_views: int = DEFAULT_MINIMUM_VIEWS

    def __post_init__(self):
        minimum = _settings(self.zero_noise_confirmed, self.zero_noise_provenance, self.minimum_views)
        ids, fingerprints = tuple(self.source_ids), tuple(self.source_fingerprints)
        if (not isinstance(self.drawing_id, str) or not self.drawing_id or not ids
                or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                       or not 0 <= i <= np.iinfo(np.int64).max for i in ids)
                or any(a >= b for a, b in zip(ids, ids[1:])) or len(fingerprints) != len(ids)
                or any(not isinstance(h, str) or len(h) != 64
                       or any(c not in '0123456789abcdef' for c in h) for h in fingerprints)):
            raise ValueError('one drawing and complete chronological source fingerprints required')
        arrays = {name: np.asarray(getattr(self, name)) for name in ARRAY_FIELDS}
        count = arrays['count']
        if count.ndim != 2 or min(count.shape) < 1 or count.dtype != np.int64:
            raise ValueError('nonempty int64 canonical count array required')
        shape = count.shape
        first = arrays['first_source']
        observed = count > 0
        if ((count < 0).any() or (count > len(ids)).any() or first.shape != shape or first.dtype != np.int64
                or np.any(first[~observed] != -1) or not np.isin(first[observed], ids).all()):
            raise ValueError('source coverage and first-source indices are inconsistent')
        for name in ('first_background', 'first_image'):
            value = arrays[name]
            if (value.shape != (*shape, 3) or value.dtype != np.float32 or not np.isfinite(value).all()
                    or (value < 0).any() or (value > 255).any() or np.any(value[~observed] != 0)):
                raise ValueError('bounded float32 first source B/I arrays required')
        for name in ('same_background', 'same_image'):
            if arrays[name].shape != shape or arrays[name].dtype != np.bool_ or arrays[name][~observed].any():
                raise ValueError('boolean observed consistency maps required')
        object.__setattr__(self, 'source_ids', tuple(map(int, ids)))
        object.__setattr__(self, 'source_fingerprints', fingerprints)
        object.__setattr__(self, 'minimum_views', minimum)
        for name, value in arrays.items():
            object.__setattr__(self, name, _readonly(value))

    @property
    def shape(self):
        return self.count.shape

    def to_arrays(self):
        """Six immutable NPZ-ready source-evidence arrays, never fitted P/alpha."""
        return {name: getattr(self, name) for name in ARRAY_FIELDS}

    def summary(self):
        observed = self.count > 0
        consistent = (self.count >= self.minimum_views) & self.same_background & self.same_image
        return dict(schema='exact_clean_contextual_composite_v1', drawing_id=self.drawing_id,
            shape=list(self.shape), source_ids=list(self.source_ids),
            source_fingerprints=list(self.source_fingerprints),
            zero_noise_confirmed=self.zero_noise_confirmed, zero_noise_provenance=self.zero_noise_provenance,
            minimum_views=self.minimum_views, observed_pixels=int(observed.sum()),
            never_observed_pixels=int((~observed).sum()),
            inconsistent_background_pixels=int(np.count_nonzero(observed & ~self.same_background)),
            inconsistent_image_pixels=int(np.count_nonzero(observed & ~self.same_image)),
            consistent_source_pixels=int(consistent.sum()),
            eligible_clean_pixels=int(consistent.sum()) if self.zero_noise_confirmed else 0,
            equality='float32 bit-exact BGR; no tolerance, rounding, interpolation or averaging',
            scope='contextual composite RGB only; no recovered alpha or context-independent foreground',
            zero_noise_inferred_from_constancy=False, supplied_opacity_labels_used=False,
            retained_source_images=0,
            evidence_bytes=sum(getattr(self, name).nbytes for name in ARRAY_FIELDS),
            limitations=['Independent zero-noise confirmation and supplied correct geometry/background/visibility are prerequisites.',
                'Repeated finite sources do not prove the unchanged-art model beyond those observations.',
                'Artifact restoration requires externally verified NPZ/metadata hashes; metadata alone does not authenticate evidence.'])

    @classmethod
    def from_arrays(cls, arrays, metadata):
        """Restore externally hash-verified NPZ fields plus summary() JSON."""
        if (not isinstance(arrays, dict) or set(arrays) != set(ARRAY_FIELDS)
                or not isinstance(metadata, dict) or metadata.get('schema') != 'exact_clean_contextual_composite_v1'):
            raise ValueError('matching contextual evidence arrays and metadata schema required')
        required = ('drawing_id', 'source_ids', 'source_fingerprints', 'zero_noise_confirmed',
                    'zero_noise_provenance', 'minimum_views', 'shape')
        if any(name not in metadata for name in required):
            raise ValueError('complete contextual evidence metadata required')
        result = cls(**{name: metadata[name] for name in required if name != 'shape'}, **arrays)
        if list(result.shape) != list(metadata['shape']):
            raise ValueError('metadata canvas differs from source evidence')
        return result

    def verify_source(self, observation):
        if not isinstance(observation, CompositeObservation) or observation.drawing_id != self.drawing_id:
            raise ValueError('same drawing CompositeObservation required for replay')
        try:
            index = self.source_ids.index(observation.source_id)
        except ValueError as error:
            raise ValueError('source was not part of the contextual evidence') from error
        if observation_fingerprint(observation) != self.source_fingerprints[index]:
            raise ValueError('source pixels, context or registration changed after evidence freeze')

    def verify_sources(self, observations):
        """Recompute and byte-check the entire source-only evidence once."""
        replay = fit_contextual_composite(observations, self.shape,
            zero_noise_confirmed=self.zero_noise_confirmed, zero_noise_provenance=self.zero_noise_provenance,
            minimum_views=self.minimum_views)
        if (replay.drawing_id != self.drawing_id or replay.source_ids != self.source_ids
                or replay.source_fingerprints != self.source_fingerprints
                or any(getattr(replay, key).tobytes() != getattr(self, key).tobytes() for key in ARRAY_FIELDS)):
            raise ValueError('complete contextual source evidence did not reproduce')

    def query(self, background, matrix, *, unoccluded):
        """Return screen RGB only on exact-context, observed, clean support.

        Visibility must independently exclude even partially covering higher
        layers. Pixels outside this drawing's observed canonical canvas remain
        unsupported. No support is carried from a different query or source.
        """
        background, visible = np.asarray(background), np.asarray(unoccluded)
        if (background.ndim != 3 or background.shape[-1] != 3 or min(background.shape[:2]) < 1
                or background.dtype != np.float32 or visible.shape != background.shape[:2]
                or visible.dtype != np.bool_ or not np.isfinite(background).all()
                or (background < 0).any() or (background > 255).any()):
            raise ValueError('bounded float32 screen BGR and independent boolean visibility required')
        selection = _slices(matrix, self.shape, visible.shape)
        image, supported = np.zeros_like(background), np.zeros(visible.shape, bool)
        if self.zero_noise_confirmed and selection is not None:
            local, screen = selection
            accepted = ((self.count[local] >= self.minimum_views) & self.same_background[local]
                & self.same_image[local] & visible[screen]
                & _same_pixels(self.first_background[local], background[screen]))
            image[screen][accepted] = self.first_image[local][accepted]
            supported[screen] = accepted
        mask = _readonly(supported)
        return ContextualCompositeResult(_readonly(image), mask, mask,
            dict(scope='exact clean contextual composite RGB, not RGBA',
                zero_noise_confirmed=self.zero_noise_confirmed, supported_pixels=int(supported.sum()),
                unsupported_pixels=int((~supported).sum()), reconstructed_alpha=False,
                independently_required_visibility=True))


def fit_contextual_composite(observations, shape, *, zero_noise_confirmed=False,
                            zero_noise_provenance=None, minimum_views=DEFAULT_MINIMUM_VIEWS):
    """Stream one artwork's original sources; never infer a clean flag from RGB."""
    minimum_views = _settings(zero_noise_confirmed, zero_noise_provenance, minimum_views)
    shape = _shape(shape)
    count = np.zeros(shape, np.int64)
    first_source = np.full(shape, -1, np.int64)
    first_b, first_i = np.zeros((*shape, 3), np.float32), np.zeros((*shape, 3), np.float32)
    same_b, same_i = np.ones(shape, bool), np.ones(shape, bool)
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
        if selection is not None:
            local, screen = selection
            eligible = observation.unoccluded[screen]
            counts = count[local]
            previous = eligible & (counts > 0)
            fresh = eligible & ~previous
            for first, same, values in ((first_b, same_b, observation.background[screen]),
                                        (first_i, same_i, observation.image[screen])):
                target = first[local]
                same[local][previous] &= _same_pixels(target[previous], values[previous])
                target[fresh] = values[fresh]
            first_source[local][fresh] = observation.source_id
            counts[eligible] += 1
        del observation
    if not source_ids:
        raise ValueError('at least one source observation required')
    same_b[count == 0] = False
    same_i[count == 0] = False
    return ContextualCompositeEvidence(identity, tuple(source_ids), tuple(fingerprints), count,
        first_source, first_b, first_i, same_b, same_i, zero_noise_confirmed,
        zero_noise_provenance, minimum_views)


def overlay_contextual_composite(base_rgb, base_supported, evidence, background, matrix, *, unoccluded):
    """Fill only unsupported pixels after ordinary front compositing.

    Call independently for both held-source and query composites before the
    caller constructs/restores source residuals. This helper does not retime,
    resample or blend artwork; existing supported pixels are always untouched.
    An abstention returns the original base arrays without copying or editing.
    """
    if not isinstance(evidence, ContextualCompositeEvidence):
        raise ValueError('contextual composite evidence required')
    image, supported = np.asarray(base_rgb), np.asarray(base_supported)
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype not in (np.float32, np.float64)
            or not np.isfinite(image).all() or supported.shape != image.shape[:2]
            or supported.dtype != np.bool_ or np.shape(background) != image.shape):
        raise ValueError('finite floating base RGB and same-screen boolean support required')
    query = evidence.query(background, matrix, unoccluded=unoccluded)
    applied = query.supported & ~supported
    report = dict(query.report, applied_pixels=int(applied.sum()),
        originally_supported_pixels_untouched=True, original_base_arrays_edited=False,
        source_residual_handling='caller must compose held-source and query separately before residual restoration')
    if not applied.any():
        return ContextualCompositeResult(image, supported, _readonly(applied), report)
    result, known = image.copy(), supported.copy()
    result[applied] = query.image[applied]
    known[applied] = True
    return ContextualCompositeResult(_readonly(result), _readonly(known), _readonly(applied), report)
