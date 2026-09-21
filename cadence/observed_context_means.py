"""Observed same-context means and paired residuals, without admission claims.

Availability means that both required composites were observed, not that their
means estimate grain-free artwork accurately. No native renderer uses this API.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .contextual_composite import observation_fingerprint
from .inverse_drawing import CompositeObservation, _readonly


def _position(value):
    value = np.asarray(value)
    if (value.shape != (2,) or value.dtype.kind not in 'fiu'
            or not np.isfinite(value).all()
            or any(int(v) != v or not -(1 << 63) <= int(v) < (1 << 63) for v in value)):
        raise ValueError('two exact int64-range translation coordinates required')
    return np.array([int(v) for v in value], np.int64)


def _translation(matrix):
    matrix = np.asarray(matrix)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])):
        raise ValueError('translation-only source transform required')
    return _position(matrix[:2, 2])


def _shape(value):
    if (len(value) != 2 or any(isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, np.integer)) or v < 1 for v in value)):
        raise ValueError('two positive integer dimensions required')
    return tuple(int(v) for v in value)


def _extent(position, local_shape, screen_shape):
    dx, dy = map(int, position)
    h, w = local_shape
    sh, sw = screen_shape
    x0, x1 = max(0, -dx), min(w, sw-dx)
    y0, y1 = max(0, -dy), min(h, sh-dy)
    if x0 >= x1 or y0 >= y1:
        return None
    return np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]


def _rgb(value, shape):
    return (isinstance(value, np.ndarray) and value.dtype == np.float32
        and value.shape == (*shape, 3) and np.isfinite(value).all()
        and not np.any((value < 0) | (value > 255)))


def _same_bits(first, second):
    return np.all(first.view(np.uint32) == second.view(np.uint32), axis=-1)


@dataclass(frozen=True, slots=True)
class ContextMeanQuery:
    drawing_id: str
    source_ids: tuple
    source_fingerprints: tuple
    position: np.ndarray
    background: np.ndarray
    mean: np.ndarray
    source_bits: np.ndarray
    count: np.ndarray
    censored: np.ndarray
    exterior: np.ndarray
    available: np.ndarray

    def __post_init__(self):
        for name in ('position', 'background', 'mean', 'source_bits', 'count',
                     'censored', 'exterior', 'available'):
            object.__setattr__(self, name, _readonly(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class PairedContextMean:
    """Zero image outside ``available`` is an invalid placeholder, not support."""
    drawing_id: str
    held_source_id: int
    held_source_fingerprint: str
    query: ContextMeanQuery
    held: ContextMeanQuery
    image: np.ndarray
    available: np.ndarray
    original_preserved: np.ndarray

    def __post_init__(self):
        for name in ('image', 'available', 'original_preserved'):
            object.__setattr__(self, name, _readonly(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class ObservedContextMeans:
    drawing_id: str
    source_ids: tuple
    source_fingerprints: tuple
    source_times: np.ndarray
    translations: np.ndarray
    screen_shape: tuple
    visible: np.ndarray
    background: np.ndarray
    image: np.ndarray
    outside_known: bool
    outside_provenance: str | None
    censored: np.ndarray = field(init=False)

    def __post_init__(self):
        ids, hashes = tuple(self.source_ids), tuple(self.source_fingerprints)
        if (not isinstance(self.drawing_id, str) or not self.drawing_id or not ids
                or any(type(i) is not int or not 0 <= i < 64 for i in ids)
                or any(a >= b for a, b in zip(ids, ids[1:])) or len(hashes) != len(ids)
                or any(not isinstance(h, str) or len(h) != 64
                    or any(c not in '0123456789abcdef' for c in h) for h in hashes)):
            raise ValueError('one artwork and complete ordered uint64 source fingerprints required')
        n = len(ids)
        times, translations, visible = map(np.asarray,
            (self.source_times, self.translations, self.visible))
        if (times.dtype != np.float64 or times.shape != (n,) or not np.isfinite(times).all()
                or np.any(times[1:] <= times[:-1]) or translations.dtype != np.int64
                or translations.shape != (n, 2) or visible.dtype != bool
                or visible.ndim != 3 or visible.shape[0] != n or min(visible.shape[1:]) < 1):
            raise ValueError('chronological clocks, integer translations and canonical visibility required')
        shape = visible.shape
        for name in ('background', 'image'):
            value = getattr(self, name)
            if not _rgb(value, shape) or np.any(value[~visible] != 0):
                raise ValueError('bounded private canonical float32 data, zero outside visibility required')
        if (type(self.outside_known) is not bool
                or self.outside_provenance is not None and (not isinstance(self.outside_provenance, str)
                    or not self.outside_provenance.strip())
                or self.outside_known and self.outside_provenance is None):
            raise ValueError('explicit independent exterior declaration and provenance required')
        object.__setattr__(self, 'source_ids', ids)
        object.__setattr__(self, 'source_fingerprints', hashes)
        object.__setattr__(self, 'screen_shape', _shape(self.screen_shape))
        for name in ('source_times', 'translations', 'visible', 'background', 'image'):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        object.__setattr__(self, 'censored', _readonly(
            ((self.image == 0) | (self.image == 255)).any(-1) & self.visible))

    @property
    def local_shape(self):
        return self.visible.shape[1:]

    def query(self, background, translation, *, unoccluded):
        """Use every exact visible same-art context in chronological source order."""
        position = _position(translation)
        if (not _rgb(background, self.screen_shape) or not isinstance(unoccluded, np.ndarray)
                or unoccluded.dtype != bool or unoccluded.shape != self.screen_shape):
            raise ValueError('native bounded float32 background and boolean visibility required')
        mean = np.zeros((*self.screen_shape, 3), np.float64)
        bits = np.zeros(self.screen_shape, np.uint64)
        count = np.zeros(self.screen_shape, np.uint8)
        censored = np.zeros(self.screen_shape, bool)
        inside = np.zeros(self.screen_shape, bool)
        selection = _extent(position, self.local_shape, self.screen_shape)
        if selection is not None:
            local, screen = selection
            inside[screen] = True
            target_bits = np.ascontiguousarray(background[screen]).view(np.uint32)
            for index, sid in enumerate(self.source_ids):
                match = (self.visible[index][local] & unoccluded[screen]
                    & np.all(self.background[index][local].view(np.uint32) == target_bits, axis=-1))
                bits[screen][match] |= np.uint64(1) << np.uint64(sid)
                count[screen][match] += 1
                censored[screen] |= match & self.censored[index][local]
                mean[screen][match] += self.image[index][local][match].astype(np.float64)
        exterior = (~inside & unoccluded) if self.outside_known else np.zeros(self.screen_shape, bool)
        observed = (count != 0) & ~censored
        mean[observed] /= count[observed, None]
        mean[~observed] = 0
        mean[exterior] = background[exterior].astype(np.float64)
        return ContextMeanQuery(self.drawing_id, self.source_ids, self.source_fingerprints,
            position, background, mean, bits, count, censored, exterior, observed | exterior)

    def compose_pair(self, original, query_background, query_translation, *, unoccluded):
        """Compute Q + (I_s - H); availability is NOT a quality/admission gate."""
        if (not isinstance(original, CompositeObservation) or original.drawing_id != self.drawing_id
                or int(original.source_id) not in self.source_ids):
            raise ValueError('bound same-art held original required')
        index = self.source_ids.index(int(original.source_id))
        fingerprint = observation_fingerprint(original)
        if fingerprint != self.source_fingerprints[index]:
            raise ValueError('held original fingerprint differs from complete source evidence')
        held_position = _translation(original.local_to_screen)
        if (not np.array_equal(held_position, self.translations[index])
                or original.time != self.source_times[index]):
            raise ValueError('held source registration or clock differs')
        query = self.query(query_background, query_translation, unoccluded=unoccluded)
        held = self.query(original.background, held_position, unoccluded=original.unoccluded)
        available = query.available & held.available
        image = np.zeros((*self.screen_shape, 3), np.float32)
        image[available] = np.clip(query.mean[available]
            + (original.image[available].astype(np.float64)-held.mean[available]), 0, 255).astype(np.float32)
        # Equal numerical means do not establish cancellation of source terms.
        identical = (available & query.exterior & held.exterior
            & _same_bits(query.background, held.background))
        if np.array_equal(query.position, held.position):
            identical |= (available & ~query.exterior & ~held.exterior
                & (query.source_bits == held.source_bits) & (query.source_bits != 0))
        image[identical] = original.image[identical]
        return PairedContextMean(self.drawing_id, int(original.source_id), fingerprint,
            query, held, image, available, identical)


def collect_observed_context_means(observations, local_shape, *, drawing_id,
                                  expected_fingerprints, outside_known, outside_provenance):
    """Consume exactly the caller-bound chronological same-art original roster.

    Existing observation fingerprints bind every normalized source field.
    Positive opacity labels are refused; no fitted or target-render API is used.
    """
    local_shape = _shape(local_shape)
    if (not isinstance(expected_fingerprints, Mapping) or not expected_fingerprints
            or any(type(i) is not int or not 0 <= i < 64 for i in expected_fingerprints)):
        raise ValueError('explicit complete source-ID to fingerprint mapping required')
    expected = dict(expected_fingerprints)
    ids = tuple(sorted(expected))
    images, backgrounds, visibility, times, positions = [], [], [], [], []
    screen_shape = None
    for index, obs in enumerate(observations):
        if (index >= len(ids) or not isinstance(obs, CompositeObservation)
                or obs.drawing_id != drawing_id or int(obs.source_id) != ids[index]
                or observation_fingerprint(obs) != expected[ids[index]]):
            raise ValueError('original artwork, complete source order or fingerprint differs')
        if obs.known_opaque.any() or obs.known_transparent.any():
            raise ValueError('source-only means refuse supplied target opacity labels')
        position = _translation(obs.local_to_screen)
        if screen_shape is None:
            screen_shape = obs.image.shape[:2]
        if obs.image.shape[:2] != screen_shape:
            raise ValueError('one native source screen shape required')
        image, background = (np.zeros((*local_shape, 3), np.float32) for _ in range(2))
        visible = np.zeros(local_shape, bool)
        selection = _extent(position, local_shape, screen_shape)
        if selection is not None:
            local, screen = selection
            mask = obs.unoccluded[screen]
            visible[local] = mask
            image[local][mask] = obs.image[screen][mask]
            background[local][mask] = obs.background[screen][mask]
        images.append(image); backgrounds.append(background); visibility.append(visible)
        times.append(float(obs.time)); positions.append(position)
    if len(images) != len(ids):
        raise ValueError('missing original from complete source roster')
    return ObservedContextMeans(drawing_id, ids, tuple(expected[i] for i in ids),
        np.array(times, np.float64), np.stack(positions), screen_shape,
        np.stack(visibility), np.stack(backgrounds), np.stack(images),
        outside_known, outside_provenance)
