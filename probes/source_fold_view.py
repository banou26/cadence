"""Replay only training originals after scene-wide source exclusion.

This is an API access contract, not a Python security boundary. The private
reader may belong to a richer object; consumers must use this facade, not
introspect that reader. No target, held observation, or fitted state is read.
"""
from dataclasses import dataclass, field
from numbers import Real
import re
from types import MappingProxyType

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes.v15_scene_pipeline import observation_hash


def _source_id(value):
    return (isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_)) and value >= 0)


def _shape(value):
    shape = tuple(value)
    if len(shape) != 2 or any(not _source_id(v) or v == 0 for v in shape):
        raise ValueError('positive integer local and screen dimensions required')
    return tuple(map(int, shape))


def _observation(reader, source_id, drawings, screen_shape):
    raw = reader(source_id)
    if isinstance(raw, CompositeObservation):
        observation = raw
    else:
        observation = CompositeObservation(**{name: getattr(raw, name) for name in
            ('source_id', 'drawing_id', 'time', 'image', 'background', 'local_to_screen', 'unoccluded')},
            known_opaque=getattr(raw, 'known_opaque', None),
            known_transparent=getattr(raw, 'known_transparent', None))
    if (not _source_id(observation.source_id) or observation.source_id != source_id
            or observation.drawing_id not in drawings
            or not isinstance(observation.time, Real) or isinstance(observation.time, (bool, np.bool_))
            or not np.isfinite(observation.time) or observation.image.shape[:2] != screen_shape
            or observation.known_opaque.any() or observation.known_transparent.any()):
        raise ValueError('unseeded training source identity, time or screen shape differs')
    matrix = observation.local_to_screen
    if (not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('supplied whole-pixel translations required')
    return observation


@dataclass(frozen=True, slots=True, init=False)
class FoldSourceView:
    """Freeze training metadata without retaining the observation sequence.

    Excluded IDs must belong to the chronological absolute source roster.
    Their reader is never invoked, even to discover artwork identities. Public
    IDs and timestamps retain their upstream values; only training timestamps
    can be checked for strict chronology. Drawing IDs retain declared order,
    split into present ``drawing_ids`` and absent ``missing_drawing_ids``.

    Zero, one, or two training originals are valid metadata states, not proof
    that fitting is possible. The caller decides training sufficiency. Every
    returned original is checked against its construction-time fingerprint.
    """

    source_ids: tuple
    drawing_ids: tuple
    local_shape: tuple
    screen_shape: tuple
    excluded_source_ids: tuple
    missing_drawing_ids: tuple
    source_hashes: object
    _reader: object = field(repr=False, compare=False)
    _owners: object = field(repr=False, compare=False)
    _declared_drawings: tuple = field(repr=False)

    def __init__(self, case, excluded_source_ids):
        ids, excluded = tuple(case.source_ids), tuple(excluded_source_ids)
        if (any(not _source_id(value) for value in ids)
                or any(a >= b for a, b in zip(ids, ids[1:]))):
            raise ValueError('unique chronological absolute source IDs required')
        ids = tuple(map(int, ids))
        if (any(not _source_id(value) for value in excluded)
                or len(set(excluded)) != len(excluded) or not set(excluded) <= set(ids)):
            raise ValueError('unique excluded source IDs must belong to the declared scene')
        excluded = frozenset(map(int, excluded))
        drawings = tuple(case.drawing_ids)
        if (any(not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value)
                for value in drawings) or len(set(drawings)) != len(drawings)):
            raise ValueError('unique safe declared drawing IDs required')
        local_shape, screen_shape = _shape(case.local_shape), _shape(case.screen_shape)
        reader = case.source_observation
        if not callable(reader):
            raise ValueError('callable original source reader required')
        training = tuple(value for value in ids if value not in excluded)
        hashes, owners, previous_time = {}, {}, None
        for source_id in training:
            observation = _observation(reader, source_id, drawings, screen_shape)
            current_time = float(observation.time)
            if previous_time is not None and previous_time >= current_time:
                raise ValueError('strict chronological training source times required')
            hashes[source_id] = observation_hash(observation)
            owners[source_id] = observation.drawing_id
            previous_time = current_time
        present = set(owners.values())
        for name, value in dict(source_ids=training,
                drawing_ids=tuple(art for art in drawings if art in present),
                missing_drawing_ids=tuple(art for art in drawings if art not in present),
                excluded_source_ids=tuple(value for value in ids if value in excluded),
                local_shape=local_shape, screen_shape=screen_shape,
                source_hashes=MappingProxyType(hashes), _owners=MappingProxyType(owners),
                _declared_drawings=drawings, _reader=reader).items():
            object.__setattr__(self, name, value)

    def source_observation(self, source_id):
        """Read and authenticate one training original; reject other IDs first."""
        if not _source_id(source_id) or source_id not in self.source_hashes:
            raise ValueError('source ID is excluded or unknown to this training fold')
        source_id = int(source_id)
        observation = _observation(self._reader, source_id, self._declared_drawings, self.screen_shape)
        if observation_hash(observation) != self.source_hashes[source_id]:
            raise ValueError('training original changed after fold freeze')
        return observation

    def __call__(self, identity=None):
        """Yield chronological authenticated originals, optionally for one art."""
        if identity is not None and identity not in self.drawing_ids:
            raise ValueError('drawing identity is missing or unknown in this training fold')
        for source_id in self.source_ids:
            if identity is None or self._owners[source_id] == identity:
                yield self.source_observation(source_id)

    def verify(self):
        """Re-read every training original, including artwork not last iterated."""
        for _ in self():
            pass
