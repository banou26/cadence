"""Independent entrance controls with supplied, exactly visible opaque crops.

This fixture does not infer geometry, masks or drawing identity. Recovery inputs
are the masked source crops, not complete oracle artwork. Unobserved canonical
pixels stay unknown even when their placeholder RGB/alpha storage is zero.
"""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from cadence.inverse_drawing import InverseDrawing, _readonly
from eval.decomposition_fixture import OracleLayers


def _paste(array, matrix, shape):
    if (not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
        raise ValueError('fixture placement must be an exact integer translation')
    tx, ty = matrix[:2, 2].astype(int)
    result = np.zeros((*shape, *array.shape[2:]), array.dtype)
    x0, x1 = max(0, tx), min(shape[1], tx + array.shape[1])
    y0, y1 = max(0, ty), min(shape[0], ty + array.shape[0])
    if x0 < x1 and y0 < y1:
        result[y0:y1, x0:x1] = array[y0-ty:y1-ty, x0-tx:x1-tx]
    return result


@dataclass(frozen=True)
class EntryObservation:
    source_id: int
    drawing_id: str
    time: float
    image: np.ndarray
    local_to_screen: np.ndarray
    visible_premultiplied: np.ndarray
    visible_alpha: np.ndarray
    visible_support: np.ndarray
    canonical_in_view: np.ndarray
    canonical_visible: np.ndarray
    provenance: str = 'supplied exact visible opaque source crops; no automatic segmentation'

    def __post_init__(self):
        for name in ('image', 'local_to_screen', 'visible_premultiplied', 'visible_alpha',
                     'visible_support', 'canonical_in_view', 'canonical_visible'):
            object.__setattr__(self, name, _readonly(getattr(self, name)))


def recover_visible_crops(observations, local_shape):
    """Copy only observed samples; later same-art samples may fill missing pixels."""
    grouped = {}
    for observation in observations:
        grouped.setdefault(observation.drawing_id, []).append(observation)
    result = {}
    for identity, views in grouped.items():
        pixels = np.zeros((*local_shape, 3), np.float32)
        alpha = np.zeros(local_shape, np.float32)
        count = np.zeros(local_shape, np.int32)
        for observation in views:
            yy, xx = np.nonzero(observation.canonical_visible)
            tx, ty = observation.local_to_screen[:2, 2].astype(int)
            observed_p = observation.visible_premultiplied[yy+ty, xx+tx]
            observed_a = observation.visible_alpha[yy+ty, xx+tx]
            previous = count[yy, xx] > 0
            if (not np.array_equal(pixels[yy[previous], xx[previous]], observed_p[previous])
                    or not np.array_equal(alpha[yy[previous], xx[previous]], observed_a[previous])):
                raise ValueError('same-drawing supplied samples contradict each other')
            pixels[yy, xx], alpha[yy, xx] = observed_p, observed_a
            count[yy, xx] += 1
        supported = count > 0
        report = dict(drawing_id=identity, source_ids=[view.source_id for view in views],
            solver=dict(converged=True, method='exact copy of supplied visible P and opaque alpha; no fit'),
            global_observability=dict(status='full_rank',
                method='identity observation equations for explicitly supplied P/alpha on supported pixels only',
                active_size=int(4*supported.sum()), inactive_size=int(4*(~supported).sum())),
            supported_pixels=int(supported.sum()), never_observed_pixels=int((~supported).sum()),
            support_semantics='union of supplied visible crops, including future same-drawing observations',
            limitations=['Geometry, opaque crop support, drawing identities and layer pixels are supplied.',
                         'Canonical exterior is declared transparent; unobserved interior is unknown.',
                         'Full oracle artwork is not read by visible-crop recovery.'])
        result[identity] = InverseDrawing(identity, _readonly(pixels), _readonly(alpha),
            _readonly(supported), _readonly(count), _readonly(supported.astype(np.float64)), True, report)
    return MappingProxyType(result)


class EntryTruth:
    """Evaluation only: direct integer composition, independent of any selector."""

    screen_shape = (12, 20)
    local_shape = (6, 10)
    source_fps = 24.

    def __init__(self, source_matrices, drawing_ids, occluder):
        self.source_matrices = _readonly(source_matrices)
        self.source_drawing_ids = tuple(drawing_ids)
        self.occluder = occluder
        y, x = np.indices(self.screen_shape)
        self.background = _readonly(np.stack((40+x*2, 60+y*3, 80+x+y), axis=2).astype(np.float32))
        artwork = {}
        for index, identity in enumerate(dict.fromkeys(drawing_ids)):
            colors = ((40, 110, 220), (210, 100, 45), (70, 190, 100))
            art = np.broadcast_to(np.array(colors[index], np.float32), (*self.local_shape, 3)).copy()
            art[index+1, :] = (15+index*5, 20, 25)
            art[:, index+1] = (25, 35+index*10, 45)
            art[0, 0] = (235, 220-index*40, 60+index*70)
            artwork[identity] = _readonly(art)
        self.premultiplied = MappingProxyType(artwork)
        self.alpha = MappingProxyType({identity: _readonly(np.ones(self.local_shape, np.float32)) for identity in artwork})

    def _phase(self, time):
        if not np.isfinite(time) or not 0 <= time <= 2/24:
            raise ValueError('time must be within the closed source interval')
        position = float(time)*24
        lower = min(2, int(np.floor(position+1e-12)))
        return lower, min(2, lower+1), position-lower

    def local_to_screen(self, time):
        lower, upper, fraction = self._phase(time)
        result = np.eye(3)
        result[:2, 2] = np.rint((1-fraction)*self.source_matrices[lower,:2,2]
                                +fraction*self.source_matrices[upper,:2,2])
        return result

    def drawing_id_at(self, time):
        return self.source_drawing_ids[self._phase(time)[0]]

    def layers_at(self, time, drawing_id=None):
        matrix = self.local_to_screen(time)
        identity = self.drawing_id_at(time) if drawing_id is None else drawing_id
        front_a = np.zeros(self.screen_shape, np.float32)
        if self.occluder == 'static':
            front_a[:,14:18] = 1
        elif self.occluder == 'moving':
            left = int(np.rint(22-10*time*24))
            front_a[:,max(0,left):min(self.screen_shape[1],left+2)] = 1
        front_p = front_a[...,None]*np.array([135.,145.,150.], np.float32)
        return OracleLayers(self.background, _paste(self.premultiplied[identity], matrix, self.screen_shape),
            _paste(self.alpha[identity], matrix, self.screen_shape), _readonly(front_p), _readonly(front_a),
            _readonly(matrix), identity)

    def render(self, time, drawing_id=None):
        layers = self.layers_at(time, drawing_id)
        under = layers.target_premultiplied+(1-layers.target_alpha[...,None])*layers.background
        return layers.occluder_premultiplied+(1-layers.occluder_alpha[...,None])*under


@dataclass(frozen=True)
class EntryVisibilityCase:
    name: str
    source_matrices: np.ndarray
    source_drawing_ids: tuple
    observations: tuple
    drawings: object
    truth: EntryTruth
    query_expected_action: str
    query_expected_drawing: str | None
    screen_shape: tuple = (12, 20)
    local_shape: tuple = (6, 10)
    source_fps: float = 24.
    source_ids: tuple = (0, 1, 2)
    query_output_index: int = 1
    query_output_rate: float = 60.

    @property
    def times(self):
        return _readonly(np.arange(3, dtype=np.float64)/24)

    @property
    def drawing_ids(self):
        return tuple(self.drawings)

    @property
    def query_time(self):
        return self.query_output_index/self.query_output_rate

    def _index(self, index):
        if not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_)) or index not in self.source_ids:
            raise ValueError('source ID must be 0, 1 or 2')
        return int(index)

    def source_local_to_screen(self, index):
        return self.source_matrices[self._index(index)]

    def drawing_id_at_source(self, index):
        return self.source_drawing_ids[self._index(index)]

    def source_observation(self, index):
        return self.observations[self._index(index)]


def _case(name, drawing_ids, occluder, action, expected_identity):
    matrices = np.repeat(np.eye(3)[None], 3, axis=0)
    matrices[:,:2,2] = [[18,3], [14,3], [10,3]]
    matrices = _readonly(matrices)
    truth, observations = EntryTruth(matrices, drawing_ids, occluder), []
    for index, identity in enumerate(drawing_ids):
        context = truth.layers_at(index/24)
        tx, ty = matrices[index,:2,2].astype(int)
        yy, xx = np.indices(truth.local_shape)
        in_view = (xx+tx>=0)&(xx+tx<truth.screen_shape[1])&(yy+ty>=0)&(yy+ty<truth.screen_shape[0])
        visible = np.zeros(truth.local_shape, bool)
        visible[in_view] = context.occluder_alpha[(yy+ty)[in_view],(xx+tx)[in_view]] == 0
        screen_support = _paste(visible, matrices[index], truth.screen_shape)
        observations.append(EntryObservation(index, identity, index/24, truth.render(index/24), matrices[index],
            np.where(screen_support[...,None],context.target_premultiplied,0),
            np.where(screen_support,context.target_alpha,0), screen_support, in_view, visible))
    observations = tuple(observations)
    drawings = recover_visible_crops(observations, truth.local_shape)
    return EntryVisibilityCase(name, matrices, tuple(drawing_ids), observations, drawings, truth, action, expected_identity)


def make_entry_visibility_suite():
    definitions = [('same_drawing_future_completion', ('a','a','a'), 'none', 'held', 'a'),
                   ('next_drawing_fallback', ('a','b','b'), 'none', 'next', 'b'),
                   ('neither_supported', ('a','b','c'), 'static', 'unknown', None),
                   ('occluder_hides_unknown', ('a','b','c'), 'moving', 'held', 'a')]
    return {name: _case(name, identities, occluder, action, expected) for name,identities,occluder,action,expected in definitions}
