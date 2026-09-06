"""Supplied-geometry drawing recovery controls with an independent scene oracle.

Only ``DecompositionObservations`` is recovery input. Drawing identity, placement,
and binary support are supplied controls, not results of automatic inference.
Unlabelled pixels include occlusion, outside-canvas samples, and fractional alpha.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


SUPPORT_PROVENANCE = 'supplied geometry/support; not automatic inference'


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class DecompositionObservations:
    """Observed BGR code values and explicitly supplied same-drawing geometry.

    Transforms map canonical pixel centers to screen pixel centers. Both masks
    live on the observed screen, not the canonical canvas. Transparent support
    means confirmed target absence with full sampling support and no occlusion;
    it does not mean that the observed RGB is black. Unknown is neither mask.
    """

    frames: np.ndarray
    times: np.ndarray
    local_to_screen: np.ndarray
    visible_opaque: np.ndarray
    confirmed_transparent: np.ndarray
    drawing_ids: tuple[str, ...]
    local_shape: tuple[int, int]
    support_provenance: str = SUPPORT_PROVENANCE

    def __post_init__(self):
        frames = _readonly(self.frames, np.float32)
        times = _readonly(self.times, np.float64)
        matrices = _readonly(self.local_to_screen, np.float64)
        opaque, transparent = np.asarray(self.visible_opaque), np.asarray(self.confirmed_transparent)
        ids, shape = tuple(self.drawing_ids), tuple(self.local_shape)
        if (frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0
                or min(frames.shape[1:3]) < 1 or not np.isfinite(frames).all()
                or np.any(frames < 0) or np.any(frames > 255)):
            raise ValueError('frames must be finite N,H,W,3 BGR observations on 0..255')
        count = len(frames)
        if (times.shape != (count,) or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)):
            raise ValueError('sample times must be finite and strictly increasing')
        if (matrices.shape != (count, 3, 3) or not np.isfinite(matrices).all()
                or not np.allclose(matrices[:, 2], [0, 0, 1], atol=1e-12, rtol=0)
                or np.any(np.abs(np.linalg.det(matrices[:, :2, :2])) < 1e-8)):
            raise ValueError('local-to-screen transforms must be nonsingular affine 3x3 matrices')
        if (opaque.dtype != np.bool_ or transparent.dtype != np.bool_
                or opaque.shape != frames.shape[:3] or transparent.shape != frames.shape[:3]
                or np.any(opaque & transparent)):
            raise ValueError('disjoint boolean opaque and transparent screen support is required')
        if (len(ids) != count or any(not isinstance(value, str) or not value for value in ids)
                or len(shape) != 2 or any(not isinstance(value, (int, np.integer))
                                        or isinstance(value, (bool, np.bool_)) or value < 2 for value in shape)):
            raise ValueError('one drawing ID per observation and a positive canonical H,W are required')
        if self.support_provenance != SUPPORT_PROVENANCE:
            raise ValueError('this fixture must retain its supplied-geometry/support provenance')
        for name, value in (('frames', frames), ('times', times), ('local_to_screen', matrices),
                            ('visible_opaque', _readonly(opaque)),
                            ('confirmed_transparent', _readonly(transparent)),
                            ('drawing_ids', ids), ('local_shape', shape)):
            object.__setattr__(self, name, value)

    @property
    def unknown(self):
        return _readonly(~(self.visible_opaque | self.confirmed_transparent))

    def for_drawing(self, drawing_id):
        selected = np.array([value == drawing_id for value in self.drawing_ids])
        if not selected.any():
            raise ValueError('drawing ID is absent from this observation sequence')
        return DecompositionObservations(
            self.frames[selected], self.times[selected], self.local_to_screen[selected],
            self.visible_opaque[selected], self.confirmed_transparent[selected],
            tuple(value for value in self.drawing_ids if value == drawing_id), self.local_shape)


@dataclass(frozen=True)
class OracleLayers:
    """Evaluation-only screen-space layers; never pass this object to recovery."""

    background: np.ndarray
    target_premultiplied: np.ndarray
    target_alpha: np.ndarray
    occluder_premultiplied: np.ndarray
    occluder_alpha: np.ndarray
    local_to_screen: np.ndarray
    drawing_id: str


@dataclass(frozen=True)
class DecompositionCase:
    name: str
    observations: DecompositionObservations
    truth: 'DecompositionTruth'


def _drawing(variant):
    height, width = 80, 88
    rgb, alpha = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
    ink = (17., 23., 31.)
    if variant == 'a':
        body = np.array([[23, 26], [42, 24], [51, 39], [46, 61], [35, 66], [19, 58]], np.int32)
        head, color, staff_x, staff_top = (31, 17), (65., 170., 220.), 77, 18
    else:
        body = np.array([[30, 25], [49, 28], [57, 48], [48, 65], [26, 62], [23, 40]], np.int32)
        head, color, staff_x, staff_top = (39, 16), (180., 110., 55.), 74, 13
    cv2.fillPoly(alpha, [body], 1.)
    cv2.fillPoly(rgb, [body], color)
    cv2.polylines(rgb, [body], True, ink, 1)
    cv2.circle(alpha, head, 11, 1., -1)
    cv2.circle(rgb, head, 11, (160., 200., 235.), -1)
    cv2.circle(rgb, head, 11, ink, 1)
    cv2.line(rgb, (head[0] - 5, head[1] - 2), (head[0] - 2, head[1] - 2), ink, 2)
    cv2.line(rgb, (head[0] + 3, head[1] + 3), (head[0] + 7, head[1] + 1), ink, 1)
    cv2.rectangle(alpha, (29, 46), (32, 51), 0., -1)
    cv2.rectangle(rgb, (29, 46), (32, 51), (0., 0., 0.), -1)
    cv2.line(alpha, (44, 30), (staff_x, staff_top), 1., 1)
    cv2.line(rgb, (44, 30), (staff_x, staff_top), ink, 1)
    cv2.line(alpha, (staff_x, staff_top), (staff_x, 69), 1., 1)
    cv2.line(rgb, (staff_x, staff_top), (staff_x, 69), ink, 1)
    thin = np.zeros_like(alpha, bool)
    thin[staff_top:70, staff_x] = True
    never = np.zeros_like(alpha, bool)
    never[42:48, 37:42] = True
    assert np.all(alpha[never] == 1)
    return _readonly(rgb), _readonly(alpha), _readonly(thin), _readonly(never)


class DecompositionTruth:
    """Clean target art and independent cv2 oracle, strictly evaluation-only."""

    source_fps = 24.
    end_time = 2.
    local_shape = (80, 88)
    screen_shape = (128, 176)

    def __init__(self, *, similarity=False, noise_sigma=0., seed=813):
        self.similarity, self.noise_sigma, self.seed = similarity, noise_sigma, seed
        drawings = {key: _drawing(key) for key in ('a', 'b')}
        self.art = {key: values[0] for key, values in drawings.items()}
        self.alpha = {key: values[1] for key, values in drawings.items()}
        self.thin_appendage = {key: values[2] for key, values in drawings.items()}
        self.never_observed_foreground = {key: values[3] for key, values in drawings.items()}
        y, x = np.mgrid[:self.screen_shape[0], :self.screen_shape[1]].astype(np.float32)
        checker = ((x.astype(int) // 9 + y.astype(int) // 11) % 2).astype(np.float32)
        self._background = _readonly(np.stack((
            75 + 18 * np.sin(x / 7) + 9 * checker,
            93 + 16 * np.cos(y / 9) - 7 * checker,
            62 + 12 * np.sin((x + y) / 13) + 5 * checker), axis=2), np.float32)

    def _sample(self, time):
        value = float(time)
        if not math.isfinite(value) or not 0 <= value <= self.end_time:
            raise ValueError('oracle time is outside the observed two-second interval')
        return value * self.source_fps

    def drawing_id_at(self, time):
        return 'a' if int(math.floor((self._sample(time) + 1e-9) / 6)) % 2 == 0 else 'b'

    def local_to_screen(self, time):
        sample = self._sample(time)
        low, high = int(math.floor(sample)), min(48, int(math.floor(sample)) + 1)
        fraction = sample - low
        y = (1 - fraction) * round(5 * math.sin(low * math.pi / 12))
        y += fraction * round(5 * math.sin(high * math.pi / 12))
        matrix = np.eye(3, dtype=np.float64)
        matrix[:2, 2] = [-14 + 3 * sample, 17 + y]
        if self.similarity:
            angle = math.radians(-4 + sample / 6)
            scale = 1 + .02 * math.sin(sample * math.pi / 24)
            cosine, sine = scale * math.cos(angle), scale * math.sin(angle)
            matrix[:2, :2] = [[cosine, -sine], [sine, cosine]]
            anchor = np.array([44., 40.])
            matrix[:2, 2] += anchor - matrix[:2, :2] @ anchor + [.375, .25]
        return matrix

    def _warp(self, pixels, matrix):
        return cv2.warpAffine(pixels, matrix[:2], self.screen_shape[::-1],
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def layers_at(self, time):
        sample, drawing_id = self._sample(time), self.drawing_id_at(time)
        matrix = self.local_to_screen(time)
        target_alpha = self._warp(self.alpha[drawing_id], matrix)
        target = self._warp(self.art[drawing_id] * self.alpha[drawing_id][..., None], matrix)
        occluder = np.zeros(self.local_shape, np.float32)
        left = (38, 24, 10, -4, 66)[int(math.floor((sample + 1e-9) / 3)) % 5]
        cv2.rectangle(occluder, (left, 5), (left + 44, 74), 1., -1)
        cv2.rectangle(occluder, (33, 38), (46, 54), 1., -1)
        occluder_alpha = self._warp(occluder, matrix)
        occluder_color = np.empty((*self.local_shape, 3), np.float32)
        occluder_color[:] = [215., 43., 205.]
        occluder_color[38:55, 33:47] = [43., 220., 86.]
        occluder_rgb = self._warp(occluder_color * occluder[..., None], matrix)
        return OracleLayers(_readonly(self._background), _readonly(target), _readonly(target_alpha),
                            _readonly(occluder_rgb), _readonly(occluder_alpha),
                            _readonly(matrix), drawing_id)

    def render(self, time):
        layers = self.layers_at(time)
        result = layers.target_premultiplied + (1 - layers.target_alpha[..., None]) * layers.background
        return (layers.occluder_premultiplied
                + (1 - layers.occluder_alpha[..., None]) * result).astype(np.float32)

    def screen_support(self, time):
        """Oracle-supplied binary labels, excluding all partial sampling support."""
        layers = self.layers_at(time)
        domain = self._warp(np.ones(self.local_shape, np.float32), layers.local_to_screen)
        clear = (domain >= 1 - 1e-7) & (layers.occluder_alpha == 0)
        return clear & (layers.target_alpha == 1), clear & (layers.target_alpha == 0)

    def observed_opaque_local(self, observations, drawing_id):
        """Evaluation coverage of local pixel centers with complete labelled support."""
        coverage = np.zeros(self.local_shape, bool)
        for index, identity in enumerate(observations.drawing_ids):
            if identity != drawing_id:
                continue
            # Forward local geometry is the inverse-map lookup from local destinations.
            support = cv2.warpAffine(observations.visible_opaque[index].astype(np.float32),
                                     observations.local_to_screen[index, :2], self.local_shape[::-1],
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            coverage |= support >= 1 - 1e-7
        return coverage


def _case(name, *, similarity=False, noise_sigma=0.):
    truth = DecompositionTruth(similarity=similarity, noise_sigma=noise_sigma)
    times = np.arange(49, dtype=np.float64) / truth.source_fps
    frames = np.stack([truth.render(time) for time in times])
    if noise_sigma:
        rng = np.random.default_rng(truth.seed)
        state = np.zeros(frames.shape[1:3], np.float32)
        for index in range(len(frames)):
            innovation = cv2.GaussianBlur(rng.normal(size=state.shape).astype(np.float32), (0, 0), .7)
            innovation /= max(float(innovation.std()), 1e-6)
            state = .75 * state + math.sqrt(1 - .75 ** 2) * innovation
            independent = rng.normal(0, .15, frames.shape[1:]).astype(np.float32)
            frames[index] = np.clip(frames[index] + noise_sigma * (state[..., None] + independent), 0, 255)
    supports = [truth.screen_support(time) for time in times]
    observations = DecompositionObservations(
        frames, times, np.stack([truth.local_to_screen(time) for time in times]),
        np.stack([value[0] for value in supports]), np.stack([value[1] for value in supports]),
        tuple(truth.drawing_id_at(time) for time in times), truth.local_shape)
    return DecompositionCase(name, observations, truth)


def make_decomposition_suite():
    """Return supplied-support exact, resampled, grain, and combined controls."""
    return (_case('integer_exact'), _case('subpixel_rotation', similarity=True),
            _case('correlated_noise', noise_sigma=1.7),
            _case('subpixel_rotation_noise', similarity=True, noise_sigma=1.7))
