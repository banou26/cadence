"""Flattened-input motion recovery cases with structurally separate evaluation truth.

Recovery code receives ObservationSequence or ObservationPair only. Clean artwork,
geometry, visibility, and exposure schedules exist exclusively in RecoveryTruth.
The oracle uses direct OpenCV geometry/compositing, not Cadence recovery/rendering.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from eval.layered_fixture import FixtureConfig, LayeredFixture


@dataclass(frozen=True)
class ObservationPair:
    """Only measured RGB and timestamps, with no oracle masks or transform hints."""

    source: np.ndarray
    target: np.ndarray
    source_time: float
    target_time: float


@dataclass(frozen=True)
class ObservationSequence:
    """Read-only flattened float32 BGR observations on the 0..255 code scale."""

    frames: np.ndarray
    times: np.ndarray
    source_fps: float = 24.

    def __post_init__(self):
        frames, times = np.array(self.frames, np.float32, copy=True), np.array(self.times, np.float64, copy=True)
        if (frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2
                or times.shape != (len(frames),) or not np.isfinite(frames).all()
                or frames.min() < 0 or frames.max() > 255 or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0) or not math.isfinite(self.source_fps) or self.source_fps <= 0):
            raise ValueError('finite RGB frames and increasing observation timestamps are required')
        frames.setflags(write=False)
        times.setflags(write=False)
        object.__setattr__(self, 'frames', frames)
        object.__setattr__(self, 'times', times)

    def pair(self, source_index, target_index=None):
        """Return source-only input for one pair; the next frame is the default target."""
        target_index = source_index + 1 if target_index is None else target_index
        if not (isinstance(source_index, (int, np.integer)) and isinstance(target_index, (int, np.integer))
                and 0 <= source_index < target_index < len(self.frames)):
            raise ValueError('pair indices must be increasing and within the observations')
        return ObservationPair(self.frames[source_index], self.frames[target_index],
                               float(self.times[source_index]), float(self.times[target_index]))


@dataclass(frozen=True)
class PairTruth:
    """Evaluation-only geometry and two distinct visibility/evidence denominators.

    ``transforms`` map source pixels to target pixels. ``feature_masks`` and
    ``target_masks`` include mutually visible, genuinely unchanged local artwork
    with complete linear sampling support. ``visible_masks`` and its target
    counterpart instead retain the full visible layer, including redraw pixels
    and antialiased contours, so uncertain foreground cannot vanish from scores.
    """

    source_time: float
    target_time: float
    transforms: dict
    feature_masks: dict
    target_masks: dict
    visible_masks: dict
    target_visible_masks: dict
    drawing_same: dict
    unique_fractional_truth: bool


@dataclass(frozen=True)
class RecoveryCase:
    """A benchmark entry whose inference input and evaluation oracle are separate objects."""

    name: str
    observations: ObservationSequence
    truth: 'RecoveryTruth'
    ambiguity_group: str | None = None


@dataclass(frozen=True)
class _LayerSpec:
    name: str
    asset: str
    center: tuple
    velocity: tuple
    cadence: int
    space: str = 'screen'
    pose_offset: int = 0
    angle_velocity: float = 0.
    log_scale_velocity: float = 0.
    vertical_wave: float = 0.
    pause: tuple | None = None


@dataclass(frozen=True)
class _SceneSpec:
    name: str
    seed: int
    frames: int
    layers: tuple
    width: int = 384
    height: int = 224
    camera_velocity: tuple = (-2.1, .15)
    camera_acceleration: float = 0.
    camera_rotation: float = 0.
    noise_sigma: float = 0.
    stepped: bool = False
    ambiguity_group: str | None = None


def _similarity(center, scale, angle, anchor=(0., 0.)):
    cosine, sine = scale * math.cos(angle), scale * math.sin(angle)
    linear = np.array([[cosine, -sine], [sine, cosine]], np.float64)
    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = np.asarray(center) - linear @ np.asarray(anchor)
    return matrix


class RecoveryTruth:
    """Independent latent scene oracle; never pass this object to a recovery algorithm."""

    def __init__(self, spec, sprites):
        self.spec = spec
        self.width, self.height, self.end_time = spec.width, spec.height, spec.frames - 1
        self.layer_names = ('background',) + tuple(layer.name for layer in spec.layers)
        self.unique_fractional_truth = spec.ambiguity_group is None
        self._sprites = sprites
        self._layers = {layer.name: layer for layer in spec.layers}
        self._pad = max(self.width, self.height)
        self._painting = self._make_painting()

    def _time(self, time):
        t = float(time)
        if not math.isfinite(t) or not 0 <= t <= self.end_time:
            raise ValueError('time is outside the observed scene interval')
        return t

    def _make_painting(self):
        rng = np.random.default_rng(self.spec.seed)
        h, w = self.height + 2 * self._pad, self.width + 2 * self._pad
        y, x = np.mgrid[:h, :w].astype(np.float32)
        phase = rng.uniform(-3, 3, 3)
        painting = np.stack([128 + 21 * np.sin(x / 39 + phase[0]) + 14 * np.cos(y / 31),
                             143 + 18 * np.cos(x / 53 + phase[1]) + 15 * np.sin(y / 47),
                             151 + 17 * np.sin(x / 67 + y / 43 + phase[2])], axis=2)
        texture = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), .65)
        painting += texture[..., None]
        for _ in range(220):
            xx, yy = int(rng.integers(w)), int(rng.integers(h))
            ww, hh = int(rng.integers(5, 41)), int(rng.integers(4, 27))
            color = tuple(float(c) for c in rng.integers(65, 195, 3))
            cv2.rectangle(painting, (xx, yy), (xx + ww, yy + hh), color, -1)
            cv2.rectangle(painting, (xx, yy), (xx + ww, yy + hh), (54, 61, 69), 1)
        return np.clip(painting, 0, 255).astype(np.float32)

    def camera_matrix(self, time):
        """Evaluation-only analytic world-to-screen transform."""
        t = self._time(time)
        x = (self.spec.camera_velocity[0] * t + self.spec.camera_acceleration * t * t) * self.width / 384
        y = self.spec.camera_velocity[1] * t * self.height / 224
        center = np.array([self.width / 2 + x, self.height / 2 + y])
        return _similarity(center, 1., self.spec.camera_rotation * t, (self.width / 2, self.height / 2))

    def drawing_index(self, name, time):
        """Return the discrete artwork identity; this does not constrain placement."""
        t = self._time(time)
        if name == 'background':
            return 0
        layer = self._layers[name]
        return (int(math.floor(t / layer.cadence)) + layer.pose_offset) % 4

    def layer_transform(self, name, time, *, placement_time=None):
        """Map a layer's own raster into screen coordinates at a known scene time."""
        t = self._time(time)
        if name == 'background':
            shift = np.eye(3)
            shift[:2, 2] = -self._pad
            return self.camera_matrix(t) @ shift
        layer = self._layers[name]
        p = t if placement_time is None else self._time(placement_time)
        if self.spec.stepped:
            p = math.floor(p)
        if layer.pause is not None:
            start, stop = layer.pause
            p = min(p, start) + max(p - stop, 0)
        cx = layer.center[0] * self.width + layer.velocity[0] * p * self.width / 384
        cy = layer.center[1] * self.height + layer.velocity[1] * p * self.height / 224
        cy += layer.vertical_wave * math.sin(.7 * p)
        matrix = _similarity((cx, cy), .83 * self.height / 224 * math.exp(layer.log_scale_velocity * p),
                              layer.angle_velocity * p, (64., 64.))
        return self.camera_matrix(t) @ matrix if layer.space == 'world' else matrix

    def _warped(self, name, time, *, placement_time=None, blend=0.):
        layer = self._layers[name]
        pixels, alpha = self._sprites[layer.asset][self.drawing_index(name, time)]
        if blend:
            later = min(math.floor(time) + 1, self.end_time)
            next_pixels, next_alpha = self._sprites[layer.asset][self.drawing_index(name, later)]
            pixels = (1 - blend) * pixels + blend * next_pixels
            alpha = (1 - blend) * alpha + blend * next_alpha
        matrix = self.layer_transform(name, time, placement_time=placement_time)
        options = dict(M=matrix[:2], dsize=(self.width, self.height), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.warpAffine(pixels, **options), cv2.warpAffine(alpha, **options)

    def _composite(self, time, *, mode='truth', reverse_depth=False):
        t = self._time(time)
        matrix = self.layer_transform('background', t)
        image = cv2.warpAffine(self._painting, matrix[:2], (self.width, self.height), flags=cv2.INTER_LINEAR)
        alpha = {}
        layers = self.spec.layers[::-1] if reverse_depth else self.spec.layers
        for layer in layers:
            pixels, a = self._warped(layer.name, t,
                                     placement_time=math.floor(t) if mode == 'held-placement' else None,
                                     blend=t - math.floor(t) if mode == 'drawing-blend' else 0.)
            image = pixels + (1 - a[..., None]) * image
            alpha[layer.name] = a
        visible, remaining = {}, np.ones((self.height, self.width), np.float32)
        for layer in layers[::-1]:
            visible[layer.name] = alpha[layer.name] * remaining
            remaining *= 1 - alpha[layer.name]
        visible['background'] = remaining
        return image, visible

    def render(self, time):
        """Return clean continuous latent truth, which may not be uniquely recoverable."""
        return self._composite(time)[0]

    def control(self, time, mode):
        """Return explicitly incorrect geometry, artwork-blend, or depth controls."""
        if mode not in ('held-placement', 'drawing-blend', 'reversed-depth'):
            raise ValueError('unknown recovery evaluation control')
        return self._composite(time, mode=mode, reverse_depth=mode == 'reversed-depth')[0]

    def visible_masks(self, time):
        """Return full visible-layer evaluation masks, including contour and redraw pixels."""
        return {name: alpha > .01 for name, alpha in self._composite(time)[1].items()}

    def detail_masks(self, time):
        """Return visible thin support and narrow contours for full-image fidelity checks."""
        visible = self._composite(time)[1]
        result = {}
        for layer in self.spec.layers:
            alpha = self._sprites[layer.asset][self.drawing_index(layer.name, time)][1]
            distance = cv2.distanceTransform((alpha > .01).astype(np.uint8), cv2.DIST_L2, 3)
            thin = (alpha > .01) & (distance <= 2.5)
            warped = cv2.warpAffine(thin.astype(np.float32), self.layer_transform(layer.name, time)[:2],
                                    (self.width, self.height), flags=cv2.INTER_LINEAR)
            result[layer.name] = (warped > .01) & (visible[layer.name] > .01)
        return result

    def pair(self, source_index, target_index=None):
        """Evaluate correspondence only on genuinely unchanged, mutually visible samples."""
        target_index = source_index + 1 if target_index is None else target_index
        source, target = self._time(source_index), self._time(target_index)
        if source >= target:
            raise ValueError('truth pair times must be increasing')
        source_alpha, target_alpha = self._composite(source)[1], self._composite(target)[1]
        visible = {name: a > .01 for name, a in source_alpha.items()}
        target_visible = {name: a > .01 for name, a in target_alpha.items()}
        kernel = np.ones((3, 3), np.uint8)
        source_core = {name: cv2.erode((a >= 1 - 1e-6).astype(np.uint8), kernel).astype(bool)
                       for name, a in source_alpha.items()}
        target_core = {name: cv2.erode((a >= 1 - 1e-6).astype(np.uint8), kernel).astype(bool)
                       for name, a in target_alpha.items()}
        transforms, features, target_features, same = {}, {}, {}, {}
        for name in self.layer_names:
            first, second = self.layer_transform(name, source), self.layer_transform(name, target)
            transform = second @ np.linalg.inv(first)
            transforms[name] = transform
            same[name] = self.drawing_index(name, source) == self.drawing_index(name, target)
            if name != 'background':
                layer = self._layers[name]
                p0, a0 = self._sprites[layer.asset][self.drawing_index(name, source)]
                p1, a1 = self._sprites[layer.asset][self.drawing_index(name, target)]
                stable = (np.abs(p0 - p1).max(axis=2) <= 1e-5) & (np.abs(a0 - a1) <= 1e-6)
                stable &= (a0 >= 1 - 1e-6) & (a1 >= 1 - 1e-6)
                for core, matrix in ((source_core, first), (target_core, second)):
                    safe = cv2.warpAffine(stable.astype(np.float32), matrix[:2], (self.width, self.height),
                                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) >= 1 - 1e-6
                    core[name] &= safe
            to_source = cv2.warpAffine(target_core[name].astype(np.float32), np.linalg.inv(transform)[:2],
                                       (self.width, self.height), flags=cv2.INTER_LINEAR) >= 1 - 1e-6
            to_target = cv2.warpAffine(source_core[name].astype(np.float32), transform[:2],
                                       (self.width, self.height), flags=cv2.INTER_LINEAR) >= 1 - 1e-6
            features[name] = source_core[name] & to_source
            target_features[name] = target_core[name] & to_target
        return PairTruth(source, target, transforms, features, target_features, visible, target_visible,
                          same, self.unique_fractional_truth)


def make_recovery_suite():
    """Build six varied deterministic flattened-input cases, totaling thirty adjacent pairs."""
    assets = LayeredFixture(FixtureConfig(nframes=2, noise_sigma=0))
    sprites = {kind: [assets.sprite_asset(kind, pose) for pose in range(4)] for kind in ('world', 'screen')}
    ambiguity_layers = (_LayerSpec('rear', 'world', (.38, .64), (5.3, -.15), 3, space='world'),)
    specs = [
        _SceneSpec('translation_pause', 1009, 6,
                   (_LayerSpec('rear', 'world', (.32, .62), (6.1, .45), 3, space='world', pause=(2., 3.)),),
                   camera_velocity=(-2.5, .2), camera_acceleration=.04),
        _SceneSpec('independent_redraw_noise', 2113, 7,
                   (_LayerSpec('rear', 'world', (.28, .61), (5.7, -.25), 2, space='world', vertical_wave=1.5),
                    _LayerSpec('front', 'screen', (.72, .66), (-4.2, .15), 3, pose_offset=1)),
                   noise_sigma=1.4, camera_velocity=(-1.2, -.3)),
        _SceneSpec('crossing_occlusion', 3251, 8,
                   (_LayerSpec('rear', 'world', (.30, .63), (15., .05), 3, space='world'),
                    _LayerSpec('front', 'screen', (.70, .64), (-12., -.1), 2, pose_offset=2)),
                   camera_velocity=(-2., .12)),
        _SceneSpec('similarity_redraw', 4481, 7,
                   (_LayerSpec('rear', 'world', (.32, .60), (4.4, .2), 2, space='world', angle_velocity=.023,
                               log_scale_velocity=.014),
                    _LayerSpec('front', 'screen', (.72, .68), (-5.1, -.3), 3, pose_offset=3,
                               angle_velocity=-.019, log_scale_velocity=-.009)),
                   width=512, height=288, camera_velocity=(-1.6, .18), camera_rotation=.003),
        _SceneSpec('ambiguous_continuous', 5519, 4, ambiguity_layers,
                   ambiguity_group='continuous-versus-stepped'),
        _SceneSpec('ambiguous_stepped', 5519, 4, ambiguity_layers, stepped=True,
                   ambiguity_group='continuous-versus-stepped'),
    ]
    cases = []
    for spec in specs:
        truth = RecoveryTruth(spec, sprites)
        frames = []
        for index in range(spec.frames):
            image = truth.render(index).copy()
            if spec.noise_sigma:
                rng = np.random.default_rng(spec.seed + 10007 * index)
                image += rng.normal(0, spec.noise_sigma, image.shape[:2])[..., None]
                image += rng.normal(0, spec.noise_sigma * .2, image.shape)
            frames.append(np.clip(image, 0, 255))
        observations = ObservationSequence(np.stack(frames), np.arange(spec.frames, dtype=np.float64))
        cases.append(RecoveryCase(spec.name, observations, truth, spec.ambiguity_group))
    return tuple(cases)
