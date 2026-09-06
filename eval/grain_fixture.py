"""Observation-only correlated grain perturbations with separate clean scene truth.

Grain parameters never appear in ObservationSequence/ObservationPair. These
controlled perturbations test robustness, not a claim that noise and artwork
are always identifiable from two arbitrary photographed frames.
"""
from dataclasses import dataclass, fields
import math

import cv2
import numpy as np

from eval.recovery_fixture import ObservationSequence, PairTruth, RecoveryCase, RecoveryTruth, _LayerSpec, _SceneSpec
from eval.recovery_holdout import _flat_figure


@dataclass(frozen=True)
class GrainSpec:
    """Evaluation-only amplitude, spatial scale, screen correlation, and color mixture."""

    sigma: float
    radius: float
    temporal_correlation: float
    chroma: float = .2
    color: tuple = (1., 1., 1.)


def correlated_grain(shape, count, spec, *, seed):
    """Generate zero-mean spatially correlated additive BGR grain, fixed before inference.

The temporal correlation is in SCREEN coordinates: sqrt(rho)*shared plus
sqrt(1-rho)*independent fields. A correlated luminance component and independent
chroma components produce color variation without altering the underlying truth.
"""
    if (len(shape) != 2 or min(shape) < 8 or count < 2
            or not np.isfinite([spec.sigma, spec.radius, spec.temporal_correlation, spec.chroma, *spec.color]).all()
            or spec.sigma < 0 or spec.radius < 0 or not 0 <= spec.temporal_correlation <= 1
            or spec.chroma < 0 or len(spec.color) != 3 or min(spec.color) <= 0):
        raise ValueError('finite valid grain parameters and image dimensions are required')
    if spec.sigma == 0:
        return np.zeros((count, *shape, 3), np.float32)
    rng = np.random.default_rng(seed)

    def field():
        raw = rng.normal(0, 1, (*shape, 4)).astype(np.float32)
        if spec.radius:
            kernel = 2 * int(math.ceil(3 * spec.radius)) + 1
            raw = cv2.GaussianBlur(raw, (kernel, kernel), spec.radius, borderType=cv2.BORDER_REFLECT_101)
        raw -= raw.mean(axis=(0, 1), keepdims=True)
        raw /= raw.std(axis=(0, 1), keepdims=True)
        color = np.asarray(spec.color, np.float32)
        mixed = raw[..., :1] * color + spec.chroma * raw[..., 1:]
        return mixed / np.sqrt(color * color + spec.chroma * spec.chroma)

    shared = field()
    return np.stack([spec.sigma * (math.sqrt(spec.temporal_correlation) * shared
                                  + math.sqrt(1 - spec.temporal_correlation) * field())
                     for _ in range(count)]).astype(np.float32)


@dataclass(frozen=True)
class GrainPairTruth(PairTruth):
    """Existing geometry truth plus independent ink/redraw and identifiability controls."""

    clean_motion_identifiable: dict
    redraw_masks: dict
    source_redraw_masks: dict
    faint_ink_masks: dict
    source_faint_ink_masks: dict


def _faint_sprite(pose):
    pixels = np.zeros((128, 128, 3), np.float32)
    alpha = np.zeros((128, 128), np.float32)
    ink_mask = np.zeros((128, 128), np.uint8)
    body = np.array([[43, 54], [79, 54], [85, 113], [37, 113]], np.int32)
    cv2.fillPoly(pixels, [body], (135, 145, 153))
    cv2.polylines(pixels, [body], True, (123, 133, 141), 1)
    cv2.fillPoly(alpha, [body], 1)
    cv2.ellipse(pixels, (62, 31), (20, 22), 0, 0, 360, (148, 157, 166), -1)
    cv2.ellipse(pixels, (62, 31), (20, 22), 0, 0, 360, (136, 145, 154), 1)
    cv2.ellipse(alpha, (62, 31), (20, 22), 0, 0, 360, 1, -1)
    # A one-pixel, six-code line on an opaque surface cannot be dismissed as grain by truth.
    cv2.line(pixels, (48, 67), (72, 99), (129, 139, 147), 1)
    cv2.line(ink_mask, (48, 67), (72, 99), 255, 1)
    for x in (54, 70):
        points = [(x - 2, 30), (x + 2, 30)] if pose % 2 else [(x, 28), (x, 32)]
        cv2.line(pixels, points[0], points[1], (142, 151, 160), 1)
        cv2.line(ink_mask, points[0], points[1], 255, 1)
    mouth_y = (41, 43, 42, 40)[pose]
    cv2.line(pixels, (57, mouth_y), (67, mouth_y), (142, 151, 160), 1)
    cv2.line(ink_mask, (57, mouth_y), (67, mouth_y), 255, 1)
    return (pixels * alpha[..., None], alpha), ink_mask.astype(bool)


class _NoiseControlTruth:
    """Uniform or one-dimensional-gradient scenes with no unique clean 2D motion."""

    width, height, end_time = 384, 224, 1
    layer_names = ('background',)
    unique_fractional_truth = False

    def __init__(self, gradient):
        self.gradient = gradient

    def layer_transform(self, name, time):
        matrix = np.eye(3)
        matrix[:2, 2] = [2 * time, .5 * time]
        return matrix

    def _image(self, matrix):
        y, x = np.mgrid[:self.height, :self.width].astype(np.float32)
        slope = np.array([1 / 64, 1 / 128]) if self.gradient else np.zeros(2)
        level = x * slope[0] + y * slope[1] - float(slope @ matrix[:2, 2])
        return (np.array([115, 126, 137], np.float32) + level[..., None]).astype(np.float32)

    def render(self, time):
        return self._image(self.layer_transform('background', time))

    def alternative_render(self, time):
        """A distinct latent displacement produces the same clean observation."""
        matrix = self.layer_transform('background', time)
        matrix[:2, 2] += np.array([1., -2.]) * time
        return self._image(matrix)

    def pair(self, source, target):
        full = np.ones((self.height, self.width), bool)
        core = np.zeros_like(full)
        core[4:-4, 4:-4] = True
        transform = self.layer_transform('background', target) @ np.linalg.inv(
            self.layer_transform('background', source))
        return PairTruth(source, target, {'background': transform}, {'background': core},
                          {'background': core.copy()}, {'background': full}, {'background': full.copy()},
                          {'background': True}, False)


class GrainTruth:
    """Clean evaluation oracle for a two-frame window; grain metadata stays here only."""

    def __init__(self, base, spec, *, offset=0, faint_ink=None):
        self._base, self._offset, self.grain_spec = base, offset, spec
        self._faint_ink = faint_ink
        self.width, self.height = base.width, base.height
        self.layer_names = base.layer_names
        self.unique_fractional_truth = base.unique_fractional_truth
        self.clean_motion_identifiable = {name: not isinstance(base, _NoiseControlTruth) for name in base.layer_names}

    def render(self, time):
        if not np.isfinite(time) or not 0 <= time <= 1:
            raise ValueError('grain fixture time must lie within its observed pair')
        return self._base.render(time + self._offset)

    def layer_transform(self, name, time):
        return self._base.layer_transform(name, time + self._offset)

    def _ink_masks(self, time):
        empty = {name: np.zeros((self.height, self.width), bool) for name in self.layer_names}
        if self._faint_ink is None:
            return empty
        for name, masks in self._faint_ink.items():
            pose = self._base.drawing_index(name, time)
            warped = cv2.warpAffine(masks[pose].astype(np.float32), self._base.layer_transform(name, time)[:2],
                                    (self.width, self.height), flags=cv2.INTER_LINEAR)
            empty[name] = warped > .01
        return empty

    def pair(self, source_index, target_index=None):
        target_index = source_index + 1 if target_index is None else target_index
        if source_index != 0 or target_index != 1:
            raise ValueError('grain cases each contain exactly one observed pair')
        source, target = self._offset, self._offset + 1
        pair = self._base.pair(source, target)
        redraw = {name: np.zeros((self.height, self.width), bool) for name in self.layer_names}
        source_redraw = {name: np.zeros((self.height, self.width), bool) for name in self.layer_names}
        if isinstance(self._base, RecoveryTruth):
            for name in self.layer_names[1:]:
                layer = self._base._layers[name]
                p0, a0 = self._base._sprites[layer.asset][self._base.drawing_index(name, source)]
                p1, a1 = self._base._sprites[layer.asset][self._base.drawing_index(name, target)]
                changed = (np.abs(p0 - p1).max(axis=2) > 1e-5) | (np.abs(a0 - a1) > 1e-6)
                for time, masks in ((source, source_redraw), (target, redraw)):
                    masks[name] = cv2.warpAffine(changed.astype(np.float32),
                        self._base.layer_transform(name, time)[:2], (self.width, self.height),
                        flags=cv2.INTER_LINEAR) > .01
        values = {field.name: getattr(pair, field.name) for field in fields(PairTruth)}
        values.update(source_time=0., target_time=1.)
        return GrainPairTruth(**values, clean_motion_identifiable=self.clean_motion_identifiable.copy(),
                               redraw_masks=redraw, source_redraw_masks=source_redraw,
                               faint_ink_masks=self._ink_masks(target),
                               source_faint_ink_masks=self._ink_masks(source))


def make_grain_suite():
    """Return twenty source-only pairs sharing clean truth across fixed grain regimes."""
    faint = [_faint_sprite(pose) for pose in range(4)]
    sprites = dict(flat=[_flat_figure(pose) for pose in range(4)], faint=[item[0] for item in faint])
    scenes = (
        (_SceneSpec('camera_pan', 9101, 3, (), camera_velocity=(-2.7, .4)), 0, None),
        (_SceneSpec('held_outline', 9107, 3,
                     (_LayerSpec('figure', 'flat', (.53, .61), (0., 0.), 2),),
                     camera_velocity=(-3.1, -.35)), 0, None),
        (_SceneSpec('moving_mouth_redraw', 9127, 3,
                     (_LayerSpec('figure', 'flat', (.48, .60), (5.2, -.4), 2, space='world'),),
                     camera_velocity=(-2.2, .2)), 1, None),
        (_SceneSpec('faint_ink_redraw', 9133, 3,
                     (_LayerSpec('figure', 'faint', (.46, .59), (-3.8, .65), 2),),
                     width=512, height=288, camera_velocity=(1.8, -.25)), 1,
         {'figure': [item[1] for item in faint]}),
    )
    regimes = (
        ('clean', GrainSpec(0., 0., 0.)),
        ('fine_independent', GrainSpec(.9, 0., 0., .12)),
        ('correlated_partial', GrainSpec(2.5, .9, .35, .3, (1., .8, 1.2))),
        ('coarse_screen_correlated', GrainSpec(5., 1.7, .8, .4, (.8, 1.1, 1.))),
    )
    cases = []
    for scene, offset, ink in scenes:
        base = RecoveryTruth(scene, sprites)
        for regime_index, (label, spec) in enumerate(regimes):
            truth = GrainTruth(base, spec, offset=offset, faint_ink=ink)
            clean = np.stack([truth.render(0), truth.render(1)])
            grain = correlated_grain((base.height, base.width), 2, spec, seed=scene.seed + 901 * regime_index)
            observations = ObservationSequence(np.clip(clean + grain, 0, 255), [0, 1])
            cases.append(RecoveryCase(f'grain_{scene.name}_{label}', observations, truth))
    for index, (label, gradient, rho) in enumerate((('flat_independent', False, 0.),
                                                  ('flat_screen_fixed', False, 1.),
                                                  ('gradient_independent', True, 0.),
                                                  ('gradient_screen_fixed', True, 1.))):
        base = _NoiseControlTruth(gradient)
        spec = GrainSpec(3.5, 1.1, rho, .25)
        truth = GrainTruth(base, spec)
        clean = np.stack([truth.render(0), truth.render(1)])
        grain = correlated_grain((base.height, base.width), 2, spec, seed=9209 + index)
        observations = ObservationSequence(np.clip(clean + grain, 0, 255), [0, 1])
        cases.append(RecoveryCase(f'grain_control_{label}', observations, truth,
                                  ambiguity_group='noise-does-not-identify-underlying-motion'))
    return tuple(cases)
