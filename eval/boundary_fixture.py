"""Independent occlusion-boundary fixtures with complete layer-support accounting.

Only flattened observations are inference inputs. Premultiplied artwork and
direct affine compositor truth remain separate, including alpha mixtures and
invisible same-color boundaries that cannot justify unique motion claims.
"""
from dataclasses import dataclass, fields

import cv2
import numpy as np

from eval.grain_fixture import GrainPairTruth, GrainSpec, GrainTruth, correlated_grain
from eval.recovery_fixture import ObservationSequence, RecoveryCase, RecoveryTruth, _LayerSpec, _SceneSpec
from eval.recovery_holdout import _Canvas


@dataclass(frozen=True)
class BoundaryPairTruth(GrainPairTruth):
    """Source masks and target counterparts retain every nonzero alpha contribution.

    For each layer, fully_opaque, alpha_mixture, and occluded masks partition
    raw_support. Occluded means completely hidden, not partly attenuated;
    partially attenuated visible content belongs to alpha_mixture. Boundary
    bands intentionally include both sides of an edge, not just its center owner.
    """

    raw_support_masks: dict
    fully_opaque_masks: dict
    alpha_mixture_masks: dict
    occluded_masks: dict
    boundary_band_masks: dict
    target_raw_support_masks: dict
    target_fully_opaque_masks: dict
    target_alpha_mixture_masks: dict
    target_occluded_masks: dict
    target_boundary_band_masks: dict


def _outlined_asset(pose, *, style='normal', details=True):
    canvas = _Canvas()
    if style == 'normal':
        skin, cloth, prop = (163, 194, 216), (175, 103, 64), (219, 229, 237)
    elif style == 'low':
        skin = cloth = prop = (159, 159, 159)
        canvas.ink = (157, 157, 157)
    elif style == 'same':
        skin = cloth = prop = canvas.ink = (155, 155, 155)
    else:
        raise ValueError('unknown boundary asset style')
    if details:
        canvas.line([(16, 123), (24, 5)], prop, width=1)
        for start, end in (((52, 24), (46, 4)), ((62, 20), (64, 2)), ((75, 23), (85, 5))):
            canvas.line([start, end], canvas.ink, width=1, outline=0)
    canvas.line([(49, 98), (42, 122)], cloth, width=5)
    canvas.line([(75, 98), (87, 121)], cloth, width=5)
    canvas.line([(45, 62), (31, 76), (22, 64)], skin, width=4)
    canvas.line([(81, 62), (98, 75), (109, 55)], skin, width=4)
    canvas.polygon([(45, 56), (80, 56), (87, 105), (39, 105)], cloth)
    canvas.ellipse((63, 33), (22, 23), skin)
    for x in (55, 71):
        canvas.ellipse((x, 33), (1, 2 if pose % 2 == 0 else 1), canvas.ink, width=1)
    if pose % 2:
        canvas.ellipse((63, 45), (4, 3), canvas.ink, width=1)
    else:
        canvas.line([(57, 45), (68, 45)], canvas.ink, width=1, outline=0)
    return canvas.finish()


def _pillar_asset():
    canvas = _Canvas()
    canvas.polygon([(47, 0), (79, 0), (79, 127), (47, 127)], (68, 79, 92))
    canvas.line([(57, 0), (57, 127)], (118, 129, 141), width=1, outline=0)
    return canvas.finish()


class BoundaryTruth:
    """Evaluation-only adapter around a direct, known premultiplied affine scene."""

    def __init__(self, scene, sprites, without_details, grain, *, flat_background=False, identifiable=True):
        self._base = RecoveryTruth(scene, sprites)
        if flat_background:
            self._base._painting[:] = 155
        self._without_details = without_details
        self._grain_truth = GrainTruth(self._base, grain)
        self._uniform_color = 155 if flat_background and not identifiable else None
        self.grain_spec = grain
        self.width, self.height = scene.width, scene.height
        self.layer_names = self._base.layer_names
        self.unique_fractional_truth = identifiable
        self.clean_motion_identifiable = {name: identifiable for name in self.layer_names}

    def render(self, time):
        if self._uniform_color is not None:
            self._base._time(time)
            # The analytic same-color composite is uniform; float over-rounding
            # must not introduce an artificial sub-code boundary cue.
            return np.full((self.height, self.width, 3), self._uniform_color, np.float32)
        return self._base.render(time)

    def layer_transform(self, name, time):
        return self._base.layer_transform(name, time)

    def _supports(self, time):
        _, visible = self._base._composite(time)
        raw = {'background': np.ones((self.height, self.width), np.float32)}
        for name in self.layer_names[1:]:
            raw[name] = self._base._warped(name, time)[1]
        epsilon = 1e-6
        support = {name: a > epsilon for name, a in raw.items()}
        full = {name: (a >= 1 - epsilon) & support[name] for name, a in visible.items()}
        mixture = {name: (a > epsilon) & ~full[name] for name, a in visible.items()}
        occluded = {name: support[name] & (a <= epsilon) for name, a in visible.items()}
        band = {name: cv2.morphologyEx((a > epsilon).astype(np.uint8), cv2.MORPH_GRADIENT,
                                       np.ones((7, 7), np.uint8)).astype(bool)
                for name, a in visible.items()}
        return support, full, mixture, occluded, band

    def _thin_masks(self, time):
        _, visible = self._base._composite(time)
        masks = {name: np.zeros((self.height, self.width), bool) for name in self.layer_names}
        for name in self.layer_names[1:]:
            layer = self._base._layers[name]
            index = self._base.drawing_index(name, time)
            color, alpha = self._base._sprites[layer.asset][index]
            plain, plain_alpha = self._without_details[layer.asset][index]
            changed = (np.abs(color - plain).max(axis=2) > 1e-5) | (np.abs(alpha - plain_alpha) > 1e-6)
            warped = cv2.warpAffine(changed.astype(np.float32), self.layer_transform(name, time)[:2],
                                    (self.width, self.height), flags=cv2.INTER_LINEAR)
            masks[name] = (warped > 1e-6) & (visible[name] > 1e-6)
        return masks

    def without_thin_details(self, time):
        """Explicitly wrong erasure control, rendered independently without changing truth."""
        if self._uniform_color is not None:
            return self.render(time)
        matrix = self.layer_transform('background', time)
        image = cv2.warpAffine(self._base._painting, matrix[:2], (self.width, self.height), flags=cv2.INTER_LINEAR)
        for name in self.layer_names[1:]:
            layer = self._base._layers[name]
            color, alpha = self._without_details[layer.asset][self._base.drawing_index(name, time)]
            options = dict(M=self.layer_transform(name, time)[:2], dsize=(self.width, self.height), flags=cv2.INTER_LINEAR)
            pixels, a = cv2.warpAffine(color, **options), cv2.warpAffine(alpha, **options)
            image = pixels + (1 - a[..., None]) * image
        return image

    def control(self, time, mode):
        return self._base.control(time, mode)

    def pair(self, source_index, target_index=None):
        target_index = source_index + 1 if target_index is None else target_index
        if source_index != 0 or target_index != 1:
            raise ValueError('boundary cases contain exactly one observed pair')
        base = self._grain_truth.pair(0, 1)
        source, target = self._supports(0), self._supports(1)
        values = {field.name: getattr(base, field.name) for field in fields(GrainPairTruth)}
        values.update(unique_fractional_truth=self.unique_fractional_truth,
                       clean_motion_identifiable=self.clean_motion_identifiable.copy(),
                       visible_masks={name: source[1][name] | source[2][name] for name in self.layer_names},
                       target_visible_masks={name: target[1][name] | target[2][name] for name in self.layer_names},
                       source_faint_ink_masks=self._thin_masks(0), faint_ink_masks=self._thin_masks(1))
        keys = ('raw_support_masks', 'fully_opaque_masks', 'alpha_mixture_masks', 'occluded_masks', 'boundary_band_masks')
        values.update(dict(zip(keys, source)))
        values.update({f'target_{key}': masks for key, masks in zip(keys, target)})
        return BoundaryPairTruth(**values)


def make_boundary_suite():
    """Return eight fixed observed pairs, never precomputed recovery hints."""
    sprites, plain = {}, {}
    for style in ('normal', 'low', 'same'):
        sprites[style] = [_outlined_asset(pose, style=style) for pose in range(4)]
        plain[style] = [_outlined_asset(pose, style=style, details=False) for pose in range(4)]
    sprites['pillar'] = [_pillar_asset() for _ in range(4)]
    plain['pillar'] = sprites['pillar']
    actor = _LayerSpec('figure', 'normal', (.48, .61), (5.4, -.45), 2)
    thin_scene = _SceneSpec('thin', 10217, 2, (actor,), camera_velocity=(-2.6, .35))
    rows = (
        ('boundary_outline', _SceneSpec('outline', 10211, 2, (actor,), camera_velocity=(-3.2, -.4)), GrainSpec(0, 0, 0), False, True),
        ('boundary_thin_clean', thin_scene, GrainSpec(0, 0, 0), False, True),
        ('boundary_thin_grain', thin_scene, GrainSpec(1.2, .7, .35, .2), False, True),
        ('boundary_low_contrast', _SceneSpec('low', 10223, 2,
          (_LayerSpec('figure', 'low', (.49, .62), (-4.8, .6), 2),), camera_velocity=(2.1, -.3)),
         GrainSpec(.5, .8, 0), True, True),
        ('boundary_same_color', _SceneSpec('same', 10229, 2,
          (_LayerSpec('figure', 'same', (.49, .62), (-4.8, .6), 2),), camera_velocity=(2.1, -.3)),
         GrainSpec(1., .8, 1.), True, False),
        ('boundary_redraw', _SceneSpec('redraw', 10243, 2,
          (_LayerSpec('figure', 'normal', (.47, .60), (4.7, -.3), 1),), camera_velocity=(-2.3, .25)),
         GrainSpec(1., .4, 0), False, True),
        ('boundary_occluder', _SceneSpec('occluder', 10247, 2,
          (_LayerSpec('figure', 'normal', (.48, .59), (8.2, .2), 2),
           _LayerSpec('pillar', 'pillar', (.53, .59), (0., 0.), 4)), camera_velocity=(-2.1, -.25)),
         GrainSpec(.8, .6, .25), False, True),
        ('boundary_rotated_grain', _SceneSpec('rotated', 10253, 2,
          (_LayerSpec('figure', 'normal', (.46, .58), (3.4, -.5), 2, angle_velocity=.036,
                      log_scale_velocity=.021),), width=512, height=288,
          camera_velocity=(-2.4, .3), camera_rotation=-.008), GrainSpec(2., 1.1, .65), False, True),
    )
    result = []
    for index, (name, scene, grain, flat, identifiable) in enumerate(rows):
        truth = BoundaryTruth(scene, sprites, plain, grain, flat_background=flat, identifiable=identifiable)
        clean = np.stack([truth.render(0), truth.render(1)])
        noise = correlated_grain((truth.height, truth.width), 2, grain, seed=10427 + index)
        observations = ObservationSequence(np.clip(clean + noise, 0, 255), [0, 1])
        result.append(RecoveryCase(name, observations, truth,
                      ambiguity_group=None if identifiable else 'invisible-same-color-boundaries'))
    return tuple(result)
