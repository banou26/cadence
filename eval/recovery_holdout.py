"""Fresh procedural-art holdout cases for one-shot flattened-input recovery checks.

No recovery implementation or outputs are imported. Assets, latent scenes, and
noise are fixed here before evaluation. Only ObservationSequence RGB/times may be
passed into recovery; RecoveryTruth remains separate evaluation-only metadata.
This bounded holdout is not a claim about general anime coverage.
"""
import cv2
import numpy as np

from eval.recovery_fixture import (
    ObservationSequence, RecoveryCase, RecoveryTruth, _LayerSpec, _SceneSpec,
)


class _Canvas:
    """Supersampled flat artwork with a matched premultiplied alpha raster."""

    def __init__(self):
        self.factor = 4
        self.color = np.zeros((512, 512, 3), np.uint8)
        self.alpha = np.zeros((512, 512), np.uint8)
        self.ink = (30, 33, 39)

    def polygon(self, points, color, width=2):
        points = (np.asarray(points) * self.factor).astype(np.int32)
        cv2.fillPoly(self.color, [points], color)
        cv2.polylines(self.color, [points], True, self.ink, width * self.factor)
        cv2.fillPoly(self.alpha, [points], 255)
        cv2.polylines(self.alpha, [points], True, 255, width * self.factor)

    def ellipse(self, center, axes, color, width=2):
        center = tuple(int(v * self.factor) for v in center)
        axes = tuple(int(v * self.factor) for v in axes)
        for raster, fill, outline in ((self.color, color, self.ink), (self.alpha, 255, 255)):
            cv2.ellipse(raster, center, axes, 0, 0, 360, fill, -1)
            cv2.ellipse(raster, center, axes, 0, 0, 360, outline, width * self.factor)

    def line(self, points, color, width=2, outline=2):
        points = (np.asarray(points) * self.factor).astype(np.int32)
        cv2.polylines(self.color, [points], False, self.ink, (width + outline) * self.factor)
        cv2.polylines(self.color, [points], False, color, width * self.factor)
        cv2.polylines(self.alpha, [points], False, 255, (width + outline) * self.factor)

    def finish(self):
        alpha = self.alpha.astype(np.float32) / 255
        pixels = self.color.astype(np.float32) * alpha[..., None]
        return (cv2.resize(pixels, (128, 128), interpolation=cv2.INTER_AREA),
                cv2.resize(alpha, (128, 128), interpolation=cv2.INTER_AREA))


def _flat_figure(pose):
    canvas = _Canvas()
    skin, cloth, light = (101, 181, 222), (187, 170, 52), (230, 227, 212)
    canvas.line([(17, 124), (25, 5)], light, width=1)
    canvas.line([(48, 100), (45, 122), (35, 123)], (63, 76, 86), width=5)
    canvas.line([(73, 100), (77, 120), (87, 122)], (63, 76, 86), width=5)
    canvas.line([(44, 65), (30, 73), (23, 64)], skin, width=5)
    canvas.line([(80, 64), (97, 79), (105, 62)], skin, width=5)
    canvas.polygon([(43, 57), (80, 57), (87, 103), (39, 103)], cloth)
    canvas.polygon([(42, 64), (54, 72), (49, 101), (39, 103)], (145, 136, 43), width=1)
    canvas.ellipse((62, 35), (22, 23), skin)
    canvas.polygon([(43, 27), (46, 14), (57, 9), (78, 13), (83, 28), (68, 21), (59, 26)], (58, 65, 71))
    for x in (54, 71):
        canvas.ellipse((x, 35), (2, 3), (37, 42, 47), width=1)
    if pose == 0:
        canvas.line([(57, 45), (67, 45)], (50, 58, 66), width=1, outline=0)
    elif pose == 1:
        canvas.ellipse((62, 46), (4, 3), (56, 54, 104), width=1)
    elif pose == 2:
        canvas.line([(57, 45), (62, 49), (68, 44)], (50, 58, 66), width=1, outline=0)
    else:
        canvas.ellipse((62, 45), (5, 1), (83, 93, 139), width=1)
    return canvas.finish()


def _segmented_figure(pose):
    canvas = _Canvas()
    shell, panel, joint = (87, 85, 176), (188, 206, 214), (66, 79, 91)
    swing = (-7, 5, 10, -2)[pose]
    canvas.line([(49, 88), (43 + swing, 105), (40 + swing, 123)], joint, width=6)
    canvas.line([(73, 88), (80 - swing, 108), (91 - swing, 122)], joint, width=6)
    canvas.line([(41, 60), (23, 73 + swing), (11, 55 + swing)], shell, width=5)
    canvas.line([(81, 60), (99, 50 - swing), (117, 68 - swing)], shell, width=5)
    canvas.polygon([(42, 53), (79, 53), (84, 91), (39, 91)], shell)
    canvas.polygon([(49, 62), (71, 62), (73, 83), (47, 83)], panel, width=1)
    canvas.line([(60, 18), (62, 2)], panel, width=1)
    canvas.ellipse((62, 3), (2, 2), (81, 122, 235), width=1)
    canvas.polygon([(30, 15), (91, 15), (95, 48), (26, 48)], shell)
    canvas.polygon([(35, 24), (84, 24), (84, 39), (35, 39)], panel, width=1)
    eye_height = 3 if pose % 2 == 0 else 1
    for x in (46, 71):
        canvas.polygon([(x - 3, 30 - eye_height), (x + 3, 30 - eye_height),
                        (x + 3, 30 + eye_height), (x - 3, 30 + eye_height)], joint, width=1)
    canvas.line([(52, 43), (67, 43)], panel, width=1, outline=0)
    return canvas.finish()


def make_recovery_holdout():
    """Return three fresh-art cases with twelve adjacent observation pairs total."""
    sprites = dict(flat=[_flat_figure(pose) for pose in range(4)],
                   segmented=[_segmented_figure(pose) for pose in range(4)])
    specs = (
        _SceneSpec('holdout_ink_face', 8017, 5,
                   (_LayerSpec('figure', 'flat', (.47, .56), (-5.8, 1.1), 2),),
                   height=240, camera_velocity=(1.9, -.65)),
        _SceneSpec('holdout_layer_overlap', 8019, 5,
                   (_LayerSpec('rear', 'segmented', (.44, .59), (8.2, -.45), 2, space='world',
                               angle_velocity=-.039, log_scale_velocity=.025),
                    _LayerSpec('front', 'flat', (.62, .57), (-5.7, .35), 3,
                               angle_velocity=.028, log_scale_velocity=-.014)),
                   height=240, camera_velocity=(2.3, .4), noise_sigma=2.2),
        _SceneSpec('holdout_spaced_figures', 8039, 5,
                   (_LayerSpec('rear', 'flat', (.29, .65), (4.4, -1.3), 3, space='world',
                               pose_offset=2, pause=(1., 2.)),
                    _LayerSpec('front', 'segmented', (.74, .49), (-9.1, 2.2), 2, space='world',
                               pose_offset=1, vertical_wave=2.8)),
                   width=512, height=288, camera_velocity=(-.8, 1.4), camera_acceleration=.11,
                   camera_rotation=-.004, noise_sigma=.65),
    )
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
        cases.append(RecoveryCase(spec.name, observations, truth))
    return tuple(cases)
