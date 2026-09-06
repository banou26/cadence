"""Independent motion-label controls and interchangeable graph solver checks."""
import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath
from cadence.segmentation import _complete_support, _cut, _maxflow, segment_screen


def make_scene(isolated=False, correlated_grain=False):
    """Composite observed frames; the returned geometry is used only for scoring."""
    rng = np.random.default_rng(114)
    count, height, width = 8, 112, 192
    yy, xx = np.mgrid[:height, :width + 100].astype(np.float32)
    painting = np.stack((100 + 3 * np.sin(xx / 19), 85 + 3 * np.sin(xx / 29),
                         65 + 2 * np.cos(xx / 23)), axis=-1)
    for x in range(0, width + 100, 17):
        cv2.line(painting, (x, 80), (x + 4, height), (54, 66, 74), 2)
    shared = rng.normal(0, 1.1 if correlated_grain else 0.0, (height, width, 3))
    frames, truth = [], []
    for frame in range(count):
        background = cv2.warpAffine(painting, np.float32([[1, 0, 3 * frame - 32], [0, 1, 0]]),
                                     (width, height), flags=cv2.INTER_LINEAR)
        alpha = np.zeros((height, width), np.uint8)
        drawing = background.copy()
        x = 66 if isolated and frame == 0 else 82
        cv2.rectangle(alpha, (x, 34), (x + 54, 110), 1, -1)
        cv2.rectangle(drawing, (x, 34), (x + 54, 110), (185, 175, 205), -1)
        cv2.rectangle(drawing, (x, 34), (x + 54, 110), (20, 24, 30), 2)
        for y in range(43, 106, 12):
            cv2.line(drawing, (x + 5, y), (x + 46, y + 3), (74, 89, 102), 2)
        frames.append(np.clip(drawing + shared + rng.normal(0, .25, drawing.shape), 0, 255))
        truth.append(alpha.astype(bool))
    matrices = np.repeat(np.eye(3)[None], count, axis=0)
    matrices[:, 0, 2] = np.arange(count) * 3
    return np.asarray(frames, np.float32), CameraPath(matrices), np.asarray(truth)


def cut_energy(image, score, mask, smoothness):
    """Evaluate quantized binary energy independently of either flow solver."""
    unary = np.where(mask, np.maximum(-score, 0), np.maximum(score, 0))
    total = int(np.rint(unary * 100).sum())
    for axis in (0, 1):
        delta = np.diff(image, axis=axis)
        weights = smoothness * np.exp(-np.sum(delta ** 2, axis=2) / 288) + .02
        boundary = np.diff(mask.astype(np.int8), axis=axis) != 0
        total += int(np.rint(weights * 100)[boundary].sum())
    return total


def make_future_color_match(entering):
    """World drawings whose unrelated future colors match an earlier screen patch."""
    count, height, width = 6, 96, 160
    yy, xx = np.mgrid[:height, :width + 64].astype(np.float32)
    painting = np.stack((50 + 8 * np.sin(xx / 7), 62 + 6 * np.cos(yy / 9),
                         70 + 7 * np.sin(xx / 11)), axis=-1)
    world_x = width + 2 if entering else width - 32
    frames = []
    for frame in range(count):
        source = painting.copy()
        color = (30, 90, 190) if frame < 2 else (180, 110, 35)
        cv2.rectangle(source, (world_x, 33), (world_x + 5, 70), color, -1)
        cv2.rectangle(source, (world_x + 16, 33), (world_x + 21, 70), (33, 93, 193), -1)
        image = cv2.warpAffine(source, np.float32([[1, 0, -8 * frame], [0, 1, 0]]),
                               (width, height), flags=cv2.INTER_LINEAR)
        if frame == 1:
            x0, x1 = max(0, world_x - 8), min(width, world_x - 8 + 6)
            image[33:71, x0:x1] += 3
        frames.append(image)
    matrices = np.repeat(np.eye(3)[None], count, axis=0)
    matrices[:, 0, 2] = -8 * np.arange(count)
    region = np.zeros((height, width), bool)
    region[35:69, max(0, world_x - 8):min(width, world_x - 2)] = True
    return np.stack(frames), CameraPath(matrices), region


class ScreenSegmentationTests(unittest.TestCase):
    def test_correlated_screen_grain_does_not_label_sky(self):
        frames, camera, truth = make_scene(correlated_grain=True)
        masks, _ = segment_screen(frames, camera)
        self.assertLess(float(masks[:, :25].mean()), .01)
        self.assertGreater(float((masks & truth).sum() / truth.sum()), .93)

    def test_isolated_redraw_inherits_observed_track_mode(self):
        frames, camera, truth = make_scene(isolated=True)
        masks, diagnostics = segment_screen(frames, camera)
        self.assertGreater(diagnostics[0]['propagated_pixels'], 0)
        self.assertGreater(float((masks[0] & truth[0]).sum() / truth[0].sum()), .75)
        self.assertLess(float(masks[0, :25].mean()), .01)

    def test_future_color_match_cannot_replace_adjacent_motion_evidence(self):
        for entering in (False, True):
            with self.subTest(entering=entering):
                frames, camera, region = make_future_color_match(entering)
                masks, _ = segment_screen(frames, camera)
                self.assertLess(float(masks[1][region].mean()), .05)

    def test_adjacent_screen_hold_remains_valid_at_image_boundary(self):
        frames, camera, truth = make_scene()
        frames, truth = frames[:, :, 100:], truth[:, :, 100:]
        masks, _ = segment_screen(frames, camera)
        border_drawing = truth.copy()
        border_drawing[:, :, 6:] = False
        self.assertGreater(float((masks & border_drawing).sum() / border_drawing.sum()), .90)

    def test_experimental_new_thin_stroke_inherits_attached_screen_layer(self):
        frames, camera, _ = make_scene()
        stroke = np.zeros(frames.shape[1:3], np.uint8)
        points = np.array([[84, 59], [57, 42], [43, 4]], np.int32)
        cv2.polylines(stroke, [points], False, 1, 1)
        frames[3][stroke.astype(bool)] = [18, 23, 30]
        masks, diagnostics = segment_screen(frames, camera, complete_redraw_support=True)
        self.assertGreater(float(masks[3][stroke.astype(bool)].mean()), .95)
        self.assertGreater(diagnostics[3]['attached_redraw_pixels'], 0)

    def test_default_does_not_infer_attachment_for_an_unobserved_stroke(self):
        frames, camera, _ = make_scene()
        stroke = np.zeros(frames.shape[1:3], np.uint8)
        points = np.array([[84, 59], [57, 42], [43, 4]], np.int32)
        cv2.polylines(stroke, [points], False, 1, 1)
        frames[3][stroke.astype(bool)] = [18, 23, 30]
        _, diagnostics = segment_screen(frames, camera)
        self.assertEqual(diagnostics[3]['attached_redraw_pixels'], 0)
        self.assertFalse(diagnostics[3]['experimental_redraw_completion'])

    def test_tiny_observed_screen_structure_is_not_removed_by_area(self):
        frames, camera, _ = make_scene()
        frames[:, 15, 42:44] = [12, 15, 19]
        masks, _ = segment_screen(frames, camera)
        self.assertTrue(masks[3, 15, 42:44].all())

    def test_neutral_hole_fill_preserves_positive_world_evidence(self):
        support = np.zeros((30, 40), bool)
        support[4:26, 4:36] = True
        support[10:13, 10:13] = support[10:13, 25:28] = False
        score = np.where(support, 2., -2.).astype(np.float32)
        score[10:13, 10:13] = 0
        completed, _, filled = _complete_support(support, score, np.zeros_like(score), 1.)
        self.assertTrue(completed[10:13, 10:13].all())
        self.assertFalse(completed[10:13, 25:28].any())
        self.assertEqual(filled, 9)

    def test_experimental_attachment_cannot_override_world_evidence(self):
        support = np.zeros((24, 40), bool)
        support[8:17, 5:14] = True
        score = np.zeros(support.shape, np.float32)
        score[support] = 2
        score[11:14, 14:34] = -1
        error = np.zeros_like(score)
        error[support] = 20
        error[11:14, 14:34] = 20
        completed, attached, _ = _complete_support(support, score, error, 1.)
        np.testing.assert_array_equal(completed, support)
        self.assertEqual(attached, 0)

    @unittest.skipIf(_maxflow is None, 'optional PyMaxflow is not installed')
    def test_solver_orientation_and_identical_energy(self):
        image = np.zeros((20, 32, 3), np.float32)
        score = np.full((20, 32), -3., np.float32)
        score[:, :16] = 3
        for backend in ('scipy', 'pymaxflow'):
            mask = _cut(image, score, .2, backend)
            np.testing.assert_array_equal(mask, score > 0)
        rng = np.random.default_rng(971)
        image = cv2.GaussianBlur(rng.uniform(30, 210, (35, 47, 3)).astype(np.float32), (0, 0), 1)
        score = cv2.GaussianBlur(rng.normal(0, 2, (35, 47)).astype(np.float32), (0, 0), 1)
        first = _cut(image, score, 1.5, 'scipy')
        second = _cut(image, score, 1.5, 'pymaxflow')
        self.assertEqual(cut_energy(image, score, first, 1.5), cut_energy(image, score, second, 1.5))


if __name__ == '__main__':
    unittest.main()
