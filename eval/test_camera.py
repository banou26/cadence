"""Independent geometric controls for camera recovery and interpolation.

Run with ./py -m unittest eval.test_camera. Fixtures are generated from explicit
known transforms, without using camera estimation to create their reference.
"""
import unittest
import warnings

import cv2
import numpy as np

from cadence.camera import CameraEstimationError, CameraPath, estimate_camera


def texture(seed=731, height=240, width=320):
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.uniform(0, 255, (height, width, 3)).astype(np.float32),
                             (0, 0), 1.5)
    for _ in range(130):
        start = tuple(rng.integers([3, 3], [width - 3, height - 3]).tolist())
        end = tuple(rng.integers([3, 3], [width - 3, height - 3]).tolist())
        color = tuple(rng.uniform(20, 230, 3).tolist())
        cv2.line(image, start, end, color, 1, cv2.LINE_AA)
    return image


def transformed_frames(base, matrices, noise=0, foreground=None):
    rng = np.random.default_rng(934)
    frames = []
    for matrix in matrices:
        frame = cv2.warpAffine(base, matrix[:2], base.shape[1::-1],
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        if foreground is not None:
            image, ys, xs = foreground
            frame[ys, xs] = image
        frames.append(np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.float32))
    return frames


class CameraTests(unittest.TestCase):
    def assert_reprojection(self, actual, expected, tolerance):
        points = np.array([[30, 30, 1], [280, 30, 1], [30, 210, 1], [280, 210, 1]])
        error = np.linalg.norm(points @ actual[:2].T - points @ expected[:2].T, axis=1)
        self.assertLess(float(error.max()), tolerance)

    def test_noisy_pan_with_screen_held_foreground(self):
        base = texture()
        positions = np.array([[0, 0], [-5.25, 1.75], [-10.5, 3.5], [-15.75, 5.25]])
        expected = CameraPath.from_positions(positions)
        foreground = (texture(777, 130, 180), slice(65, 195), slice(65, 245))
        path = estimate_camera(transformed_frames(base, expected.matrices, 3.0, foreground))
        for actual, wanted in zip(path.matrices, expected.matrices):
            self.assert_reprojection(actual, wanted, 0.25)
        self.assertTrue(all(pair.status == 'ok' for pair in path.diagnostics))
        self.assertTrue(all(len(pair.hypotheses) >= 2 for pair in path.diagnostics))
        self.assertTrue(all(pair.confidence > 0.6 for pair in path.diagnostics))
        for pair in path.diagnostics:
            static = min(pair.hypotheses, key=lambda item: np.linalg.norm(item.matrix[:2, 2]))
            center = np.array([155, 130, 1])
            self.assertLess(np.linalg.norm(static.matrix[:2] @ center - center[:2]), 0.10)

    def test_similarity_zoom_and_rotation(self):
        matrices = []
        for index in range(5):
            matrix = np.eye(3)
            matrix[:2] = cv2.getRotationMatrix2D((160, 120), index * 0.7, 1.012 ** index)
            matrix[:2, 2] += [index * -2.5, index * 1.25]
            matrices.append(matrix)
        path = estimate_camera(transformed_frames(texture(), matrices, noise=2))
        for actual, expected in zip(path.matrices, matrices):
            self.assert_reprojection(actual, expected, 0.25)

    def test_redraws_resolve_a_foreground_that_wins_individual_pairs(self):
        expected = CameraPath.from_positions([[-3.75 * index, 0] for index in range(10)])
        frames = transformed_frames(texture(), expected.matrices, noise=1)
        for index, frame in enumerate(frames):
            frame[20:220, 35:285] = texture(800 + index // 3, 200, 250)
        independent = estimate_camera(frames, model='translation', temporal_weight=0)
        path = estimate_camera(frames, model='translation')
        self.assertGreater(np.linalg.norm(independent.matrices[-1, :2, 2]
                                          - expected.matrices[-1, :2, 2]), 10)
        self.assertLess(np.linalg.norm(path.matrices[-1, :2, 2]
                                       - expected.matrices[-1, :2, 2]), 0.5)
        self.assertTrue(any(pair.selected != 0 for pair in path.diagnostics))

    def test_static_noisy_frames_do_not_drift(self):
        expected = np.repeat(np.eye(3)[None], 8, axis=0)
        path = estimate_camera(transformed_frames(texture(), expected, noise=5))
        for matrix in path.matrices:
            self.assert_reprojection(matrix, np.eye(3), 0.15)
        self.assertTrue(all(pair.confidence > 0.7 for pair in path.diagnostics))

    def test_missing_texture_is_reported(self):
        frames = [np.full((96, 128, 3), 100, np.float32) for _ in range(2)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            path = estimate_camera(frames)
        self.assertEqual(path.diagnostics[0].status, 'insufficient_texture')
        self.assertEqual(path.diagnostics[0].confidence, 0)
        self.assertEqual(len(caught), 1)
        with self.assertRaises(CameraEstimationError):
            estimate_camera(frames, strict=True)

    def test_interpolation_preserves_sources_and_short_angle_path(self):
        matrices = []
        for degrees, scale, translation in [(179, 1, [0, 2]), (-179, 4, [10, 6])]:
            radians = np.deg2rad(degrees)
            a, b = scale * np.cos(radians), scale * np.sin(radians)
            matrices.append([[a, -b, translation[0]], [b, a, translation[1]], [0, 0, 1]])
        path = CameraPath.from_matrices(matrices)
        np.testing.assert_array_equal(path.at(0), matrices[0])
        np.testing.assert_array_equal(path.at(1), matrices[1])
        np.testing.assert_allclose(path.at(0.5), [[-2, 0, 5], [0, -2, 4], [0, 0, 1]], atol=1e-12)
        with self.assertRaises(ValueError):
            path.at(-0.1)
        with self.assertRaises(ValueError):
            path.at(1.01)

    def test_rejects_non_similarity_and_wrong_pixel_scale(self):
        with self.assertRaises(ValueError):
            CameraPath.from_matrices([[[1, 0.1, 0], [0, 1, 0], [0, 0, 1]]])
        with self.assertRaises(ValueError):
            estimate_camera([np.full((96, 128, 3), 1000, np.float32)])


if __name__ == '__main__':
    unittest.main()
