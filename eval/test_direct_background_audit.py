"""Direct-donor sampling checks independent raw footprints and canvas semantics."""
import unittest

import cv2
import numpy as np

from cadence.cels import TransformTrack
from cadence.transfer_cels import TransferDrawing, TransferLayer, TransferSceneRenderer
from probes.render_battle_layers import direct_background


def matrix(scale=1., angle=0., xy=(0, 0)):
    c, s = np.cos(angle), np.sin(angle)
    result = np.eye(3)
    result[:2, :2] = scale * np.asarray([[c, -s], [s, c]])
    result[:2, 2] = xy
    return result


def warp(image, transform, shape):
    return cv2.warpAffine(image, transform[:2], shape[::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def fixed(transform=None):
    transform = np.eye(3) if transform is None else transform
    return TransformTrack([0, 1], [transform, transform])


class DirectBackgroundAuditTests(unittest.TestCase):
    def test_downsampled_plate_cannot_certify_new_unobserved_raw_donor_sample(self):
        shape = (12, 16)
        donor = np.full((*shape, 3), 30, np.float32)
        donor[:, 1::2] = 220
        native_clean = np.ones(shape, bool)
        native_clean[:, 1::2] = False
        cameras = np.stack([matrix(), matrix(.5)])
        plate_known = warp(native_clean.astype(np.float32), cameras[1], shape) == 1
        target = matrix(.5, xy=(.5, 0))
        images = {0:donor, 1:np.full_like(donor, 90)}
        args = (images, cameras, target, 1, np.ones(shape, np.float32), plate_known, np.zeros(shape, np.int16))
        naive, naive_known, _ = direct_background(*args, {0:np.ones(shape, bool)})
        actual, actual_known, _ = direct_background(*args, {0:native_clean})
        self.assertTrue(naive_known[2, 2])
        self.assertEqual(float(naive[2, 2, 0]), 220)
        self.assertFalse(actual_known[2, 2])
        np.testing.assert_array_equal(actual[2, 2], [0, 0, 0])

    def test_noncommuting_native_donor_transform_and_validity_match_direct_sampling(self):
        shape = (36, 48)
        rng = np.random.default_rng(131)
        images = {index:rng.uniform(0, 180, (*shape, 3)).astype(np.float32) for index in (0, 1)}
        cameras = np.stack([matrix(.91, .21, (2, -1)), matrix(1.13, -.13, (-2, 3))])
        target = matrix(1.02, .09, (1, 2))
        clean = np.ones(shape, bool)
        clean[15:19, 20:25] = False
        alpha = np.ones(shape, np.float32)
        pixels, known, _ = direct_background(images, cameras, target, 1, alpha, np.ones(shape, bool),
                                              np.zeros(shape, np.int16), {0:clean})
        selection_transform = target @ np.linalg.inv(cameras[1])
        raw_transform = target @ np.linalg.inv(cameras[0])
        expected_known = ((warp(np.ones(shape, np.float32), selection_transform, shape) == 1)
                          & (warp(clean.astype(np.float32), raw_transform, shape) == 1))
        expected_pixels = warp(images[0], raw_transform, shape)
        np.testing.assert_array_equal(known, expected_known)
        np.testing.assert_array_equal(pixels[known], expected_pixels[known])
        self.assertTrue(known.any())
        self.assertFalse(pixels[~known].any())

    def test_fractional_donor_selection_boundary_stays_unknown_without_rgb_blending(self):
        shape = (16, 24)
        images = {0:np.full((*shape, 3), 30, np.float32), 1:np.full((*shape, 3), 210, np.float32)}
        selection = np.zeros(shape, np.int16)
        selection[:, 12:] = 1
        pixels, known, counts = direct_background(images, np.stack([matrix(), matrix()]), matrix(xy=(.5, 0)),
            0, np.ones(shape, np.float32), np.ones(shape, bool), selection,
            {0:np.ones(shape, bool), 1:np.ones(shape, bool)})
        self.assertFalse(known[:, 12].any())
        self.assertEqual(set(np.unique(pixels[known])), {30, 210})
        self.assertEqual(set(counts), {0, 1})

    def test_canvas_is_not_camera_warped_again_and_metadata_lists_only_rendered_layers(self):
        shape = (16, 24)
        canvas = np.random.default_rng(15).uniform(0, 150, (*shape, 3)).astype(np.float32)
        original = canvas.copy()
        known = np.ones(shape, bool)
        drawing = TransferDrawing(np.zeros((*shape, 3)), np.ones(shape), outside_known=True)
        foreground = TransferLayer('foreground', [drawing], [0], [0], fixed())
        renderer = TransferSceneRenderer(shape, fixed(matrix(xy=(4, 2))), [foreground])
        result = renderer.render(.5, canvas=canvas, canvas_known=known)
        np.testing.assert_array_equal(result.image, canvas)
        np.testing.assert_array_equal(result.known, known)
        np.testing.assert_array_equal(canvas, original)
        self.assertEqual(result.drawing_indices, (0,))
        self.assertEqual(len(result.transforms), 1)
        np.testing.assert_array_equal(result.transforms[0], np.eye(3))

    def test_unknown_canvas_is_only_hidden_by_known_opaque_foreground(self):
        shape = (12, 18)
        canvas = np.full((*shape, 3), 120, np.float32)
        support = np.zeros(shape, bool)
        p, q = np.zeros_like(canvas), np.ones(shape, np.float32)
        p[4:8, 5:10] = 40
        q[4:8, 5:10] = 0
        drawing = TransferDrawing(p, q, outside_known=True)
        foreground = TransferLayer('foreground', [drawing], [0], [0], fixed())
        renderer = TransferSceneRenderer(shape, fixed(), [foreground])
        result = renderer.render(.5, require_complete=False, canvas=canvas, canvas_known=support)
        expected = np.zeros(shape, bool)
        expected[4:8, 5:10] = True
        np.testing.assert_array_equal(result.known, expected)
        self.assertFalse(support.any())
        with self.assertRaises(ValueError):
            renderer.render(.5, canvas=canvas, canvas_known=support)

    def test_canvas_pixels_and_support_cannot_be_supplied_independently(self):
        shape = (12, 18)
        drawing = TransferDrawing(np.zeros((*shape, 3)), np.ones(shape), outside_known=True)
        foreground = TransferLayer('foreground', [drawing], [0], [0], fixed())
        renderer = TransferSceneRenderer(shape, fixed(), [foreground])
        for options in [dict(canvas=np.zeros((*shape, 3))), dict(canvas_known=np.ones(shape, bool)),
                        dict(canvas=np.zeros((*shape, 3)), canvas_known=np.ones(shape, np.uint8))]:
            with self.assertRaises(ValueError):
                renderer.render(.5, **options)


if __name__ == '__main__':
    unittest.main()
