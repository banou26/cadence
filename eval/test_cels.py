"""Placement changes continuously while exact cel artwork changes discretely."""
import unittest

import cv2
import numpy as np

from cadence.cels import CelDrawing, CelLayer, CelSceneRenderer, TransformTrack


def translation(x=0, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def constant_track(matrix=None, start=0, end=4):
    matrix = translation() if matrix is None else matrix
    return TransformTrack([start, end], [matrix, matrix])


def solid(color, shape=(7, 7), alpha=1):
    a = np.full(shape, alpha, np.float32)
    return CelDrawing(np.broadcast_to(np.array(color, np.float32), (*shape, 3)) * a[..., None], a)


def background(shape=(32, 48)):
    return CelLayer('background', [solid([12, 24, 36], shape)], [0], [0], constant_track())


class CelMotionTests(unittest.TestCase):
    def test_sparse_time_keys_interpolate_real_time_not_key_index(self):
        track = TransformTrack([0, 1, 4], [translation(0), translation(12), translation(24)])
        self.assertEqual(track.at(.5)[0, 2], 6)
        self.assertEqual(track.at(2.5)[0, 2], 18)
        for time in (-1, 4.1, np.nan):
            with self.assertRaises(ValueError):
                track.at(time)

    def test_rotation_and_scale_interpolate_without_affine_shear(self):
        def similarity(degrees, scale):
            angle = np.deg2rad(degrees)
            return np.array([[scale * np.cos(angle), -scale * np.sin(angle), 0],
                             [scale * np.sin(angle), scale * np.cos(angle), 0], [0, 0, 1]])
        track = TransformTrack([0, 4], [similarity(170, 1), similarity(-170, 4)])
        np.testing.assert_allclose(track.at(2), similarity(180, 2), atol=1e-12)

    def test_same_art_moves_at_fractional_and_repeated_exposure_times(self):
        drawing = solid([190, 65, 20])
        motion = TransformTrack([0, 4], [translation(5, 10), translation(21, 10)])
        actor = CelLayer('actor', [drawing], [0], [0], motion, space='screen')
        renderer = CelSceneRenderer((32, 48), constant_track(), [background(), actor])
        original = drawing.premultiplied.copy()
        for time in (0, .5, 1, 1.5, 2, 4):
            frame = renderer.render(time)
            x = int(5 + 4 * time)
            np.testing.assert_array_equal(frame.image[10:17, x:x + 7], original)
            self.assertEqual(frame.drawing_indices, (0, 0))
            self.assertEqual(frame.transforms[1][0, 2], x)
            self.assertTrue(frame.known.all())
        np.testing.assert_array_equal(drawing.premultiplied, original)
        self.assertFalse(drawing.premultiplied.flags.writeable)

    def test_no_next_art_blending_and_no_pose_centroid_anchor_shift(self):
        first, second = solid([210, 20, 20]), solid([20, 20, 210], (7, 11))
        motion = TransformTrack([0, 4], [translation(5, 10), translation(21, 10)])
        actor = CelLayer('actor', [first, second], [0, 2], [0, 1], motion)
        renderer = CelSceneRenderer((32, 48), constant_track(), [background(), actor])
        before, after = renderer.render(1.5), renderer.render(2)
        np.testing.assert_array_equal(before.image[12, 13], [210, 20, 20])
        np.testing.assert_array_equal(after.image[12, 15], [20, 20, 210])
        self.assertEqual(actor.drawing_at(np.nextafter(2., 0)), 0)
        self.assertEqual(actor.drawing_at(2), 1)
        self.assertEqual(after.transforms[1][0, 2], 13)

    def test_world_cel_composes_camera_and_screen_cel_does_not(self):
        camera = TransformTrack([0, 4], [translation(), translation(-8, 0)])
        plate = CelLayer('background', [solid([12, 24, 36], (32, 72))], [0], [0], constant_track())
        world = CelLayer('world', [solid([200, 10, 10])], [0], [0],
                         TransformTrack([0, 4], [translation(10, 3), translation(26, 3)]))
        screen = CelLayer('screen', [solid([10, 200, 10])], [0], [0],
                          TransformTrack([0, 4], [translation(10, 20), translation(26, 20)]), space='screen')
        frame = CelSceneRenderer((32, 48), camera, [plate, world, screen]).render(2)
        self.assertEqual(frame.transforms[1][0, 2], 14)
        self.assertEqual(frame.transforms[2][0, 2], 18)

    def test_registration_preserves_anchor_across_different_raster_crops(self):
        first = solid([200, 25, 75])
        pixels = np.zeros((9, 13, 3), np.float32)
        alpha = np.zeros((9, 13), np.float32)
        pixels[1:8, 3:10], alpha[1:8, 3:10] = first.premultiplied, 1
        second = CelDrawing(pixels, alpha, to_local=translation(-3, -1))
        actor = CelLayer('actor', [first, second], [0, 2], [0, 1], constant_track(translation(10, 10)))
        renderer = CelSceneRenderer((32, 48), constant_track(), [background(), actor])
        np.testing.assert_array_equal(renderer.render(1.999).image, renderer.render(2).image)

    def test_occlusion_order_and_disocclusion_use_underlying_layer(self):
        back = CelLayer('back', [solid([180, 40, 30], (10, 20))], [0], [0], constant_track(translation(8, 9)))
        front = CelLayer('front', [solid([15, 180, 50], (10, 10))], [0], [0],
                         TransformTrack([0, 4], [translation(8, 9), translation(28, 9)]))
        renderer = CelSceneRenderer((32, 48), constant_track(), [background(), back, front])
        np.testing.assert_array_equal(renderer.render(0).image[12, 12], [15, 180, 50])
        np.testing.assert_array_equal(renderer.render(2).image[12, 12], [180, 40, 30])

    def test_shared_premultiplied_sampling_has_no_transparent_color_fringe(self):
        sprite = solid([200, 100, 50], (3, 3))
        actor = CelLayer('actor', [sprite], [0], [0], constant_track(translation(8.5, 9.5)))
        frame = CelSceneRenderer((32, 48), constant_track(), [background(), actor]).render(1)
        expected = np.array([200, 100, 50]) * .25 + np.array([12, 24, 36]) * .75
        np.testing.assert_array_equal(frame.image[9, 8], expected)
        self.assertTrue(frame.known.all())

    def test_unknown_hidden_background_is_not_invented_at_disocclusion(self):
        known = np.ones((32, 48), bool)
        known[9:19, 8:18] = False
        plate = CelDrawing(np.full((32, 48, 3), 50, np.float32), np.ones((32, 48), np.float32), known=known)
        background_layer = CelLayer('background', [plate], [0], [0], constant_track())
        front = CelLayer('actor', [solid([200, 50, 25], (10, 10))], [0], [0],
                         TransformTrack([0, 4], [translation(8, 9), translation(28, 9)]))
        renderer = CelSceneRenderer((32, 48), constant_track(), [background_layer, front])
        self.assertTrue(renderer.render(0).known.all())
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            renderer.render(2)
        self.assertFalse(renderer.render(2, require_complete=False).known[12, 12])

    def test_invalid_data_and_unsupported_motion_are_rejected(self):
        for times in ([0, 0], [1, 0], [0, np.nan]):
            with self.assertRaises(ValueError):
                TransformTrack(times, [translation(), translation()])
        with self.assertRaises(ValueError):
            CelDrawing(np.ones((4, 4, 3), np.float32), np.zeros((4, 4), np.float32))
        with self.assertRaises(ValueError):
            CelLayer('actor', [solid([1, 2, 3])], [0, 2], [0, 1], constant_track())
        with self.assertRaises(ValueError):
            CelSceneRenderer((32, 48), constant_track(), [background(), background()])


if __name__ == '__main__':
    unittest.main()
