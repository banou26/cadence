"""Known-layer material/placement controls for the native transfer adapter."""
import unittest

import cv2
import numpy as np

from cadence.cels import TransformTrack
from cadence.transfer_cels import (TransferDrawing, TransferLayer, TransferSceneRenderer,
                                    extract_transfer)


def translation(x=0, y=0):
    matrix = np.eye(3)
    matrix[:2, 2] = [x, y]
    return matrix


def track(first=0, last=0):
    return TransformTrack([0, 4], [translation(first), translation(last)])


def layer(name, drawing, motion=None):
    return TransferLayer(name, [drawing], [0], [0], motion or track())


class TransferCelTests(unittest.TestCase):
    def test_opaque_drawing_does_not_need_observed_background(self):
        image = np.full((12, 20, 3), 95, np.float32)
        drawing, report = extract_transfer(image, np.zeros((12, 20)), image * 0,
                                           np.zeros((12, 20), bool), np.ones((12, 20), bool))
        self.assertTrue(drawing.known.all())
        np.testing.assert_array_equal(drawing.offset, image)
        self.assertEqual(report['unknown_pixels'], 0)

    def test_additive_light_keeps_existing_background_not_an_opaque_patch(self):
        base = np.full((12, 20, 3), 40, np.float32)
        emission = np.full_like(base, [8, 13, 25])
        background = TransferDrawing(base, np.zeros((12, 20)))
        light = TransferDrawing(emission, np.ones((12, 20)))
        result = TransferSceneRenderer((12, 20), track(), [layer('bg', background), layer('light', light)]).render(1)
        np.testing.assert_array_equal(result.image, base + emission)
        self.assertTrue(result.known.all())

    def test_colored_transmission_and_emission_follow_direct_composition(self):
        base = np.full((12, 20, 3), [40, 80, 120], np.float32)
        q = np.full_like(base, [.25, .5, 1])
        p = np.full_like(base, [10, 20, 30])
        result = TransferSceneRenderer((12, 20), track(),
            [layer('bg', TransferDrawing(base, np.zeros((12, 20)))),
             layer('effect', TransferDrawing(p, q))]).render(2)
        np.testing.assert_array_equal(result.image, p + q * base)

    def test_unknown_background_is_not_hidden_by_additive_light(self):
        light = TransferDrawing(np.full((12, 20, 3), 10, np.float32), np.ones((12, 20)))
        renderer = TransferSceneRenderer((12, 20), track(), [layer('effect', light)])
        with self.assertRaises(ValueError):
            renderer.render(1)
        self.assertFalse(renderer.render(1, require_complete=False).known.any())

    def test_native_cropped_canvas_has_unknown_exterior_when_moved(self):
        drawing = TransferDrawing(np.full((12, 20, 3), 80, np.float32), np.zeros((12, 20)))
        renderer = TransferSceneRenderer((12, 20), track(), [layer('paint', drawing, track(0, 4))])
        result = renderer.render(2, require_complete=False)
        self.assertFalse(result.known[:, :2].any())
        self.assertTrue(result.known[:, 2:].all())
        with self.assertRaises(ValueError):
            renderer.render(2)

    def test_complete_canvas_exterior_is_transparent_without_darkening_background(self):
        base = TransferDrawing(np.full((12, 20, 3), 30, np.float32), np.zeros((12, 20)))
        light = TransferDrawing(np.full((4, 4, 3), 10, np.float32), np.ones((4, 4)), outside_known=True)
        result = TransferSceneRenderer((12, 20), track(), [layer('bg', base), layer('effect', light)]).render(0)
        self.assertTrue((result.image[:4, :4] == 40).all())
        self.assertTrue((result.image[4:] == 30).all())
        self.assertTrue(result.known.all())

    def test_no_source_timestamp_bypass_or_drawing_crossfade(self):
        base = TransferDrawing(np.zeros((16, 32, 3)), np.zeros((16, 32)))
        first = np.zeros((16, 32, 3), np.float32)
        first[4:10, 4:10] = [0, 0, 180]
        second = np.zeros_like(first)
        second[4:10, 12:18] = [0, 180, 0]
        q0 = np.ones((16, 32), np.float32)
        q0[4:10, 4:10] = 0
        q1 = np.ones((16, 32), np.float32)
        q1[4:10, 12:18] = 0
        drawings = [TransferDrawing(first, q0, outside_known=True),
                    TransferDrawing(second, q1, to_local=translation(-8), outside_known=True)]
        moving = TransferLayer('figure', drawings, [0, 2], [0, 1], track(0, 16))
        renderer = TransferSceneRenderer((16, 32), track(), [layer('bg', base), moving])
        for time in [0, .5, 1, 1.5, 2, 2.5, 3, 3.5]:
            result = renderer.render(time)
            color = 2 if time < 2 else 1
            yy, xx = np.nonzero(result.image[..., color] > 100)
            self.assertAlmostEqual(xx.mean(), 6.5 + 4 * time)
            self.assertFalse(result.image[..., 1 if color == 2 else 2].any())
            self.assertEqual(result.drawing_indices[-1], int(time >= 2))

    def test_combined_camera_placement_registration_is_one_raster_warp(self):
        rng = np.random.default_rng(2)
        pixels = rng.uniform(0, 120, (16, 32, 3)).astype(np.float32)
        drawing = TransferDrawing(pixels, np.zeros((16, 32)), to_local=translation(-2))
        moving = TransferLayer('paint', [drawing], [0], [0], track(0, 4), space='world')
        result = TransferSceneRenderer((16, 32), track(0, 2), [moving]).render(.5, require_complete=False)
        expected_matrix = translation(-1.25)
        expected = cv2.warpAffine(pixels, expected_matrix[:2], (32, 16), flags=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(result.image, expected)
        np.testing.assert_allclose(result.transforms[0], expected_matrix)

    def test_infeasible_extraction_does_not_silently_raise_opacity(self):
        image = np.full((8, 8, 3), 10, np.float32)
        q = np.ones((8, 8), np.float32)
        drawing, report = extract_transfer(image, q, image * 2, np.ones((8, 8), bool), np.ones((8, 8), bool))
        self.assertEqual(report['infeasible_pixels'], 64)
        self.assertFalse(drawing.known.any())
        np.testing.assert_array_equal(drawing.attenuation, np.ones((8, 8, 3)))

    def test_final_clipping_is_reported_not_hidden(self):
        base = TransferDrawing(np.full((8, 8, 3), 250, np.float32), np.zeros((8, 8)))
        glow = TransferDrawing(np.full((8, 8, 3), 20, np.float32), np.ones((8, 8)))
        result = TransferSceneRenderer((8, 8), track(), [layer('bg', base), layer('glow', glow)]).render(1)
        self.assertTrue(result.clipped.all())
        self.assertTrue((result.image == 255).all())

    def test_arrays_copied_and_readonly(self):
        p, q = np.zeros((8, 8, 3), np.float32), np.ones((8, 8), np.float32)
        drawing = TransferDrawing(p, q)
        p[:] = 100
        q[:] = 0
        self.assertFalse(drawing.offset.any())
        self.assertTrue((drawing.attenuation == 1).all())
        with self.assertRaises(ValueError):
            drawing.offset[:] = 5

    def test_observed_canvas_is_composited_without_extra_resampling(self):
        rng = np.random.default_rng(63)
        canvas = rng.uniform(0, 100, (12, 20, 3)).astype(np.float32)
        original = canvas.copy()
        support = np.ones((12, 20), bool)
        support[2, 3] = False
        glow = TransferDrawing(np.full_like(canvas, 4), np.ones((12, 20)))
        renderer = TransferSceneRenderer((12, 20), track(), [layer('light', glow)])
        result = renderer.render(1, require_complete=False, canvas=canvas, canvas_known=support)
        np.testing.assert_array_equal(result.image, original + 4)
        np.testing.assert_array_equal(result.known, support)
        np.testing.assert_array_equal(canvas, original)
        with self.assertRaises(ValueError):
            renderer.render(1, canvas=canvas, canvas_known=support)

    def test_observed_canvas_requires_explicit_matching_known_support(self):
        drawing = TransferDrawing(np.full((12, 20, 3), 40), np.zeros((12, 20)))
        renderer = TransferSceneRenderer((12, 20), track(), [layer('paint', drawing)])
        for canvas, known in [(np.zeros((12, 20, 3)), None),
                              (None, np.ones((12, 20), bool)),
                              (np.zeros((12, 20, 3)), np.ones((12, 20))),
                              (np.full((12, 20, 3), np.nan), np.ones((12, 20), bool))]:
            with self.assertRaises(ValueError):
                renderer.render(1, canvas=canvas, canvas_known=known)


if __name__ == '__main__':
    unittest.main()
