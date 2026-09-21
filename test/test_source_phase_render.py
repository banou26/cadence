from dataclasses import replace
import unittest

import numpy as np

from plate_alpha import over_state
from source_phase_render import over_phase, phase_sample


class SourcePhaseRenderTests(unittest.TestCase):
    def drawing(self, height=3, width=4):
        rng = np.random.default_rng(17)
        return rng.integers(0, 65536, (height, width, 4), dtype=np.uint16)

    def test_zero_phase_exactly_matches_existing_compositor(self):
        drawing = self.drawing()
        for x, y in ((2, 3), (-2, -1), (7, 8), (40, 40)):
            opacity = np.full((9, 10), .7, np.float32)
            color = np.full((9, 10, 3), 90., np.float32)
            expected_color, expected_opacity = color.copy(), opacity.copy()
            over_state(expected_color, expected_opacity, drawing, x, y)
            sampled = phase_sample(drawing)
            over_phase(color, opacity, sampled, x, y)
            np.testing.assert_array_equal(color, expected_color)
            np.testing.assert_array_equal(opacity, expected_opacity)
            self.assertEqual(sampled.offset, (0, 0))
            self.assertTrue((sampled.source_validity == 1).all())

    def test_integer_phase_is_exact_translation_and_sign_is_source_read_direction(self):
        drawing = self.drawing()
        zero = phase_sample(drawing)
        shifted = phase_sample(drawing, 2, -3)
        self.assertEqual(shifted.offset, (-2, 3))
        np.testing.assert_array_equal(shifted.color, zero.color)
        np.testing.assert_array_equal(shifted.alpha, zero.alpha)
        color, alpha = np.zeros((10, 12, 3), np.float32), np.zeros((10, 12), np.float32)
        expected_color, expected_alpha = color.copy(), alpha.copy()
        over_phase(color, alpha, shifted, 5, 2)
        over_state(expected_color, expected_alpha, drawing, 3, 5)
        np.testing.assert_array_equal(color, expected_color)
        np.testing.assert_array_equal(alpha, expected_alpha)

    def test_half_pixel_sample_has_known_weights_and_both_edges_survive(self):
        drawing = np.array([[[10, 20, 30, 255], [110, 120, 130, 255]]], np.uint16) * 257
        sample = phase_sample(drawing, .5, 0)
        self.assertEqual(sample.offset, (-1, 0))
        self.assertEqual(sample.color.shape, (1, 3, 3))
        np.testing.assert_allclose(sample.color[0], [[5, 10, 15], [60, 70, 80], [55, 60, 65]], atol=1e-6)
        np.testing.assert_array_equal(sample.alpha[0], [.5, 1, .5])
        np.testing.assert_array_equal(sample.source_validity[0], [.5, 1, .5])
        np.testing.assert_array_equal(sample.identity_support[0], [False, True, False])

    def test_single_pixel_half_shift_expands_two_axes_without_cropping(self):
        drawing = np.array([[[40, 80, 120, 255]]], np.uint16) * 257
        sample = phase_sample(drawing, .5, -.5)
        self.assertEqual(sample.offset, (-1, 0))
        self.assertEqual(sample.alpha.shape, (2, 2))
        np.testing.assert_array_equal(sample.alpha, np.full((2, 2), .25, np.float32))
        np.testing.assert_array_equal(sample.color, np.tile([10, 20, 30], (2, 2, 1)))
        self.assertAlmostEqual(float(sample.alpha.sum()), 1.)

    def test_hidden_rgb_does_not_bleed_from_transparent_drawing_pixels(self):
        drawing = np.array([[[0, 0, 255, 255], [255, 0, 0, 0]]], np.uint16) * 257
        sample = phase_sample(drawing, -.5, 0)
        self.assertTrue((sample.color[..., 0] == 0).all())
        self.assertTrue((sample.color[..., 1] == 0).all())
        np.testing.assert_allclose(sample.color[..., 2], 255 * sample.alpha, atol=1e-6)
        self.assertEqual(sample.source_validity[0, 1], 1.)
        self.assertEqual(sample.alpha[0, 1], .5)
        self.assertFalse(sample.identity_support[0, 1])

    def test_partial_matte_over_known_background_remains_fully_known(self):
        drawing = np.array([[[0, 0, 255, 255]]], np.uint16) * 257
        sample = phase_sample(drawing, .5, 0)
        color = np.full((1, 4, 3), [255., 0., 0.], np.float32)
        opacity = np.ones((1, 4), np.float32)
        over_phase(color, opacity, sample, 2, 0)
        np.testing.assert_array_equal(opacity, np.ones_like(opacity))
        np.testing.assert_array_equal(color[0, 1:3], [[127.5, 0, 127.5], [127.5, 0, 127.5]])
        self.assertTrue((sample.source_validity < 1).all())

    def test_partial_matte_over_unknown_background_keeps_fractional_scene_coverage(self):
        drawing = np.full((1, 1, 4), 65535, np.uint16)
        color, opacity = np.zeros((1, 4, 3), np.float32), np.zeros((1, 4), np.float32)
        over_phase(color, opacity, phase_sample(drawing, .5), 2, 0)
        np.testing.assert_array_equal(opacity, [[0, .5, .5, 0]])
        np.testing.assert_allclose(color, opacity[..., None] * np.full((1, 4, 3), 255.), atol=1e-6)

    def test_negative_placement_and_frame_clipping_equal_large_canvas_crop(self):
        drawing = self.drawing(4, 5)
        sampled = phase_sample(drawing, .5, -.5)
        for x, y in ((-3, -2), (-1, 2), (4, 3), (20, 20)):
            large_color = np.full((30, 30, 3), 40., np.float32)
            large_alpha = np.ones((30, 30), np.float32)
            small_color = np.full((5, 6, 3), 40., np.float32)
            small_alpha = np.ones((5, 6), np.float32)
            over_phase(large_color, large_alpha, sampled, x + 10, y + 10)
            over_phase(small_color, small_alpha, sampled, x, y)
            np.testing.assert_array_equal(small_color, large_color[10:15, 10:16])
            np.testing.assert_array_equal(small_alpha, large_alpha[10:15, 10:16])

    def test_premultiplied_color_and_alpha_ranges_and_source_immutability(self):
        drawing = self.drawing(13, 15)
        saved = drawing.copy()
        for dx, dy in ((.2, -.3), (-.5, .5), (4.01, -3.8)):
            sample = phase_sample(drawing, dx, dy)
            self.assertEqual(sample.color.dtype, np.float32)
            self.assertEqual(sample.alpha.dtype, np.float32)
            self.assertEqual(sample.source_validity.dtype, np.float32)
            self.assertTrue(np.isfinite(sample.color).all())
            self.assertTrue((sample.color >= 0).all())
            self.assertTrue((sample.color <= 255 * sample.alpha[..., None] + 1e-4).all())
            self.assertTrue(((sample.alpha >= 0) & (sample.alpha <= 1)).all())
            self.assertTrue(((sample.source_validity >= 0) & (sample.source_validity <= 1)).all())
        np.testing.assert_array_equal(drawing, saved)

    def test_opaque_interior_stays_opaque_and_transparent_interior_is_observed(self):
        drawing = np.full((7, 8, 4), 65535, np.uint16)
        sample = phase_sample(drawing, .5, .5)
        self.assertTrue(sample.identity_support[1:-1, 1:-1].all())
        drawing[..., 3] = 0
        transparent = phase_sample(drawing, .5, .5)
        self.assertTrue((transparent.color == 0).all())
        self.assertTrue((transparent.alpha == 0).all())
        self.assertTrue((transparent.source_validity[1:-1, 1:-1] == 1).all())
        self.assertFalse(transparent.identity_support.any())

    def test_invalid_source_and_phase_inputs_refuse(self):
        drawing = self.drawing()
        for invalid in (drawing.astype(np.uint8), drawing[..., :3], drawing[:0], None):
            with self.assertRaises(ValueError):
                phase_sample(invalid)
        for phase in (float('nan'), float('inf'), True, '0.5'):
            with self.assertRaises(ValueError):
                phase_sample(drawing, phase)

    def test_invalid_canvas_or_noninteger_placement_refuse(self):
        sample = phase_sample(self.drawing())
        color, alpha = np.zeros((5, 5, 3), np.float32), np.zeros((5, 5), np.float32)
        with self.assertRaises(ValueError):
            over_phase(color, alpha, sample, .5, 0)
        with self.assertRaises(ValueError):
            over_phase(color.astype(np.float64), alpha, sample, 0, 0)
        alpha[0, 0] = 2
        with self.assertRaises(ValueError):
            over_phase(color, alpha, sample, 0, 0)

    def test_tiny_outside_phase_cannot_round_up_to_whole_source_identity(self):
        sample = phase_sample(np.full((4, 4, 4), 65535, np.uint16), -1e-8, 0)
        self.assertFalse(sample.source_whole[:, 0].any())
        self.assertFalse(sample.identity_support[:, 0].any())

    def test_tiny_nonopaque_tap_cannot_round_up_to_opaque_identity(self):
        drawing = np.full((4, 4, 4), 65535, np.uint16)
        drawing[:, 0, 3] = 65534
        sample = phase_sample(drawing, -1e-7, 0)
        self.assertTrue(sample.source_whole[:, 1].all())
        self.assertFalse(sample.opaque_source[:, 1].any())
        self.assertFalse(sample.identity_support[:, 1].any())

    def test_manually_malformed_samples_refuse_without_implicit_slice_errors(self):
        sample = phase_sample(self.drawing())
        color, alpha = np.zeros((5, 5, 3), np.float32), np.zeros((5, 5), np.float32)
        for bad in (replace(sample, offset=(.5, 0)), replace(sample, offset=(0,)),
                    replace(sample, color=None), replace(sample, source_whole=np.ones_like(sample.alpha))):
            with self.assertRaises(ValueError):
                over_phase(color, alpha, bad, 0, 0)


if __name__ == '__main__':
    unittest.main()
