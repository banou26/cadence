import unittest

import numpy as np

from source_phase_damage import coverage_loss, over_field


class PhaseDamageTests(unittest.TestCase):
    def test_fractional_unknown_pixels_are_not_all_empty_holes(self):
        before = np.ones((1, 5), np.float32)
        after = np.array([[0., .2, .5, .9, 1.]], np.float32)
        bounds = np.array([[0., 1., 0., 0., 0.]], np.float32)
        result = coverage_loss(before, after, bounds)
        self.assertEqual(result['pixels'], 4)
        self.assertEqual(result['full_zero'], 1)
        self.assertAlmostEqual(result['missing_opacity_mass'], 2.4, places=6)
        self.assertEqual(result['source_crop_boundary_pixels'], 1)
        self.assertEqual(result['internal_matte_boundary_pixels'], 3)

    def test_occluding_layer_hides_prior_source_boundary_contribution(self):
        canvas = np.ones((5, 5), np.float32)
        alpha = np.ones((3, 3), np.float32)
        over_field(canvas, alpha, -1, 2, np.zeros_like(alpha))
        np.testing.assert_array_equal(canvas[2:, :2], np.zeros((3, 2), np.float32))
        self.assertEqual(canvas[0, 0], 1.)


if __name__ == '__main__':
    unittest.main()
