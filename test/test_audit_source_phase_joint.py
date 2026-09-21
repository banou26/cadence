import unittest

import numpy as np

from audit_source_phase_joint import alpha_at, population_score


class JointWitnessAuditTests(unittest.TestCase):
    def test_negative_placement_clips_without_wrapping(self):
        canvas = np.zeros((3, 4), np.float32)
        alpha_at(canvas, np.full((2, 3), .375, np.float32), -1, 2)
        self.assertEqual(np.count_nonzero(canvas), 2)
        np.testing.assert_array_equal(canvas[2, :2], [.375, .375])

    def test_offscreen_layer_does_not_change_canvas(self):
        canvas = np.zeros((3, 4), np.float32)
        alpha_at(canvas, np.ones((2, 3), np.float32), 20, 0)
        self.assertFalse(canvas.any())

    def test_partial_foreground_is_not_counted_as_clear_background(self):
        alpha = np.array([[0., .371], [1., .5]], np.float32)
        selected = np.array([[True, True], [False, False]])
        row = population_score(alpha, selected)
        self.assertEqual(row['pixels'], 2)
        self.assertEqual(row['present_pixels'], 1)
        self.assertEqual(row['opaque_pixels'], 0)
        self.assertAlmostEqual(row['alpha_mass'], .371, places=6)


if __name__ == '__main__':
    unittest.main()
