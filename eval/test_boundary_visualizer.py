from types import SimpleNamespace
import unittest

import numpy as np

from probes.visualize_boundary_errors import caption, error_masks


class BoundaryVisualizerTests(unittest.TestCase):
    def test_opaque_and_mixed_errors_are_distinct_and_unassigned_is_not_correct(self):
        visible = np.zeros((32, 48), bool)
        visible[10:14, 10:14] = True
        opaque = np.zeros_like(visible)
        opaque[10:12, 10:14] = True
        labels = np.full(visible.shape, -1, np.int16)
        labels[10:13, 10:14] = 0
        matrix = np.eye(3)
        matrix[0, 2] = 2
        truth = SimpleNamespace(transforms={'actor': np.eye(3)}, target_visible_masks={'actor': visible})
        red, amber, counts = error_masks(labels, [matrix], truth, {'actor': opaque})
        self.assertEqual(red.sum(), 8)
        self.assertEqual(amber.sum(), 4)
        self.assertFalse((red & amber).any())
        self.assertEqual(counts['visible_contributions'], 16)
        self.assertEqual(counts['assigned_contributions'], 12)

    def test_error_threshold_uses_target_not_source_coordinates(self):
        mask = np.ones((16, 16), bool)
        true = np.diag([2., 2., 1.])
        proposed = true.copy()
        proposed[0, 2] = 2
        truth = SimpleNamespace(transforms={'actor': true}, target_visible_masks={'actor': mask})
        red, _, _ = error_masks(np.zeros((16, 16), np.int16), [proposed], truth, {'actor': mask})
        self.assertTrue(red.all())

    def test_caption_does_not_change_the_observed_image_area(self):
        pixels = np.full((96, 160, 3), 97, np.uint8)
        result = caption(pixels, ['Very long explanatory caption for a small diagnostic tile', 'Second line'])
        np.testing.assert_array_equal(result[48:], pixels)
        self.assertTrue((pixels == 97).all())


if __name__ == '__main__':
    unittest.main()
