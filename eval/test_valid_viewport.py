"""Geometry-only fixed viewport selection, including exhaustive small masks."""
import unittest

import numpy as np

from probes.export_valid_viewport import common_coverage, largest_valid_rectangle, trim


class ValidViewportTests(unittest.TestCase):
    def test_full_canvas_is_kept_without_a_zoom(self):
        self.assertEqual(largest_valid_rectangle(np.ones((12, 20), bool)), (0, 0, 20, 12))

    def test_fractional_pan_trims_only_never_common_edge(self):
        matrices = np.repeat(np.eye(3)[None], 3, axis=0)
        matrices[:, 0, 2] = [0, -1.5, -3.1]
        valid = common_coverage((12, 20), matrices)
        self.assertTrue(valid[:, :16].all())
        self.assertFalse(valid[:, 16:].any())
        self.assertEqual(largest_valid_rectangle(valid), (0, 0, 16, 12))

    def test_bidirectional_coverage_does_not_change_viewport_per_frame(self):
        matrices = np.repeat(np.eye(3)[None], 3, axis=0)
        matrices[:, :2, 2] = [[0, 0], [2, 1], [-3, -2]]
        valid = common_coverage((12, 20), matrices)
        rectangle = largest_valid_rectangle(valid)
        x, y, w, h = rectangle
        self.assertTrue(valid[y:y + h, x:x + w].all())
        self.assertEqual(rectangle, (2, 1, 14, 8))

    def test_rectangle_maximality_against_exhaustive_small_masks(self):
        rng = np.random.default_rng(52)
        for _ in range(30):
            valid = rng.random((6, 8)) > .12
            maximum = 0
            for y in range(6):
                for x in range(8):
                    for h in range(2, 7 - y, 2):
                        for w in range(2, 9 - x, 2):
                            if valid[y:y + h, x:x + w].all():
                                maximum = max(maximum, h * w)
            if maximum:
                x, y, w, h = largest_valid_rectangle(valid)
                self.assertEqual(w * h, maximum)
                self.assertTrue(valid[y:y + h, x:x + w].all())
            else:
                with self.assertRaises(ValueError):
                    largest_valid_rectangle(valid)

    def test_crop_is_byte_exact_and_does_not_mutate_input(self):
        image = np.random.default_rng(83).integers(0, 256, (12, 20, 3), dtype=np.uint8)
        before = image.copy()
        actual = trim(image, (2, 3, 16, 8))
        np.testing.assert_array_equal(actual, image[3:11, 2:18])
        np.testing.assert_array_equal(image, before)
        self.assertTrue(actual.flags.c_contiguous)

    def test_unavailable_canvas_and_invalid_inputs_are_rejected(self):
        for valid in [np.zeros((6, 8), bool), np.ones((6, 8), np.uint8), np.ones((1, 8), bool)]:
            with self.assertRaises(ValueError):
                largest_valid_rectangle(valid)
        with self.assertRaises(ValueError):
            trim(np.zeros((6, 8, 3)), (4, 4, 6, 6))


if __name__ == '__main__':
    unittest.main()
