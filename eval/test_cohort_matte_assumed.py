import unittest

import numpy as np

from cadence.cohort_matte_assumed import complete_color_line_alpha, _window_centers


class AssumedMatteTests(unittest.TestCase):
    def test_window_centers_include_all_diagonal_contacts(self):
        unknown = np.zeros((9, 11), bool)
        unknown[4, 5] = True
        yy, xx = _window_centers(unknown)
        expected = {(y, x) for y in (3, 4, 5) for x in (4, 5, 6)}
        self.assertEqual(set(zip(yy, xx)), expected)
        unknown[:] = False
        unknown[0, 0] = True
        yy, xx = _window_centers(unknown)
        self.assertEqual(set(zip(yy, xx)), {(1, 1)})

    def test_preserves_measured_coverage_and_opaque_core(self):
        shape = (24, 30)
        image = np.full((*shape, 3), [80, 110, 150], np.float32)
        mask = np.zeros(shape, bool)
        mask[5:19, 8:23] = True
        image[mask] = [155, 110, 70]
        core = np.zeros(shape, bool)
        core[9:15, 12:18] = True
        known = np.zeros(shape, bool)
        known[4, 10:20] = True
        measured = np.full(shape, np.nan, np.float32)
        measured[known] = .25
        before = image.copy()
        result = complete_color_line_alpha(image, mask, measured, known, core, radius=4)
        np.testing.assert_array_equal(result['alpha'][core], 1)
        np.testing.assert_array_equal(result['alpha'][known], .25)
        np.testing.assert_array_equal(image, before)
        self.assertTrue(result['assumed'].any())
        self.assertTrue(result['report']['alpha_is_assumption'])

    def test_image_guidance_does_not_return_dilation(self):
        image = np.zeros((32, 40, 3), np.float32)
        image[:] = [40, 60, 90]
        image[10:25, 13:29] = [170, 140, 100]
        image[6:11, 20] = [170, 140, 100]
        mask = np.zeros((32, 40), bool)
        mask[11:24, 14:28] = True
        core = np.zeros_like(mask)
        core[13:22, 16:26] = True
        known = np.zeros_like(mask)
        alpha = np.full(mask.shape, np.nan, np.float32)
        result = complete_color_line_alpha(image, mask, alpha, known, core, radius=7,
                                            maximum_iterations=500)
        self.assertGreater(float(result['alpha'][8, 20]), .95)
        self.assertLess(float(result['alpha'][8, 19]), .01)

    def test_requires_a_foreground_core(self):
        shape = (12, 14)
        with self.assertRaises(ValueError):
            complete_color_line_alpha(np.zeros((*shape, 3), np.float32), np.zeros(shape, bool),
                np.full(shape, np.nan, np.float32), np.zeros(shape, bool), np.zeros(shape, bool))


if __name__ == '__main__':
    unittest.main()
