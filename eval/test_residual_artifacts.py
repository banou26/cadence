import unittest

import numpy as np

from probes.audit_residual_artifacts import component_summary, crop_box


class ResidualArtifactTests(unittest.TestCase):
    def test_diagonal_pixels_join_but_distant_pixels_do_not(self):
        reference = np.zeros((20, 30, 3), np.float32)
        candidate = reference.copy()
        candidate[2, 2, 0] = 5
        candidate[3, 3, 1] = 7
        candidate[15, 25] = 10
        result = component_summary(reference, candidate, np.ones((20, 30), bool))
        self.assertEqual(result['component_count'], 2)
        self.assertEqual(result['largest_area'], 2)
        self.assertEqual(result['components'][0], dict(area=2, box_xywh=[2, 2, 2, 2], maximum_error=7.))
        self.assertEqual(result['pixels_over_tolerance'], 3)

    def test_strict_threshold_and_unknowns_stay_separate(self):
        reference = np.zeros((16, 16, 3), np.float32)
        candidate = np.full_like(reference, 4)
        candidate[0, 0] = 200
        supported = np.ones((16, 16), bool)
        supported[0, 0] = False
        result = component_summary(reference, candidate, supported)
        self.assertEqual(result['pixel_count'], 256)
        self.assertEqual(result['unknown_pixels'], 1)
        self.assertEqual(result['pixels_over_tolerance'], 0)
        self.assertEqual(result['maximum_all_pixels'], 200)

    def test_uint8_difference_does_not_wrap(self):
        reference = np.full((16, 16, 3), 250, np.uint8)
        candidate = np.zeros_like(reference)
        result = component_summary(reference, candidate, np.ones((16, 16), bool))
        self.assertEqual(result['components'][0]['maximum_error'], 250)
        self.assertEqual(result['largest_area'], 256)

    def test_invalid_arrays_and_threshold_rejected(self):
        valid = np.zeros((16, 16, 3), np.float32)
        support = np.ones((16, 16), bool)
        for tolerance in (-1, float('nan'), True):
            with self.assertRaises(ValueError):
                component_summary(valid, valid, support, tolerance=tolerance)
        with self.assertRaises(ValueError):
            component_summary(valid, valid, support.astype(np.uint8))

    def test_crop_stays_inside_viewport_without_padding(self):
        self.assertEqual(crop_box([0, 0, 1, 1], (1080, 1920)), [0, 0, 480, 360])
        self.assertEqual(crop_box([1919, 1079, 1, 1], (1080, 1920)), [1440, 720, 480, 360])
        self.assertEqual(crop_box([0, 0, 1, 1], (20, 30)), [0, 0, 30, 20])


if __name__ == '__main__':
    unittest.main()
