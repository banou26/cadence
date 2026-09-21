import unittest

import numpy as np

from coherent_background_observations import coherent_observations
from motion_background import observed_median_sample


class CoherentObservationTests(unittest.TestCase):
    def test_gross_foreground_outlier_is_excluded(self):
        samples = np.full((11, 1, 3), 230., np.float32)
        samples[-1] = 40
        result = coherent_observations(samples, np.ones((11, 1), bool), np.arange(11))
        self.assertTrue(result['accepted'][0])
        self.assertEqual(result['counts'][0], 10)
        self.assertFalse(result['inliers'][-1, 0])
        pixels, selected, _ = observed_median_sample(samples*257, result['inliers'], np.arange(11))
        np.testing.assert_array_equal(pixels, [[230*257]*3])
        self.assertNotEqual(selected[0], 10)

    def test_ten_originals_required_after_filtering(self):
        samples = np.full((10, 1, 3), 230., np.float32)
        samples[-1] = 40
        result = coherent_observations(samples, np.ones((10, 1), bool), np.arange(10))
        self.assertFalse(result['accepted'][0])
        self.assertEqual(result['counts'][0], 9)

    def test_small_grain_and_constant_population_remain(self):
        samples = np.full((11, 2, 3), 120., np.float32)
        samples[:, 0] += np.arange(-5, 6)[:, None]
        result = coherent_observations(samples, np.ones((11, 2), bool), np.arange(11))
        self.assertTrue(result['inliers'].all())
        self.assertTrue(result['accepted'].all())
        np.testing.assert_array_equal(result['mad'][1], 0)
        np.testing.assert_array_equal(result['limits'][1], 6)

    def test_unobserved_columns_and_empty_input_have_no_support(self):
        for samples, eligible in [(np.full((10, 2, 3), np.nan), np.zeros((10, 2), bool)),
                                  (np.empty((0, 2, 3)), np.empty((0, 2), bool)),
                                  (np.empty((10, 0, 3)), np.empty((10, 0), bool))]:
            with self.subTest(shape=samples.shape):
                result = coherent_observations(samples, eligible, np.arange(len(samples)))
                self.assertFalse(result['inliers'].any())
                self.assertFalse(result['accepted'].any())
                self.assertFalse(result['counts'].any())

    def test_duplicates_cannot_inflate_distinct_original_count(self):
        with self.assertRaises(ValueError):
            coherent_observations(np.ones((10, 1, 3)), np.ones((10, 1), bool), [0]*10)

    def test_every_channel_must_agree_and_ineligible_values_have_no_influence(self):
        samples = np.full((12, 1, 3), 120., np.float32)
        samples[-2, 0, 2] = 200
        samples[-1] = np.nan
        eligible = np.ones((12, 1), bool)
        eligible[-1] = False
        result = coherent_observations(samples, eligible, np.arange(12))
        self.assertEqual(result['counts'][0], 10)
        self.assertFalse(result['inliers'][-2:, 0].any())
        np.testing.assert_array_equal(result['center'], 120)


if __name__ == '__main__':
    unittest.main()
