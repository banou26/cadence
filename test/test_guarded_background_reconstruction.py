import unittest

import numpy as np

from guarded_background_reconstruction import consistent_background, protected_support


class GuardedBackgroundTests(unittest.TestCase):
    def test_failed_component_is_never_admitted(self):
        whole = np.ones((10, 10), bool)
        contested = np.zeros_like(whole)
        contested[3:7, 3:7] = True
        clear = protected_support(whole, ~whole, ~whole, contested, 1, .25)
        self.assertFalse(clear.any())

    def test_guarded_enclosed_region_has_no_exterior_witness(self):
        whole = np.ones((10, 10), bool)
        contested = np.zeros_like(whole)
        contested[2:8, 2:8] = True
        veto = contested.copy()
        veto[4:6, 4:6] = False
        self.assertFalse(protected_support(whole, veto, whole, contested, 1, .25).any())

    def test_real_connected_observations_do_not_need_initial_rgb(self):
        whole = np.ones((10, 10), bool)
        contested = np.zeros_like(whole)
        contested[3:7, 3:7] = True
        np.testing.assert_array_equal(protected_support(whole, ~whole, whole, contested, 1, .25), contested)

    def test_bimodal_population_is_refused(self):
        values = np.full((20, 1, 3), 40., np.float32)
        values[10:] = 230.
        result = consistent_background(values, np.ones((20, 1), bool), np.arange(20))
        self.assertTrue(result['ambiguous'][0])
        self.assertFalse(result['accepted'][0])

    def test_outlier_does_not_count_as_background_witness(self):
        values = np.full((10, 1, 3), 230., np.float32)
        values[-1] = 40.
        result = consistent_background(values, np.ones((10, 1), bool), np.arange(10))
        self.assertEqual(result['counts'][0], 9)
        self.assertFalse(result['accepted'][0])

    def test_grain_remains_and_duplicates_refuse(self):
        values = np.full((11, 1, 3), 120., np.float32) + np.arange(-5, 6)[:, None, None]
        eligible = np.ones((11, 1), bool)
        self.assertTrue(consistent_background(values, eligible, np.arange(11))['accepted'][0])
        with self.assertRaises(ValueError):
            consistent_background(values, eligible, [1]*11)


if __name__ == '__main__':
    unittest.main()
