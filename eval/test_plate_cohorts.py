"""Staggered cohort controls never count adjacent samples as independent votes."""
import unittest

import numpy as np

from probes.probe_long_plate import choose_observed_plate
from probes.probe_plate_cohorts import merge_verified_cohorts, spaced_cohorts


class PlateCohortTests(unittest.TestCase):
    def test_all_interior_donors_are_covered_exactly_once_with_spacing_eight(self):
        cohorts = spaced_cohorts(100)
        self.assertEqual(len(cohorts), 8)
        np.testing.assert_array_equal(np.sort(np.concatenate(cohorts)), np.arange(1, 99))
        self.assertTrue(all(np.all(np.diff(indices) >= 8) for indices in cohorts))

    def test_two_adjacent_single_observations_do_not_create_known_plate(self):
        plates, known_maps, donors, supports = [], [], [], []
        for indices in ([1, 9], [2, 10]):
            colors = np.full((2, 8, 12, 3), 140, np.float32)
            validity = np.zeros((2, 8, 12), bool)
            validity[0] = True
            plate, known, donor, support = choose_observed_plate(colors, colors, validity, indices)
            plates.append(plate)
            known_maps.append(known)
            donors.append(donor)
            supports.append(support)
        merged = merge_verified_cohorts(plates, plates, known_maps, donors, supports)
        self.assertFalse(merged[1].any())
        self.assertFalse(merged[0].any())

    def test_cohort_merge_keeps_actual_donor_rgb_and_does_not_sum_votes(self):
        plates = np.broadcast_to(np.array([17, 18], np.float32)[:, None, None, None], (2, 8, 12, 3)).copy()
        known = np.ones((2, 8, 12), bool)
        donors = np.broadcast_to(np.array([1, 2])[:, None, None], known.shape).copy()
        support = np.full(known.shape, 2, np.uint16)
        support[1] = 3
        result = merge_verified_cohorts(plates, plates, known, donors, support)
        np.testing.assert_array_equal(result[0], plates[1])
        self.assertTrue((result[2] == 2).all())
        self.assertTrue((result[3] == 3).all())
        self.assertTrue((result[4] == 1).all())

    def test_conflicting_verified_cohorts_remain_unknown(self):
        plates = np.broadcast_to(np.array([20, 80], np.float32)[:, None, None, None], (2, 8, 12, 3)).copy()
        known = np.ones((2, 8, 12), bool)
        donors = np.broadcast_to(np.array([1, 2])[:, None, None], known.shape).copy()
        result = merge_verified_cohorts(plates, plates, known, donors, np.full(known.shape, 2))
        self.assertFalse(result[1].any())
        self.assertTrue(result[5].all())
        self.assertFalse(result[0].any())

    def test_repeated_held_flat_cel_still_requires_world_connected_support(self):
        plates, known_maps, donors, supports = [], [], [], []
        for indices in ([1, 9], [2, 10]):
            colors = np.full((2, 24, 32, 3), 70, np.float32)
            colors[:, 8:16, 10:22] = 140
            validity = np.ones(colors.shape[:3], bool)
            validity[:, 7:17, 9:23] = False
            validity[:, 8:16, 10:22] = True
            seeds = np.zeros_like(validity)
            seeds[:, 2:4, 2:4] = True
            plate, known, donor, support = choose_observed_plate(
                colors, colors, validity, indices, world_seeds=seeds)
            self.assertFalse(known[10:14, 12:20].any())
            plates.append(plate)
            known_maps.append(known)
            donors.append(donor)
            supports.append(support)
        merged = merge_verified_cohorts(plates, plates, known_maps, donors, supports)
        self.assertFalse(merged[1][10:14, 12:20].any())
        self.assertTrue(merged[1][3, 3])


if __name__ == '__main__':
    unittest.main()
