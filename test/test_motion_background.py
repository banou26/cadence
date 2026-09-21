import unittest
from unittest.mock import patch

import numpy as np

from motion_background import coherent_guard, guarded_vote, held_guard, observed_median_sample, stationary_support


class MotionBackgroundTests(unittest.TestCase):
    def fields(self):
        here = np.zeros((20, 40), bool)
        here[:, 12:28] = True
        return here, np.zeros_like(here), np.ones_like(here)

    def test_duplicate_pairs_do_not_inflate_distinct_donors(self):
        here, zero, all_pixels = self.fields()
        clear, counts, _ = stationary_support([(7, all_pixels, zero)]*20, zero, here, minimum_outside=10)
        self.assertFalse(clear.any())
        np.testing.assert_array_equal(counts, 1)

    def test_any_differential_donor_vetoes_even_if_other_two_are_static(self):
        here, zero, all_pixels = self.fields()
        moving = zero.copy()
        moving[10, 20] = True
        clear, _, veto = stationary_support([(1, all_pixels, zero), (2, all_pixels, zero), (3, zero, moving)],
            zero, here, minimum_outside=10)
        self.assertTrue(clear[5, 20])
        self.assertFalse(clear[9:12, 19:22].any())
        self.assertTrue(veto[9:12, 19:22].all())

    def test_protected_held_face_cannot_be_promoted_by_many_static_pairs(self):
        here, protected, all_pixels = self.fields()
        protected[4:16, 15:25] = True
        clear, _, _ = stationary_support([(i, all_pixels, np.zeros_like(here)) for i in range(12)],
            protected, here, minimum_outside=10)
        self.assertFalse(clear[protected].any())
        self.assertTrue(clear[2, 20])

    def test_isolated_stationary_patch_has_no_background_anchor(self):
        here, zero, _ = self.fields()
        island = zero.copy()
        island[5:15, 16:24] = True
        clear, _, _ = stationary_support([(1, island, zero), (2, island, zero)], zero, here, minimum_outside=10)
        self.assertFalse(clear.any())

    def test_guard_protects_large_enclosed_region_but_not_tiny_linework_cell(self):
        regions = np.ones((30, 40), np.int32)
        regions[3:27, 12:28] = 2
        regions[10:12, 30:32] = 3
        here = np.zeros(regions.shape, bool)
        here[:, 10:34] = True
        lines = np.zeros_like(here)
        with patch('motion_background.reconstruct.flat_regions', return_value=(4, regions, lines)):
            guard = held_guard(np.zeros((*here.shape, 3), np.uint16), here, minimum=300)
        self.assertTrue(guard[regions == 2].all())
        self.assertFalse(guard[regions == 3].any())

    def test_sample_selection_is_real_median_nearest_not_first_or_average(self):
        samples = np.array([[[5000, 5000, 5000]], [[1000, 1100, 1200]], [[1001, 1101, 1201]]], np.float32)
        selected, frames, spread = observed_median_sample(samples, np.ones((3, 1), bool), [0, 6, 12])
        np.testing.assert_array_equal(selected, [[1001, 1101, 1201]])
        np.testing.assert_array_equal(frames, [12])
        self.assertGreater(spread['maximum'], 10)

    def test_ineligible_sample_cannot_be_selected(self):
        samples = np.array([[[0, 0, 0]], [[1000, 1000, 1000]], [[1001, 1001, 1001]]], np.float32)
        selected, frames, _ = observed_median_sample(samples, [[True], [False], [False]], [0, 6, 12])
        np.testing.assert_array_equal(selected, [[0, 0, 0]])
        np.testing.assert_array_equal(frames, [0])

    def test_coherent_guard_fills_enclosed_parts_and_never_unprotects(self):
        protected = np.zeros((30, 30), bool)
        protected[5:25, 5] = protected[5:25, 24] = True
        protected[5, 5:25] = protected[24, 5:25] = True
        guard = coherent_guard(protected, 3, 1)
        self.assertTrue(guard[6:24, 6:24].all())
        self.assertTrue(guard[protected].all())
        self.assertFalse(guard[0, 0])

    def test_coherent_refinement_cannot_add_originally_rejected_pixels(self):
        here, zero, all_pixels = self.fields()
        original = here.copy()
        original[10, 20] = False
        vote = guarded_vote(original, all_pixels.astype(np.int16)*2, zero, zero, here, 3, 1)
        self.assertFalse(vote[10, 20])
        self.assertFalse((vote & ~original).any())

    def test_raw_foreground_overrides_geometric_exterior_anchor(self):
        regions = np.ones((30, 40), np.int32)
        here = np.zeros(regions.shape, bool)
        here[:, 10:20] = True
        lines = np.zeros_like(here)
        raw = here.copy()
        with patch('motion_background.reconstruct.flat_regions', return_value=(2, regions, lines)):
            geometry = held_guard(np.zeros((*here.shape, 3), np.uint16), here, minimum=300)
            guarded = held_guard(np.zeros((*here.shape, 3), np.uint16), here, minimum=300, raw_foreground=raw)
        self.assertFalse(geometry.any())
        np.testing.assert_array_equal(guarded, here)


if __name__ == '__main__':
    unittest.main()
