import unittest

import numpy as np

from source_contour_completion import complete_ink, complete_ridge, veto_observed_background


class ContourCompletionTests(unittest.TestCase):
    def fixture(self):
        rgb = np.full((32, 40, 3), 210*257, np.uint16)
        rgb[7:25, 10:26] = 30*257
        alpha = np.zeros((32, 40), bool)
        alpha[8:24, 11:25] = True
        prior = np.zeros_like(alpha)
        ink = (rgb[..., 0] == 30*257) & ~alpha
        return rgb, alpha, prior, ink, np.zeros_like(alpha), np.ones_like(alpha)

    def test_recovers_matching_ink_without_growing_into_flat_background(self):
        values = self.fixture()
        result, _ = complete_ink(*values)
        np.testing.assert_array_equal(result, values[3])

    def test_original_pixels_and_prior_are_preserved_without_rgb_changes(self):
        values = list(self.fixture())
        values[2][1, 1] = True
        copies = [value.copy() for value in values]
        result, _ = complete_ink(*values)
        self.assertTrue(result[1, 1])
        self.assertFalse((result & values[1]).any())
        for value, before in zip(values, copies):
            np.testing.assert_array_equal(value, before)

    def test_exterior_and_other_owner_vetoes(self):
        for field in (4, 5):
            values = list(self.fixture())
            values[field][:] = field == 4
            result, counts = complete_ink(*values)
            self.assertFalse(result.any())
            self.assertEqual(counts['candidate_pixels'], 0)

    def test_distant_same_color_ink_is_outside_fixed_original_band(self):
        values = list(self.fixture())
        values[0][2, 2] = 30*257
        values[3][2, 2] = True
        result, _ = complete_ink(*values)
        self.assertFalse(result[2, 2])

    def test_touching_background_stroke_is_a_documented_ownership_ambiguity(self):
        values = list(self.fixture())
        values[0][15:18, 26:29] = 30*257
        values[3][15:18, 26:29] = True
        result, _ = complete_ink(*values)
        # This counterexample must not be mistaken for a semantic guarantee.
        self.assertTrue(result[16, 26])
        self.assertFalse(result[16, 28])

    def test_empty_and_full_seeds_do_not_expand(self):
        for full in (False, True):
            values = list(self.fixture())
            values[1][:] = full
            result, _ = complete_ink(*values)
            self.assertFalse(result.any())

    def test_bad_shapes_and_overlapping_prior_refuse(self):
        values = list(self.fixture())
        values[2][10, 12] = True
        with self.assertRaises(ValueError):
            complete_ink(*values)
        values = list(self.fixture())
        values[0] = values[0].astype(np.uint8)
        with self.assertRaises(ValueError):
            complete_ink(*values)


class RidgeCompletionTests(unittest.TestCase):
    def fixture(self):
        rgb = np.full((30, 40, 3), 150*257, np.uint16)
        alpha = np.zeros((30, 40), bool)
        alpha[:, :15] = True
        rgb[:, :15] = 30*257
        rgb[:, 15:17] = 30*257
        prior = np.zeros_like(alpha)
        ink = np.zeros_like(alpha)
        ink[:, 15:17] = True
        exterior = np.zeros_like(alpha)
        exterior[:, 20:] = True
        return rgb, alpha, prior, ink, exterior, np.ones_like(alpha)

    def test_attached_dark_outline_is_recovered(self):
        values = self.fixture()
        result, _ = complete_ridge(*values)
        np.testing.assert_array_equal(result, values[3])

    def test_bright_gap_before_separate_dark_stroke_refuses(self):
        values = list(self.fixture())
        values[0][:, 15] = 150*257
        values[3][:, 15] = False
        result, _ = complete_ridge(*values)
        self.assertFalse(result.any())

    def test_second_outward_stroke_refuses(self):
        values = list(self.fixture())
        values[0][:, 19] = 20*257
        result, _ = complete_ridge(*values)
        self.assertFalse(result.any())

    def test_exterior_and_other_owner_vetoes(self):
        for field in (4, 5):
            values = list(self.fixture())
            values[field][:] = field == 4
            result, _ = complete_ridge(*values)
            self.assertFalse(result.any())

    def test_prior_is_kept_and_source_is_unchanged(self):
        values = list(self.fixture())
        values[2][1, 30] = True
        before = [value.copy() for value in values]
        result, _ = complete_ridge(*values)
        self.assertTrue(result[1, 30])
        for value, copy in zip(values, before):
            np.testing.assert_array_equal(value, copy)

    def test_terminal_source_border_is_not_invented(self):
        values = list(self.fixture())
        values = [value[:, :20].copy() for value in values]
        result, _ = complete_ridge(*values)
        self.assertFalse(result.any())

    def test_attached_same_color_scenery_is_explicitly_ambiguous(self):
        values = self.fixture()
        result, _ = complete_ridge(*values)
        # Identical pixels could also be scenery touching a contaminated seed.
        self.assertTrue(result[10, 16])

    def test_no_independent_exterior_flat_terminal_refuses(self):
        values = list(self.fixture())
        values[4][:] = False
        result, _ = complete_ridge(*values)
        self.assertFalse(result.any())

    def test_known_background_veto_keeps_old_prior_and_unknowns(self):
        rgb, alpha, prior, ink, _, _ = self.fixture()
        proposed = ink.copy()
        prior[10, 15] = True
        known = np.ones_like(alpha)
        known[11, 15] = False
        result, count = veto_observed_background(rgb, prior, proposed, rgb.astype(np.float32)/257., known)
        self.assertEqual(int(result.sum()), 2)
        self.assertTrue(result[10, 15] and result[11, 15])
        self.assertEqual(count, int(proposed.sum())-2)


if __name__ == '__main__':
    unittest.main()
