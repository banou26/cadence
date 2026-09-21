import unittest

import numpy as np

from appearance_background_recovery import appearance_support


class AppearanceBackgroundTests(unittest.TestCase):
    def fields(self):
        here = np.zeros((30, 40), bool)
        here[:, 10:30] = True
        return here, np.ones_like(here), np.zeros_like(here)

    def test_matching_successful_background_connects_through_all_colors(self):
        here, yes, no = self.fields()
        clear = appearance_support(yes, yes, no, yes, here, 10)
        np.testing.assert_array_equal(clear, here)

    def test_failed_component_refuses_even_perfect_matching(self):
        here, yes, no = self.fields()
        self.assertFalse(appearance_support(yes, yes, no, no, here, 10).any())

    def test_foreground_veto_blocks_held_art_and_unanchored_island(self):
        here, yes, veto = self.fields()
        veto[:, 12:15] = True
        veto[:, 25:28] = True
        clear = appearance_support(yes, yes, veto, yes, here, 10)
        self.assertFalse(clear[:, 12:28].any())
        self.assertTrue(clear[:, 10:12].all())

    def test_mismatched_or_partial_source_sample_cannot_be_accepted(self):
        here, matches, no = self.fields()
        whole = matches.copy()
        matches[5, 18] = False
        whole[6, 18] = False
        clear = appearance_support(matches, whole, no, np.ones_like(here), here, 10)
        self.assertFalse(clear[5, 18])
        self.assertFalse(clear[6, 18])


if __name__ == '__main__':
    unittest.main()
