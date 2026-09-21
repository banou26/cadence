import unittest

import numpy as np

from temporal_background import anchored_pair, proposal_mask


class TemporalBackgroundTests(unittest.TestCase):
    def fields(self):
        a = np.full((20, 30, 3), 100., np.float32)
        here = np.zeros((20, 30), bool)
        here[:, 10:20] = True
        return a, here, np.ones(here.shape, bool), np.zeros(here.shape, bool)

    def test_matching_background_is_anchored_through_exterior(self):
        a, here, valid, lines = self.fields()
        flat, clear, _ = anchored_pair(a, a, valid, here, lines, lines, minimum=10)
        np.testing.assert_array_equal(flat, here)
        np.testing.assert_array_equal(clear, here)

    def test_matching_held_drawing_enclosed_by_ink_is_not_background(self):
        a, here, valid, lines = self.fields()
        lines[3:17, 11] = lines[3:17, 18] = True
        lines[3, 11:19] = lines[16, 11:19] = True
        flat, clear, _ = anchored_pair(a, a, valid, here, lines, lines, minimum=10)
        self.assertFalse(flat[4:16, 12:18].any())
        self.assertFalse(clear[4:16, 12:18].any())

    def test_mismatch_is_not_a_clear_source_sample(self):
        a, here, valid, lines = self.fields()
        b = a.copy()
        b[:, 13:16] = 120.
        _, clear, matches = anchored_pair(a, b, valid, here, lines, lines, minimum=10)
        self.assertFalse(clear[:, 13:16].any())
        self.assertFalse(matches[:, 13:16].any())

    def test_only_missing_changed_pixels_with_distinct_frame_support_pass(self):
        votes = np.array([[[True, True, True, False]], [[True, True, True, True]]])
        missing = np.array([[True, True, False, True]])
        changed = np.array([[True, False, True, True]])
        accepted, counts = proposal_mask(missing, votes, changed, 2)
        np.testing.assert_array_equal(accepted, [[True, False, False, False]])
        np.testing.assert_array_equal(counts, [[2, 2, 2, 1]])


if __name__ == '__main__':
    unittest.main()
