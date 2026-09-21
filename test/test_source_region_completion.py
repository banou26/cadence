import unittest

import numpy as np

from source_region_completion import complete, region_decisions


class RegionDecisionTests(unittest.TestCase):
    def test_missing_foreground_color_accepted_background_gap_rejected(self):
        colors = np.array([[0., 0, 0], [170, 150, 145], [80, 80, 80],
                           [171, 152, 144], [81, 79, 82]])
        fg = np.array([False, True, False, False, False])
        bg = np.array([False, False, True, False, False])
        candidates = np.array([False, False, False, True, True])
        accepted, _ = region_decisions(colors, fg, bg, candidates)
        np.testing.assert_array_equal(accepted, [False, False, False, True, False])

    def test_ambiguous_equal_colors_abstain(self):
        colors = np.full((3, 3), 100.)
        accepted, _ = region_decisions(colors, np.array([True, False, False]),
                                      np.array([False, True, False]), np.array([False, False, True]))
        self.assertFalse(accepted.any())

    def test_no_competing_seed_abstains(self):
        colors = np.zeros((2, 3))
        accepted, rows = region_decisions(colors, np.array([True, False]),
                                         np.array([False, False]), np.array([False, True]))
        self.assertFalse(accepted.any())
        self.assertEqual(rows[0]['reason'], 'missing_competing_seeds')

    def test_nearby_but_unmatched_color_abstains(self):
        colors = np.array([[0., 0, 0], [150, 150, 150], [50, 50, 50]])
        accepted, _ = region_decisions(colors, np.array([True, False, False]),
                                      np.array([False, True, False]), np.array([False, False, True]))
        self.assertFalse(accepted.any())

    def test_invalid_data_refused(self):
        with self.assertRaises(ValueError):
            region_decisions(np.zeros((2, 4)), *(np.zeros(2, bool) for _ in range(3)))


class RegionCompletionTests(unittest.TestCase):
    def test_all_existing_coverage_and_input_rgb_preserved(self):
        frame = np.full((60, 60, 3), 90 * 257, np.uint16)
        frame[20:40, 20:40] = 170 * 257
        before = frame.copy()
        alpha = np.ones((20, 20), bool)
        alpha[5:15, 10:15] = False
        result = complete(frame, alpha, (20, 20))
        self.assertFalse((alpha & ~result.alpha).any())
        np.testing.assert_array_equal(frame, before)

    def test_empty_or_out_of_frame_mask_refused(self):
        frame = np.zeros((10, 10, 3), np.uint16)
        for alpha, origin in ((np.zeros((2, 2), bool), (0, 0)),
                              (np.ones((2, 2), bool), (9, 9))):
            with self.assertRaises(ValueError):
                complete(frame, alpha, origin)


if __name__ == '__main__':
    unittest.main()
