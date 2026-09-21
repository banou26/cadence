import unittest

import numpy as np

from source_supported_outline import (boundary_support, observed_atlas, sample_observed,
                                      supported_proposals, without_other_owners)


class SourceSupportedOutlineTests(unittest.TestCase):
    def fixture(self):
        alpha = np.zeros((12, 18), bool)
        alpha[:, :6] = True
        rgb = np.full((12, 18, 3), 220 * 257, np.uint16)
        rgb[:, :6] = 40 * 257
        rgb[:, 6:9] = 100 * 257
        ink = np.zeros_like(alpha)
        ink[:, 5:9] = True
        return rgb, alpha, ink, np.full(rgb.shape, 220., np.float32), np.ones_like(alpha), np.ones_like(alpha)

    def test_source_edge_unexplained_by_observed_background_is_proposed(self):
        args = self.fixture()
        before = [value.copy() for value in args]
        proposed, counts = supported_proposals(*args)
        self.assertTrue(proposed[:, 6:8].all())
        self.assertFalse(proposed[:, :6].any())
        self.assertFalse(proposed[:, 8:].any())
        self.assertEqual(counts['proposed_pixels'], 24)
        for old, new in zip(before, args):
            np.testing.assert_array_equal(old, new)

    def test_background_explained_ink_is_not_foreground(self):
        args = list(self.fixture())
        args[3][:, 6:9] = 100
        self.assertFalse(supported_proposals(*args)[0].any())

    def test_unsupported_background_never_decides_foreground(self):
        args = list(self.fixture())
        args[4][:] = False
        self.assertFalse(supported_proposals(*args)[0].any())

    def test_source_ink_is_required(self):
        args = list(self.fixture())
        args[2][:] = False
        self.assertFalse(supported_proposals(*args)[0].any())

    def test_ambiguous_owner_is_refused(self):
        args = list(self.fixture())
        args[5][:, 6] = False
        proposed, counts = supported_proposals(*args)
        self.assertFalse(proposed[:, 6].any())
        self.assertTrue(proposed[:, 7].all())
        self.assertEqual(counts['ambiguous_owner_pixels'], 12)

    def test_empty_foreground_has_no_boundary(self):
        self.assertFalse(boundary_support(np.zeros((8, 10), bool)).any())

    def test_other_owner_present_and_boundary_support_are_excluded(self):
        other = np.zeros((8, 8), bool)
        other[:, 4:] = True
        result = without_other_owners((8, 8), (10, 20), [(other, 10, 20)])
        self.assertTrue(result[:, :2].all())
        self.assertFalse(result[:, 2:].any())

    def test_distant_other_owner_does_not_change_support(self):
        result = without_other_owners((8, 8), (10, 20), [(np.ones((5, 5), bool), 100, 20)])
        self.assertTrue(result.all())

    def test_atlas_uses_only_chosen_accepted_observations(self):
        pool = np.array([[0, 0], [0, 1]])
        accepted = np.array([True, False])
        samples = np.array([[[30, 40, 50], [160, 170, 180]],
                            [[90, 100, 110], [10, 20, 30]]], np.float32)
        rgb, known = observed_atlas((2, 3), pool, accepted, np.array([1, -1]), samples)
        np.testing.assert_array_equal(rgb[0, 0], np.array([90, 100, 110]) * 257)
        self.assertEqual(int(known.sum()), 1)
        self.assertFalse(rgb[~known].any())

    def test_duplicate_or_missing_chosen_observation_refuses(self):
        samples = np.zeros((1, 2, 3), np.float32)
        with self.assertRaises(ValueError):
            observed_atlas((2, 3), np.array([[0, 0], [0, 0]]), np.ones(2, bool), np.zeros(2, int), samples)
        with self.assertRaises(ValueError):
            observed_atlas((2, 3), np.array([[0, 0], [0, 1]]), np.ones(2, bool), np.array([0, -1]), samples)

    def test_every_bilinear_tap_must_have_accepted_background_evidence(self):
        rgb = np.full((5, 5, 3), 200 * 257, np.uint16)
        support = np.ones((5, 5), bool)
        support[2, 2] = False
        sample, known = sample_observed(rgb, support, (2, 2), (1 + 1/32, 1 + 1/32))
        self.assertFalse(known[0, 0])
        self.assertAlmostEqual(float(sample[0, 0, 0]), 200)
        self.assertFalse(sample_observed(rgb, np.ones_like(support), (2, 2), (-1/32, -1/32))[1][0, 0])


if __name__ == '__main__':
    unittest.main()
