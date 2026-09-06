"""Observation-fallback controls include the motion it intentionally loses."""
import unittest

import numpy as np

from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, warp_validity
from probes.probe_observed_only import background_consensus, reject_unobserved_correction


class ObservedOnlyTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:48, :64]
        self.source = np.stack([x + y, x * 2, y * 2], axis=2).astype(np.float32)
        self.rendered = self.source + 8
        self.inferred = np.zeros((48, 64), bool)
        self.inferred[18:25, 25:32] = True
        self.transform = np.array([[1., 0, -2.5], [0, 1, 0], [0, 0, 1]])

    def test_unsafe_current_and_transformed_operands_are_both_rejected(self):
        candidate, weight, _ = reject_unobserved_correction(
            self.source, self.rendered, self.inferred, self.transform)
        expected = ~self.inferred & warp_validity(~self.inferred, self.transform)
        np.testing.assert_array_equal(weight > 0, expected)
        np.testing.assert_array_equal(candidate[expected], self.rendered[expected])
        np.testing.assert_array_equal(candidate[~expected], self.source[~expected])

    def test_extra_unknown_donors_only_reduce_coverage(self):
        trusted = np.ones_like(self.inferred)
        trusted[30:34, 40:45] = False
        _, ordinary, _ = reject_unobserved_correction(
            self.source, self.rendered, self.inferred, self.transform)
        candidate, checked, _ = reject_unobserved_correction(
            self.source, self.rendered, self.inferred, self.transform,
            trusted_background=trusted)
        self.assertTrue(np.all(checked <= ordinary))
        self.assertTrue(np.any(checked < ordinary))
        np.testing.assert_array_equal(candidate[~trusted], self.source[~trusted])

    def test_feather_never_reenables_unobserved_correction(self):
        _, hard, _ = reject_unobserved_correction(
            self.source, self.rendered, self.inferred, self.transform)
        candidate, soft, _ = reject_unobserved_correction(
            self.source, self.rendered, self.inferred, self.transform, feather=4)
        self.assertTrue(np.all(soft <= hard))
        self.assertTrue(np.any((soft > 0) & (soft < 1)))
        np.testing.assert_array_equal(candidate[hard == 0], self.source[hard == 0])

    def test_unobserved_true_motion_is_lost_not_reconstructed(self):
        candidate, weight, report = reject_unobserved_correction(
            self.source, self.rendered, self.inferred, self.transform)
        error_to_known_truth = np.abs(candidate - self.rendered).max(axis=2)
        self.assertTrue(np.all(error_to_known_truth[weight == 0] == 8))
        self.assertGreater(report['rejected_visible_correction_pixels'], 0)
        self.assertGreater(report['rejected_correction_mae'], 0)

    def test_corruption_depending_only_on_inferred_values_is_removed(self):
        corrupted = self.source.copy()
        unsafe = self.inferred | ~warp_validity(~self.inferred, self.transform)
        corrupted[unsafe] -= 25
        candidate, _, _ = reject_unobserved_correction(
            self.source, corrupted, self.inferred, self.transform)
        np.testing.assert_array_equal(candidate, self.source)

    def test_zero_source_correction_remains_exact(self):
        candidate, _, _ = reject_unobserved_correction(
            self.source, self.source.copy(), self.inferred, self.transform, feather=4)
        np.testing.assert_array_equal(candidate, self.source)

    def test_invalid_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            reject_unobserved_correction(self.source, self.rendered,
                                        self.inferred.astype(np.uint8), self.transform)

    def test_consensus_rejects_emission_mislabeled_as_current_background(self):
        y, x = np.mgrid[:64, :96]
        frames = np.stack([np.stack([x + 2 * i + y, x + 2 * i, y], axis=2)
                           for i in range(3)]).astype(np.float32)
        frames[0, 20:40, 35:55] += 40
        masks = np.zeros(frames.shape[:3], bool)
        renderer = LayeredRenderer(frames, CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]]), masks)
        trust, votes, _ = background_consensus(renderer, 0, masks)
        self.assertTrue(trust[12, 12])
        self.assertEqual(votes[12, 12], 2)
        self.assertFalse(trust[30, 45])
        self.assertEqual(votes[30, 45], 0)

    def test_one_matching_observation_is_not_two(self):
        frames = np.full((3, 32, 48, 3), 60, np.float32)
        frames[2] += 30
        masks = np.zeros(frames.shape[:3], bool)
        renderer = LayeredRenderer(frames, CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]]), masks)
        trust, votes, _ = background_consensus(renderer, 0, masks)
        self.assertEqual(votes[16, 24], 1)
        self.assertFalse(trust[16, 24])


if __name__ == '__main__':
    unittest.main()
