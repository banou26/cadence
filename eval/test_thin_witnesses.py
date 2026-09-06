"""Controls for bounded external completion, including its occlusion limitation."""
import unittest

import numpy as np

from probes.complete_thin_witnesses import complete_external_thin, native_pair_eligibility


class ThinWitnessTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((80, 112), bool)
        self.mask[24:64, 24:64] = True

    def test_only_attached_thin_exterior_component_is_added(self):
        mask = self.mask.copy()
        mask[36:40, 36:40] = False
        eligible = np.zeros_like(mask)
        eligible[28:31, 64:88] = True
        eligible[36:40, 36:40] = True
        eligible[4:12, 92:95] = True
        eligible[45:69, 64:86] = True
        completed, additions, _ = complete_external_thin(mask, eligible)
        expected = np.zeros_like(mask)
        expected[28:31, 64:88] = True
        self.assertTrue(np.array_equal(additions, expected))
        self.assertTrue(np.array_equal(completed, mask | expected))
        self.assertFalse(completed[37, 37])

    def test_partial_appendage_recovery_does_not_add_textured_world(self):
        rng = np.random.default_rng(61)
        background = rng.uniform(50, 230, (*self.mask.shape, 3)).astype(np.float32)
        truth = self.mask.copy()
        truth[28:31, 64:88] = True
        previous = np.roll(background, 8, axis=1)
        current = background.copy()
        foreground = rng.uniform(5, 45, background.shape).astype(np.float32)
        previous[truth], current[truth] = foreground[truth], foreground[truth]
        matrix = np.eye(3)
        matrix[0, 2] = -8
        eligible, _, _ = native_pair_eligibility(previous, current, matrix,
                                                 np.ones_like(truth), np.zeros_like(truth))
        _, additions, _ = complete_external_thin(self.mask, eligible)
        self.assertGreater((additions & (truth & ~self.mask)).sum(), 0)
        self.assertEqual(int((additions & ~truth).sum()), 0)

    def test_one_pair_cannot_disambiguate_flat_occlusion_halo(self):
        image = np.full((*self.mask.shape, 3), 100, np.float32)
        image[self.mask] = 10
        matrix = np.eye(3)
        matrix[0, 2] = -6
        eligible, _, _ = native_pair_eligibility(image, image, matrix,
                                                 np.ones_like(self.mask), np.zeros_like(self.mask))
        _, additions, _ = complete_external_thin(self.mask, eligible)
        # Matching identity pixels beside an occluder are not proof of ownership.
        self.assertGreater(int((additions & ~self.mask).sum()), 0)

    def test_world_constraints_are_never_promoted(self):
        image = np.full((*self.mask.shape, 3), 100, np.float32)
        image[self.mask] = 10
        matrix = np.eye(3)
        matrix[0, 2] = -6
        world = ~self.mask
        eligible, _, _ = native_pair_eligibility(image, image, matrix,
                                                 np.ones_like(self.mask), world)
        _, additions, _ = complete_external_thin(self.mask, eligible)
        self.assertFalse(additions.any())

    def test_occluded_camera_samples_do_not_establish_screen_ownership(self):
        image = np.full((*self.mask.shape, 3), 100, np.float32)
        image[self.mask] = 10
        matrix = np.eye(3)
        matrix[0, 2] = -6
        eligible, _, _ = native_pair_eligibility(image, image, matrix,
            np.ones_like(self.mask), np.zeros_like(self.mask), foreground_exclusion=self.mask)
        _, additions, _ = complete_external_thin(self.mask, eligible)
        self.assertFalse(additions.any())

    def test_invalid_mask_type_is_rejected(self):
        with self.assertRaises(ValueError):
            complete_external_thin(self.mask.astype(np.uint8), self.mask)

    def test_reverse_observation_recovers_other_side_without_world_additions(self):
        rng = np.random.default_rng(78)
        background = rng.uniform(90, 210, (*self.mask.shape, 3)).astype(np.float32)
        truth = self.mask.copy()
        truth[32:48, 20:68] = True
        current, previous = background.copy(), np.roll(background, 8, axis=1)
        current[truth], previous[truth] = 10, 10
        matrix = np.eye(3)
        matrix[0, 2] = -8
        forward, _, _ = native_pair_eligibility(previous, current, matrix,
            np.ones_like(self.mask), np.zeros_like(self.mask), foreground_exclusion=self.mask)
        both, _, _ = native_pair_eligibility(previous, current, matrix,
            np.ones_like(self.mask), np.zeros_like(self.mask), foreground_exclusion=self.mask,
            bidirectional=True)
        _, one_added, _ = complete_external_thin(self.mask, forward)
        _, two_added, _ = complete_external_thin(self.mask, both)
        self.assertGreater(two_added[:, 20:24].sum(), one_added[:, 20:24].sum())
        self.assertEqual(int((two_added & ~truth).sum()), 0)


if __name__ == '__main__':
    unittest.main()
