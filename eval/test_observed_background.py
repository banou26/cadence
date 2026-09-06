"""Positive camera evidence, independent spacing and original-donor background RGB."""
import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath
from probes.recover_observed_backgrounds import WorldObservations, consensus_donors, recover_target


class ObservedBackgroundTests(unittest.TestCase):
    def test_mask_complement_without_positive_world_evidence_is_never_background(self):
        colors = np.full((3, 32, 40, 3), 120, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        seeds = np.zeros_like(valid)
        donor, count = consensus_donors(colors, colors, valid, seeds, [1, 9, 17])
        self.assertTrue((donor == -1).all())
        self.assertFalse(count.any())

    def test_spaced_matching_observations_choose_one_original_donor(self):
        rng = np.random.default_rng(35)
        painting = rng.uniform(30, 200, (32, 40, 3)).astype(np.float32)
        colors = np.stack([painting, painting + 1, painting - 1])
        valid = np.ones(colors.shape[:3], bool)
        donor, count = consensus_donors(colors, colors, valid, valid, [1, 9, 17])
        self.assertTrue((donor == 1).all())
        self.assertTrue((count == 3).all())

    def test_nearby_repeated_frames_do_not_count_as_independent_support(self):
        colors = np.full((3, 32, 40, 3), 120, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        donor, _ = consensus_donors(colors, colors, valid, valid, [1, 2, 3])
        self.assertTrue((donor == -1).all())

    def test_extra_phase_can_restore_support_without_reducing_spacing(self):
        colors = np.full((3, 24, 32, 3), 100, np.float32)
        colors[1] += 3.9
        colors[2] += 2.1
        valid = np.ones(colors.shape[:3], bool)
        seeds = np.zeros_like(valid)
        seeds[:, 2:4, 2:4] = True
        options = dict(minimum_support=2, neutral_mode='connected')
        sparse, _ = consensus_donors(colors[:2], colors[:2], valid[:2], seeds[:2],
                                      [2, 10], **options)
        self.assertTrue((sparse == -1).all())
        dense, count = consensus_donors(colors, colors, valid, seeds, [2, 10, 11], **options)
        self.assertTrue((dense == 2).all())
        self.assertTrue((count == 2).all())
        too_close, _ = consensus_donors(colors[[0, 2]], colors[[0, 2]], valid[:2], seeds[:2],
                                         [2, 9], **options)
        self.assertTrue((too_close == -1).all())

    def test_neutral_region_cannot_borrow_a_remote_world_seed(self):
        colors = np.full((3, 80, 100, 3), 120, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        seeds = np.zeros_like(valid)
        seeds[:, 5, 5] = True
        donor, _ = consensus_donors(colors, colors, valid, seeds, [1, 9, 17], seed_radius=8)
        self.assertTrue((donor[40:, 50:] == -1).all())
        self.assertEqual(donor[5, 5], 1)

    def test_excluded_regions_cannot_supply_matching_background_colors(self):
        colors = np.full((3, 32, 40, 3), 120, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        valid[:, 8:24, 12:28] = False
        seeds = np.ones_like(valid)
        donor, _ = consensus_donors(colors, colors, valid, seeds, [1, 9, 17])
        self.assertTrue((donor[8:24, 12:28] == -1).all())

    def test_relaxed_connected_neutral_support_still_requires_both_world_witnesses(self):
        colors = np.full((2, 80, 100, 3), 120, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        seeds = np.zeros_like(valid)
        seeds[:, 2:4, 2:4] = True
        donor, _ = consensus_donors(colors, colors, valid, seeds, [1, 9], minimum_support=2,
                                     neutral_mode='connected')
        self.assertEqual(donor[60, 70], 1)
        seeds[1] = False
        donor, _ = consensus_donors(colors, colors, valid, seeds, [1, 9], minimum_support=2,
                                     neutral_mode='connected')
        self.assertTrue((donor == -1).all())

    def test_supported_alternative_donor_can_fill_selection_boundary_without_rgb_blending(self):
        frames = np.full((2, 24, 32, 3), 120, np.float32)
        camera = CameraPath.from_positions([[0, 0], [-.5, 0]]).matrices
        donors = np.zeros((24, 32), np.int16)
        donors[:, 1::2] = 1
        support = np.full(donors.shape, 2, np.uint16)
        _, strict, _, _ = recover_target(frames, camera, np.eye(3), donors, support, 1)
        background, known, selected, _ = recover_target(
            frames, camera, np.eye(3), donors, support, 1,
            candidate_support=np.stack([support, support]), donor_indices=np.array([0, 1]))
        self.assertFalse(strict.any())
        self.assertTrue(known[:, :-1].all())
        self.assertFalse(known[:, -1].any())
        self.assertTrue((background[known] == 120).all())
        self.assertTrue((selected[known] >= 0).all())

    def test_held_opaque_artwork_does_not_supply_positive_world_centers(self):
        rng = np.random.default_rng(54)
        painting = cv2.GaussianBlur(rng.uniform(20, 230, (64, 116, 3)).astype(np.float32), (3, 3), .6)
        frames = np.stack([painting[:, i * 4:i * 4 + 96].copy() for i in range(3)])
        frames[:, 15:49, 24:68] = 120
        camera = CameraPath.from_positions([[0, 0], [-4, 0], [-8, 0]])
        observation = WorldObservations(frames, camera.matrices, np.zeros(frames.shape[:3], bool))
        positive, _, _ = observation.measure(1)
        self.assertFalse(positive[20:44, 30:62].any())
        self.assertGreater(int(positive.sum()), 100)

    def test_target_rgb_samples_original_donor_and_rejects_donor_switch_footprints(self):
        frames = np.zeros((2, 24, 32, 3), np.float32)
        frames[0] = (20, 40, 60)
        frames[1] = (100, 140, 180)
        camera = CameraPath.from_positions([[0, 0], [-.5, 0]]).matrices
        donors = np.zeros((24, 32), np.int16)
        donors[:, 16:] = 1
        support = np.full(donors.shape, 3, np.uint16)
        background, known, selected, _ = recover_target(frames, camera, np.eye(3), donors, support, 1)
        self.assertFalse(known[:, 15].any())
        self.assertFalse(known[:, -1].any())
        np.testing.assert_array_equal(background[selected == 0], np.broadcast_to([20, 40, 60], background[selected == 0].shape))
        np.testing.assert_array_equal(background[selected == 1], np.broadcast_to([100, 140, 180], background[selected == 1].shape))
        self.assertFalse(background[~known].any())


if __name__ == '__main__':
    unittest.main()
