"""Spaced-donor evidence controls preserve unknowns and single-source RGB."""
import unittest

import numpy as np

from cadence.camera import CameraPath
from cadence.layers import warp_validity
from probes.probe_long_plate import choose_observed_plate, world_witness


class LongPlateTests(unittest.TestCase):
    def test_consensus_selects_one_real_donor_without_averaging(self):
        colors = np.array([17., 18., 90.], np.float32)[:, None, None, None]
        colors = np.broadcast_to(colors, (3, 4, 5, 3)).copy()
        valid = np.ones(colors.shape[:3], bool)
        plate, known, donor, support = choose_observed_plate(colors, colors, valid, [1, 9, 17])
        np.testing.assert_array_equal(plate, colors[0])
        self.assertTrue(known.all())
        self.assertTrue((donor == 1).all())
        self.assertTrue((support == 2).all())

    def test_one_observation_does_not_create_background(self):
        colors = np.full((3, 4, 5, 3), 70, np.float32)
        valid = np.zeros(colors.shape[:3], bool)
        valid[0] = True
        plate, known, donor, support = choose_observed_plate(colors, colors, valid, [1, 9, 17])
        self.assertFalse(known.any())
        self.assertFalse(plate.any())
        self.assertTrue((donor == -1).all())
        self.assertTrue((support == 1).all())

    def test_conflicting_observations_remain_unknown(self):
        colors = np.broadcast_to(np.array([20, 60, 100], np.float32)[:, None, None, None],
                                 (3, 4, 5, 3)).copy()
        _, known, _, _ = choose_observed_plate(colors, colors, np.ones(colors.shape[:3], bool), [1, 9, 17])
        self.assertFalse(known.any())

    def test_world_witness_excludes_a_held_opaque_shape(self):
        y, x = np.mgrid[:64, :96]
        frames = np.stack([np.repeat((70 + 25 * np.sin((x + i * 4) * .4)
                                     + 8 * np.cos(y * .3))[..., None], 3, axis=2)
                           for i in range(3)]).astype(np.float32)
        frames[:, 20:40, 30:50] = 140
        camera = CameraPath.from_positions([[0, 0], [-4, 0], [-8, 0]])
        witness, _ = world_witness(frames, camera.matrices, 1)
        self.assertFalse(witness[20:40, 30:50].any())
        self.assertGreater(witness[:16].sum(), 300)

    def test_duplicate_or_adjacent_donors_cannot_confirm_each_other(self):
        colors = np.full((3, 4, 5, 3), 70, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        for indices in ([1, 1, 17], [1, 2, 17]):
            with self.assertRaisesRegex(ValueError, 'independently spaced'):
                choose_observed_plate(colors, colors, valid, indices)

    def test_neutral_expansion_does_not_admit_a_repeated_flat_cel_interior(self):
        colors = np.full((3, 64, 96, 3), 70, np.float32)
        classical = np.zeros(colors.shape[:3], bool)
        semantic = np.zeros_like(classical)
        for i in range(3):
            x = 26 + i * 5
            colors[i, 20:44, x:x + 34] = 140
            classical[i, 20:23, x:x + 34] = True
            classical[i, 20:44, x:x + 3] = True
            semantic[i, 41:44, x:x + 34] = True
            semantic[i, 20:44, x + 31:x + 34] = True
        valid = np.stack([warp_validity(~mask, np.eye(3)) for mask in classical | semantic])
        seeds = np.zeros_like(valid)
        seeds[:, 8:10, 8:10] = True
        _, unseeded, _, _ = choose_observed_plate(colors, colors, valid, [1, 9, 17])
        self.assertTrue(unseeded[30, 45], 'counterexample must defeat color agreement alone')
        _, known, _, _ = choose_observed_plate(colors, colors, valid, [1, 9, 17], world_seeds=seeds)
        self.assertFalse(known[30, 45])
        self.assertTrue(known[12, 50], 'neutral background connected to WORLD seeds must be recovered')

    def test_neutral_component_requires_world_seeds_in_both_donors(self):
        colors = np.full((2, 32, 48, 3), 70, np.float32)
        valid = np.ones(colors.shape[:3], bool)
        seeds = np.zeros_like(valid)
        seeds[0, 4:6, 4:6] = True
        _, known, _, _ = choose_observed_plate(colors, colors, valid, [1, 9], world_seeds=seeds)
        self.assertFalse(known.any())


if __name__ == '__main__':
    unittest.main()
