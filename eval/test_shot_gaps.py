"""Observed patch evidence and redraw abstention for all-object gap refinement."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.camera import CameraPath
from probes.refine_shot_gaps import (consensus_witnesses, fill_witnessed_holes,
                                    pair_witnesses, refine_object)


class ShotGapTests(unittest.TestCase):
    def test_hole_fill_preserves_world_unknown_large_and_open_regions(self):
        mask = np.ones((80, 100), bool)
        mask[[0, -1]] = False
        mask[:, [0, -1]] = False
        for loc in (np.s_[10:15, 10:15], np.s_[10:15, 30:35], np.s_[10:15, 50:55],
                    np.s_[30:60, 30:60], np.s_[70:80, 10:15]):
            mask[loc] = False
        screen = np.ones_like(mask)
        world = np.zeros_like(mask)
        world[12, 32] = True
        screen[10:15, 50:55] = False
        filled = fill_witnessed_holes(mask, screen, world)
        self.assertTrue(filled[10:15, 10:15].all())
        self.assertFalse(filled[10:15, 30:35].any())
        self.assertFalse(filled[10:15, 50:55].any())
        self.assertFalse(filled[30:60, 30:60].any())
        self.assertFalse(filled[70:80, 10:15].any())
        self.assertEqual(int((filled & ~mask).sum()), 25)

    def test_consensus_requires_repetition_and_rejects_opposition(self):
        sc, wo = consensus_witnesses(np.array([0, 1, 2, 2, 0, 1]),
                                    np.array([2, 0, 0, 1, 1, 2]))
        np.testing.assert_array_equal(sc, [False, False, True, False, False, False])
        np.testing.assert_array_equal(wo, [True, False, False, False, False, False])

    def test_patch_witnesses_identify_both_layers_on_same_pair(self):
        rng = np.random.default_rng(43)
        world = cv2.GaussianBlur(rng.uniform(20, 230, (96, 128, 3)).astype(np.float32),
                                 (0, 0), .6)
        foreground = rng.uniform(20, 230, world.shape).astype(np.float32)
        transform = np.array([[1, 0, -5], [0, 1, 0], [0, 0, 1]], dtype=float)
        first = world.copy()
        second = cv2.warpAffine(world, transform[:2], (128, 96), flags=cv2.INTER_CUBIC)
        first[20:75, 30:75] = foreground[20:75, 30:75]
        second[20:75, 30:75] = foreground[20:75, 30:75]
        masks = np.ones((96, 128), bool)
        screen, world = pair_witnesses(first, second, masks, masks, transform)
        self.assertTrue(screen[30:65, 40:65].all())
        self.assertFalse(world[30:65, 40:65].any())
        self.assertTrue(world[10:85, 90:110].all())
        self.assertFalse(screen[10:85, 90:110].any())
        self.assertFalse(world[:, -5:].any())

    def test_unknown_redraw_pairs_cannot_seed_gap_removal(self):
        rng = np.random.default_rng(7)
        frames = rng.uniform(0, 255, (3, 48, 64, 3)).astype(np.float32)
        masks = np.ones((3, 48, 64), bool)
        camera = CameraPath.from_positions([[0, 0], [-4, 0], [-8, 0]])
        with patch('probes.refine_shot_gaps.measure_object_pair',
                   return_value=dict(hold_space='unknown', reason='neither_model_fits')):
            refined, screen, world, report = refine_object(frames, camera.matrices, masks)
        np.testing.assert_array_equal(refined, masks)
        self.assertFalse(screen.any())
        self.assertFalse(world.any())
        self.assertEqual(len(report['pairs']), 3)
        self.assertTrue(all(row['removed_pixels'] == 0 for row in report['frames']))

    def test_single_screen_counterexample_blocks_transported_world_carving(self):
        frames = np.full((3, 24, 32, 3), 100, np.float32)
        masks = np.zeros((3, 24, 32), bool)
        masks[:, 5:20, 5:28] = True
        camera = CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]])
        calls = 0

        def witnesses(*args):
            nonlocal calls
            screen = np.zeros((24, 32), bool)
            world = masks[0].copy()
            if calls == 0:
                screen[10, 10] = True
                world[10, 10] = False
            calls += 1
            return screen, world

        with patch('probes.refine_shot_gaps.measure_object_pair',
                   return_value=dict(hold_space='screen')), \
                patch('probes.refine_shot_gaps.pair_witnesses', side_effect=witnesses), \
                patch('probes.refine_shot_gaps.transport_world_witnesses',
                      return_value=(masks[0].copy(), {})):
            refined, screen, _, report = refine_object(frames, camera.matrices, masks)
        self.assertTrue(refined[1, 10, 10])
        self.assertTrue(screen[1, 10, 10])
        self.assertEqual(report['frames'][1]['consensus_screen_pixels'], 0)
        self.assertEqual(report['frames'][1]['removed_screen_constraint_pixels'], 0)
        self.assertLess(refined.sum(), masks.sum())

    def test_extra_observation_fills_only_screen_supported_holes(self):
        frames = np.full((2, 32, 48, 3), 100, np.float32)
        masks = np.ones((2, 32, 48), bool)
        masks[:, 12:15, 12:15] = False
        masks[:, 12:15, 24:27] = False
        sc, wo = np.zeros_like(masks), np.zeros_like(masks)
        sc[0, 12:15, 12:15] = True
        sc[0, 12:15, 24:27] = True
        wo[0, 13, 25] = True
        camera = CameraPath.from_positions([[0, 0], [-2, 0]])
        with patch('probes.refine_shot_gaps.measure_object_pair',
                   return_value=dict(hold_space='unknown')):
            refined, _, _, _ = refine_object(frames, camera.matrices, masks,
                fill_holes=True, extra_screen=sc, extra_world=wo)
        self.assertTrue(refined[0, 12:15, 12:15].all())
        self.assertFalse(refined[0, 12:15, 24:27].any())
        np.testing.assert_array_equal(refined[1], masks[1])


if __name__ == '__main__':
    unittest.main()
