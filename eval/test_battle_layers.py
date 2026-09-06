import unittest
from fractions import Fraction

import cv2
import numpy as np

from cadence.cels import TransformTrack
from cadence.transfer_cels import TransferLayer, TransferSceneRenderer
from probes.render_battle_layers import (assign_coverage, background_drawing,
                                        direct_background, foreground_drawing, grouped_masks, sample_times, translation)


class BattleLayerAdapterTests(unittest.TestCase):
    def test_global_samples_align_exactly_with_full_shot_clock(self):
        step = Fraction(24000, 1001) / 60
        times = sample_times(1, 10, Fraction(24000, 1001), 60, global_clock=True)
        self.assertEqual(times, [index * step for index in range(3, 26)])
        self.assertTrue(all(1 <= time <= 10 for time in times))

    def test_default_sampling_preserves_interval_clock(self):
        step = Fraction(24000, 1001) / 60
        self.assertEqual(sample_times(1, 10, Fraction(24000, 1001), 60),
                         [1 + index * step for index in range(23)])

    def test_sampling_includes_exact_supported_endpoints(self):
        self.assertEqual(sample_times(1, 2, 24, 48, global_clock=True),
                         [Fraction(1), Fraction(3, 2), Fraction(2)])

    def test_empty_grid_interval_and_invalid_rates_are_rejected(self):
        with self.assertRaises(ValueError):
            sample_times(Fraction(1, 10), Fraction(1, 5), 24, 60, global_clock=True)
        with self.assertRaises(ValueError):
            sample_times(1, 2, 0, 60)

    def test_background_rgb_is_sampled_from_original_donor_once(self):
        rng = np.random.default_rng(29)
        shape = (12, 16)
        images = {0: rng.uniform(0, 200, (*shape, 3)).astype(np.float32),
                  1: np.full((*shape, 3), 90, np.float32)}
        matrices = np.stack([translation([0, 0]), translation([.4, 0])])
        target = translation([.75, 0])
        alpha = np.ones(shape, np.float32)
        known = np.ones(shape, bool)
        donor = np.zeros(shape, np.int16)
        pixels, valid, counts = direct_background(images, matrices, target, 1, alpha, known, donor, {0: known})
        expected = cv2.warpAffine(images[0], target[:2], shape[::-1], flags=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(pixels[valid], expected[valid])
        self.assertGreater(counts[0], 0)
        twice = cv2.warpAffine(images[0], matrices[1][:2], shape[::-1], flags=cv2.INTER_LINEAR)
        twice = cv2.warpAffine(twice, translation([.35, 0])[:2], shape[::-1], flags=cv2.INTER_LINEAR)
        self.assertGreater(np.abs(twice[valid] - expected[valid]).mean(), 1)

    def test_transported_background_donor_switch_is_unknown_not_color_blended(self):
        shape = (12, 16)
        images = {0: np.full((*shape, 3), 30, np.float32),
                  1: np.full((*shape, 3), 90, np.float32)}
        matrices = np.stack([np.eye(3), np.eye(3)])
        donor = np.zeros(shape, np.int16)
        donor[:, 8:] = 1
        pixels, valid, counts = direct_background(images, matrices, translation([.5, 0]), 0,
            np.ones(shape, np.float32), np.ones(shape, bool), donor,
            {0: np.ones(shape, bool), 1: np.ones(shape, bool)})
        self.assertFalse(valid[:, 8].any())
        self.assertTrue((pixels[valid][:, 0] != 60).all())
        self.assertEqual(set(counts), {0, 1})

    def test_camera_only_background_preserves_direct_source_warp(self):
        rng = np.random.default_rng(32)
        shape = (12, 16)
        image = rng.uniform(0, 100, (*shape, 3)).astype(np.float32)
        matrix = translation([.5, .5])
        pixels, known, counts = direct_background({0: image}, np.eye(3)[None], matrix, 0,
            np.zeros(shape, np.float32), np.zeros(shape, bool), np.full(shape, -1, np.int16), {})
        expected = cv2.warpAffine(image, matrix[:2], shape[::-1], flags=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(pixels[known], expected[known])
        self.assertEqual(counts, {})

    def test_overlap_is_owned_once_in_declared_depth_order(self):
        masks = np.zeros((2, 12, 16), bool)
        masks[0, 2:10, 2:9] = True
        masks[1, 4:8, 6:13] = True
        alpha = masks.any(axis=0).astype(np.float32)
        parts = assign_coverage(masks, alpha, [0, 1])
        np.testing.assert_array_equal(parts.sum(axis=0), alpha)
        self.assertTrue((parts[1, 4:8, 6:9] == 1).all())
        self.assertFalse(parts[0, 4:8, 6:9].any())

    def test_soft_exterior_is_not_duplicated_between_groups(self):
        masks = np.zeros((2, 12, 16), bool)
        masks[0, 4:8, 2:4] = True
        masks[1, 4:8, 12:14] = True
        alpha = np.full((12, 16), .3, np.float32)
        parts = assign_coverage(masks, alpha, [0, 1])
        np.testing.assert_array_equal(parts.sum(axis=0), alpha)
        self.assertTrue((parts[0, :, 0] == .3).all())
        self.assertTrue((parts[1, :, -1] == .3).all())

    def test_group_ids_are_not_assumed_consecutive_slots(self):
        masks = np.zeros((3, 12, 16), bool)
        masks[1, 2:8, 2:8] = True
        result = grouped_masks(masks, [20, 10, 30], [{'member_track_ids': [10, 30]}])
        np.testing.assert_array_equal(result[0], masks[1])

    def test_unshifted_opaque_recomposition_preserves_original_rgb(self):
        rng = np.random.default_rng(5)
        image = rng.uniform(0, 200, (12, 16, 3)).astype(np.float32)
        plate = np.full_like(image, 80)
        alpha = np.zeros((12, 16), np.float32)
        alpha[3:9, 4:12] = 1
        no_background = np.zeros(alpha.shape, bool)
        background = background_drawing(image, plate, no_background, alpha, np.eye(3))
        foreground, _ = foreground_drawing(image, plate, no_background, alpha, np.eye(3))
        stationary = TransformTrack([1, 4], [np.eye(3), np.eye(3)])
        layers = [TransferLayer(name, [drawing], [1], [0], stationary)
                  for name, drawing in [('bg', background), ('fg', foreground)]]
        result = TransferSceneRenderer(alpha.shape, stationary, layers).render(1)
        np.testing.assert_array_equal(result.image, image)
        self.assertTrue(result.known.all())

    def test_revealed_unknown_plate_stays_unknown(self):
        image = np.full((12, 16, 3), 40, np.float32)
        alpha = np.zeros((12, 16), np.float32)
        alpha[3:9, 4:12] = 1
        image[alpha == 1] = 150
        valid = np.zeros(alpha.shape, bool)
        bg = background_drawing(image, image * 0, valid, alpha, np.eye(3))
        fg, _ = foreground_drawing(image, image * 0, valid, alpha, np.eye(3))
        static = TransformTrack([1, 4], [np.eye(3), np.eye(3)])
        moving = TransformTrack([1, 4], [np.eye(3), translation([-3, 0])])
        renderer = TransferSceneRenderer(alpha.shape, static,
            [TransferLayer('bg', [bg], [1], [0], static), TransferLayer('fg', [fg], [1], [0], moving)])
        result = renderer.render(3, require_complete=False)
        self.assertFalse(result.known[4, 11])
        self.assertTrue(result.known[4, 5])
        with self.assertRaises(ValueError):
            renderer.render(3)


if __name__ == '__main__':
    unittest.main()
