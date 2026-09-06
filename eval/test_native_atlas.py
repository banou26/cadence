import unittest

import cv2
import numpy as np

from cadence.native_atlas import build_atlas, render_atlas, select_consistent_donors


class NativeAtlasTests(unittest.TestCase):
    def test_selects_original_color_not_temporal_median(self):
        colors = np.stack([np.full((4, 5, 3), value, np.float32) for value in (30, 33, 31)])
        rgb, donor, count, observed = select_consistent_donors(colors, np.ones((3, 4, 5), bool),
                                                              np.array([0, 4, 8]))
        self.assertTrue(observed.all())
        np.testing.assert_array_equal(rgb, colors[0])
        self.assertTrue((donor == 0).all())
        self.assertTrue((count == 3).all())

    def test_excluded_and_color_inconsistent_samples_cannot_supply_rgb(self):
        colors = np.stack([np.full((4, 5, 3), value, np.float32) for value in (200, 31, 32, 30)])
        valid = np.ones((4, 4, 5), bool)
        rgb, donor, _, observed = select_consistent_donors(colors, valid, np.array([0, 3, 6, 9]))
        self.assertTrue(observed.all())
        self.assertTrue((donor == 3).all())
        self.assertTrue((rgb == 31).all())
        valid[1:] = False
        self.assertFalse(select_consistent_donors(colors, valid, np.array([0, 3, 6, 9]))[-1].any())

    def test_repeated_short_exposure_is_not_spaced_support(self):
        colors = np.full((3, 4, 5, 3), 30, np.float32)
        self.assertFalse(select_consistent_donors(colors, np.ones((3, 4, 5), bool), np.arange(3))[-1].any())

    def test_missing_background_completion_does_not_become_observed(self):
        frames = np.full((7, 20, 24, 3), 70, np.float32)
        masks = np.zeros((7, 20, 24), bool)
        masks[:, 7:12, 9:14] = True
        cameras = np.repeat(np.eye(3)[None], 7, axis=0)
        atlas = build_atlas(frames, masks, cameras, np.eye(3), (20, 24), strip_height=8)
        self.assertFalse(atlas['observed'][9, 11])
        self.assertTrue(atlas['inferred'][9, 11])
        self.assertGreater(atlas['completed_rgb'][9, 11, 0], 60)
        pixels, observed = render_atlas(frames, atlas, np.eye(3), (20, 24))
        self.assertFalse(observed[9, 11])
        self.assertGreater(pixels[9, 11, 0], 60)

    def test_supported_output_uses_single_original_warp(self):
        rng = np.random.default_rng(67)
        frame = rng.uniform(10, 120, (20, 24, 3)).astype(np.float32)
        atlas = dict(reference=np.eye(3), camera=np.eye(3)[None], native_clean=np.ones((1, 20, 24), bool),
                     observed=np.ones((20, 24), bool), donor=np.zeros((20, 24), np.int16),
                     completed_rgb=np.zeros((20, 24, 3), np.float32))
        transform = np.eye(3)
        transform[:2, 2] = [.3, .6]
        pixels, observed = render_atlas(frame[None], atlas, transform, (20, 24))
        expected = cv2.warpAffine(frame, transform[:2], (24, 20), flags=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(pixels[observed], expected[observed])

    def test_all_missing_refuses_unconstrained_completion(self):
        frames = np.full((7, 8, 10, 3), 70, np.float32)
        with self.assertRaises(ValueError):
            build_atlas(frames, np.ones((7, 8, 10), bool), np.repeat(np.eye(3)[None], 7, axis=0),
                        np.eye(3), (8, 10))


if __name__ == '__main__':
    unittest.main()
