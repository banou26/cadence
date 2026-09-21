import unittest

import numpy as np

from source_plate_context import (anchored_clear, color_compatible_ink, coordinate_maps,
                                  observed_consensus, place_union, strict_sample)


class PlateContextTests(unittest.TestCase):
    def fixture(self):
        samples = np.full((7, 3, 3), 200., np.float32)
        samples[:2] = 40.
        clear = np.ones((7, 3), bool)
        clear[:2] = False
        covered = ~clear
        return samples, clear, covered, np.arange(7) * 6

    def test_real_source_sample_selected_with_separate_occlusions(self):
        samples, clear, covered, frames = self.fixture()
        samples[2:, 0] += np.arange(5)[:, None]
        report = observed_consensus(samples, clear, covered, frames)
        self.assertTrue(report['accepted'].all())
        self.assertEqual(report['chosen_slot'][0], 4)
        self.assertEqual(report['contradictory_covered_count'][0], 2)

    def test_same_motion_held_foreground_and_no_occlusion_refuse(self):
        samples, clear, covered, frames = self.fixture()
        samples[:, 0] = 100.
        covered[:, 1] = False
        report = observed_consensus(samples, clear, covered, frames)
        np.testing.assert_array_equal(report['accepted'], [False, False, True])

    def test_competing_clear_populations_refuse_not_average(self):
        samples, clear, covered, frames = self.fixture()
        samples[4:, 0] = 80.
        report = observed_consensus(samples, clear, covered, frames)
        self.assertFalse(report['accepted'][0])
        self.assertEqual(report['chosen_slot'][0], -1)

    def test_short_or_few_observations_do_not_establish_clear(self):
        samples, clear, covered, frames = self.fixture()
        clear[2:5, 0] = False
        report = observed_consensus(samples, clear, covered, frames)
        self.assertFalse(report['accepted'][0])
        self.assertFalse(observed_consensus(samples, clear, covered, np.arange(7))['accepted'].any())

    def test_duplicate_frames_conflicting_labels_and_invalid_shapes_refuse(self):
        samples, clear, covered, frames = self.fixture()
        with self.assertRaises(ValueError):
            observed_consensus(samples, clear, covered, np.zeros(7, int))
        with self.assertRaises(ValueError):
            observed_consensus(samples, clear, np.ones_like(covered), frames)
        with self.assertRaises(ValueError):
            observed_consensus(samples[:, :, 0], clear, covered, frames)

    def test_zero_clear_observations_have_no_source(self):
        samples, clear, covered, frames = self.fixture()
        clear[:] = False
        result = observed_consensus(samples, clear, covered, frames)
        self.assertFalse(result['accepted'].any())
        self.assertTrue((result['chosen_slot'] == -1).all())

    def test_anchor_requires_exterior_extent_and_no_foreground_core_conflict(self):
        regions = np.ones((50, 60), np.int32)
        regions[10:20, 10:20] = 2
        envelope = np.zeros(regions.shape, bool)
        envelope[8:22, 8:22] = True
        foreground = np.zeros(regions.shape, bool)
        clear = anchored_clear(regions, envelope, foreground)
        self.assertTrue(clear[0, 0])
        self.assertFalse(clear[15, 15])
        foreground[30:40, 30:40] = True
        self.assertFalse(anchored_clear(regions, envelope, foreground).any())

    def test_ink_and_actual_foreground_are_never_donors(self):
        regions = np.ones((50, 60), np.int32)
        regions[4, :] = 0
        envelope = np.zeros(regions.shape, bool)
        foreground = np.zeros(regions.shape, bool)
        foreground[10, 10] = True
        clear = anchored_clear(regions, envelope, foreground)
        self.assertFalse(clear[4].any())
        self.assertFalse(clear[10, 10])

    def test_fractional_and_negative_placement_preserve_support(self):
        canvas = np.zeros((8, 9), bool)
        place_union(canvas, np.ones((2, 2), bool), -.5, 2.5)
        self.assertEqual(int(canvas.sum()), 6)
        self.assertTrue(canvas[2:5, :2].all())
        place_union(canvas, np.ones((2, 2), bool), 20, 20)
        self.assertEqual(int(canvas.sum()), 6)

    def test_sparse_sampling_maps_keep_exact_coordinates_and_invalid_padding(self):
        mx, my = coordinate_maps(np.array([7, 9]), np.array([3, 5]), (1.25, .5))
        np.testing.assert_allclose(mx.ravel()[:2], [5.75, 7.75])
        np.testing.assert_allclose(my.ravel()[:2], [2.5, 4.5])
        self.assertEqual(mx.shape, (1, 512))
        self.assertTrue((mx.ravel()[2:] == -10).all())

    def test_even_one_1024_forbidden_corner_tap_invalidates_sample(self):
        source = np.zeros((4, 4, 3), np.uint16)
        source[2, 2] = 65535
        keep = np.ones((4, 4), bool)
        keep[2, 2] = False
        mx = np.full((1, 512), 1.03125, np.float32)
        samples, valid = strict_sample(source, mx, mx, keep)
        self.assertGreater(float(samples[0, 0, 0]), 0)
        self.assertFalse(valid.any())

    def test_whole_source_and_exact_boundary_valid_exterior_tiny_tap_refused(self):
        source = np.full((4, 4, 3), 25700, np.uint16)
        keep = np.ones((4, 4), bool)
        mx = np.zeros((1, 512), np.float32)
        my = mx.copy()
        samples, valid = strict_sample(source, mx, my, keep)
        self.assertTrue(valid.all())
        self.assertTrue((samples == 25700).all())
        mx[:] = -.03125
        _, valid = strict_sample(source, mx, my, keep)
        self.assertFalse(valid.any())

    def test_aliased_coordinate_maps_match_independent_maps(self):
        source = np.arange(48, dtype=np.uint16).reshape(4, 4, 3)
        keep = np.ones((4, 4), bool)
        mx = np.full((1, 512), 1.03125, np.float32)
        actual = strict_sample(source, mx, mx, keep)
        expected = strict_sample(source, mx, mx.copy(), keep)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    def test_ink_only_extends_with_source_rgb_agreement_and_not_into_foreground(self):
        frame = np.full((15, 20, 3), 200 * 257, np.uint16)
        regions = np.ones((15, 20), np.int32)
        regions[:, 10:15] = 0
        regions[:, 15:] = 2
        clear = regions == 1
        foreground = np.zeros(regions.shape, bool)
        frame[5, 10] = 40 * 257  # A genuine dark edge is not the adjacent white area.
        foreground[6, 10] = True
        result = color_compatible_ink(frame, regions, clear, foreground)
        self.assertTrue(result[4, 10])
        self.assertFalse(result[5, 10])
        self.assertFalse(result[6, 10])
        self.assertFalse(result[4, 14])  # Same RGB cannot jump over a nearer unanchored region.
        np.testing.assert_array_equal(frame[5, 10], [40 * 257] * 3)

    def test_ink_extension_has_finite_radius_and_no_seed_fallback(self):
        frame = np.full((20, 20, 3), 30000, np.uint16)
        regions = np.zeros((20, 20), np.int32)
        regions[:, :2] = 1
        clear = regions == 1
        foreground = np.zeros(regions.shape, bool)
        result = color_compatible_ink(frame, regions, clear, foreground)
        self.assertTrue(result[10, 3])
        self.assertFalse(result[10, 8])
        self.assertFalse(color_compatible_ink(frame, regions, clear & False, foreground).any())


if __name__ == '__main__':
    unittest.main()
