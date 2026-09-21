import unittest

import numpy as np

from source_clear_contrast import footprint_contrast


class ClearFootprintContrastTests(unittest.TestCase):
    def fixture(self, source=(160., 150., 140.)):
        color = np.array([source], np.float32)
        taps = np.full((4, 1, 4, 3), [220., 210., 200.], np.float32)
        weights = np.full((4, 1, 4), .25, np.float32)
        clear = np.ones((4, 1, 4), bool)
        eligible = np.ones((4, 1), bool)
        frames = np.array([0, 6, 12, 18], np.int64)
        return color, taps, weights, clear, eligible, frames

    def test_flat_background_distinct_foreground_passes_both_separate_controls(self):
        result = footprint_contrast(*self.fixture())
        self.assertTrue(result.supported[0])
        self.assertTrue(result.single_pass_unexplained[0])
        self.assertTrue(result.footprint_unexplained[0])
        self.assertEqual(result.direct_distance[0], 60)
        self.assertEqual(result.footprint_distance[0], 60)
        self.assertEqual(result.clear_count[0], 4)
        self.assertEqual(result.clear_span[0], 18)

    def test_roundtrip_static_edge_can_fail_sample_contrast_but_not_raw_footprint(self):
        values = list(self.fixture(source=(255., 255., 255.)))
        values[1][:, :, (0, 2)] = 0
        values[1][:, :, (1, 3)] = 255
        result = footprint_contrast(*values)
        self.assertTrue(result.single_pass_unexplained[0])
        self.assertEqual(result.direct_distance[0], 127.5)
        self.assertFalse(result.footprint_unexplained[0])
        self.assertEqual(result.footprint_distance[0], 0)

    def test_direct_reprojection_at_same_phase_avoids_atlas_roundtrip_blur(self):
        source = np.array([0., 0., 255., 255.], np.float32)
        atlas = .5 * source[:-1] + .5 * source[1:]
        back_to_home = .5 * atlas[:-1] + .5 * atlas[1:]
        self.assertEqual(back_to_home[0], 63.75)
        values = list(self.fixture(source=(0., 0., 0.)))
        values[1][:, :, 0] = 0
        values[2][:] = [1., 0., 0., 0.]
        result = footprint_contrast(*values)
        self.assertTrue(result.supported[0])
        self.assertFalse(result.single_pass_unexplained[0])
        self.assertFalse(result.footprint_unexplained[0])
        self.assertTrue((result.direct_samples == 0).all())

    def test_any_positive_unknown_tap_refuses_even_tiny_weight(self):
        values = list(self.fixture())
        values[2][:] = [1., 1e-12, 0., 0.]
        values[3][:, :, 1] = False
        result = footprint_contrast(*values)
        self.assertFalse(result.eligible_donors.any())
        self.assertFalse(result.supported.any())
        self.assertFalse(result.footprint_unexplained.any())
        self.assertTrue((result.clear_span == 0).all())
        self.assertTrue((result.footprint_low == 0).all())

    def test_zero_weight_unknown_taps_cannot_change_envelope_or_support(self):
        values = list(self.fixture())
        values[2][:] = [1., 0., 0., 0.]
        values[1][:, :, 1:] = [0., 255., 0.]
        values[3][:, :, 1:] = False
        result = footprint_contrast(*values)
        self.assertTrue(result.supported[0])
        np.testing.assert_array_equal(result.footprint_low[0], [220., 210., 200.])
        np.testing.assert_array_equal(result.footprint_high[0], [220., 210., 200.])

    def test_temporal_count_span_and_range_are_not_relaxed(self):
        for mode in ('count', 'span', 'range'):
            values = list(self.fixture())
            if mode == 'count':
                values[4][0] = False
            elif mode == 'span':
                values[5][-1] = 17
            else:
                values[1][-1] -= 13
            result = footprint_contrast(*values)
            self.assertFalse(result.supported[0])
            self.assertFalse(result.single_pass_unexplained[0])
            self.assertFalse(result.footprint_unexplained[0])

    def test_contrast_threshold_remains_strictly_over_twelve(self):
        values = list(self.fixture(source=(208., 198., 188.)))
        result = footprint_contrast(*values)
        self.assertTrue(result.supported[0])
        self.assertFalse(result.footprint_unexplained[0])
        values[0][0, 0] -= np.float32(1 / 257)
        self.assertTrue(footprint_contrast(*values).footprint_unexplained[0])

    def test_color_box_can_refuse_real_foreground_as_documented_conservative_limit(self):
        values = list(self.fixture(source=(60., 60., 0.)))
        values[1][:, :, (0, 2)] = [60., 0., 0.]
        values[1][:, :, (1, 3)] = [0., 60., 0.]
        result = footprint_contrast(*values)
        self.assertTrue(result.single_pass_unexplained[0])
        self.assertFalse(result.footprint_unexplained[0])
        # C is outside the actual two-color convex hull but inside its loose box.
        self.assertEqual(result.footprint_distance[0], 0)

    def test_multiple_queries_and_inputs_are_immutable(self):
        one = self.fixture()
        values = [np.repeat(one[0], 2, axis=0)]
        values.extend(np.repeat(value, 2, axis=1) for value in one[1:5])
        values.append(one[5].copy())
        values[4][:, 1] = False
        originals = [value.copy() for value in values]
        result = footprint_contrast(*values)
        np.testing.assert_array_equal(result.supported, [True, False])
        np.testing.assert_array_equal(result.clear_count, [4, 0])
        for value, before in zip(values, originals):
            np.testing.assert_array_equal(value, before)

    def test_distinct_ordered_integer_frames_required_without_unsigned_span_wrap(self):
        for frames in (np.array([0, 6, 6, 18]), np.array([18, 12, 6, 0]), np.array([-1, 6, 12, 18]),
                       np.array([0., 6., 12., 18.]), np.array([0, 6, 12, 2**64-1], np.uint64)):
            values = list(self.fixture())
            values[-1] = frames
            with self.assertRaisesRegex(ValueError, 'frame IDs'):
                footprint_contrast(*values)
        values = list(self.fixture())
        values[-1] = np.array([0, 6, 12, 18], np.uint64)
        self.assertEqual(footprint_contrast(*values).clear_span[0], 18)

    def test_invalid_shape_dtype_color_and_weight_contracts_refuse(self):
        for index, replacement in ((0, None), (0, np.zeros((1, 3), np.float64)),
                                   (1, np.zeros((4, 1, 3, 3), np.float32)),
                                   (2, np.zeros((4, 1, 4), np.float32)),
                                   (3, np.ones((4, 1, 4), np.uint8)),
                                   (4, np.ones((4, 1), np.uint8))):
            values = list(self.fixture())
            values[index] = replacement
            with self.assertRaises(ValueError):
                footprint_contrast(*values)
        for field, bad in ((0, np.nan), (1, 256.), (1, -1.), (2, np.inf)):
            values = list(self.fixture())
            values[field].flat[0] = bad
            with self.assertRaises(ValueError):
                footprint_contrast(*values)
        values = list(self.fixture())
        values[2][:] = [.5, 0., 0., .5]
        with self.assertRaisesRegex(ValueError, 'separable'):
            footprint_contrast(*values)


if __name__ == '__main__':
    unittest.main()
