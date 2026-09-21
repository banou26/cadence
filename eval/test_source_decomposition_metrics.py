"""Truth-based judge controls: perfect, nothing, everything and fractional alpha."""
import unittest

import numpy as np

from eval.source_decomposition_metrics import aggregate, frame_metrics, paint_counts


class SourceDecompositionMetricTests(unittest.TestCase):
    def setUp(self):
        self.target = np.array([[0, 1, .25], [1, 0, 0]], np.float32)
        self.front = np.array([[0, 0, .5], [1, 0, 0]], np.float32)
        self.truth = self.front+(1-self.front)*self.target

    def test_perfect_none_and_everything_are_distinguished(self):
        perfect = paint_counts(self.truth, self.target, self.front)
        nothing = paint_counts(np.zeros_like(self.truth), self.target, self.front)
        everything = paint_counts(np.ones_like(self.truth), self.target, self.front)
        self.assertEqual(perfect['scenery_carried_pixels'], 0)
        self.assertEqual(perfect['missed_foreground_pixels'], 0)
        self.assertEqual(perfect['alpha_absolute_error_sum'], 0)
        self.assertEqual(nothing['missed_foreground_pixels'], 3)
        self.assertEqual(nothing['scenery_carried_pixels'], 0)
        self.assertEqual(everything['scenery_carried_pixels'], 3)
        self.assertEqual(everything['missed_foreground_pixels'], 0)
        self.assertEqual(everything['opaque_on_fractional_pixels'], 1)

    def test_no_foreground_still_exposes_full_screen_scenery_copy(self):
        empty = np.zeros((2, 3), np.float32)
        perfect = paint_counts(empty, empty, empty)
        full = paint_counts(np.ones_like(empty), empty, empty)
        self.assertEqual(perfect['foreground_pixels'], 0)
        self.assertEqual(full['scenery_carried_pixels'], 6)

    def test_opaque_front_excludes_hidden_target_not_visible_front(self):
        counts = paint_counts(self.truth, self.target, self.front)
        self.assertEqual(counts['visible_target_pixels'], 2)
        self.assertEqual(counts['visible_front_pixels'], 2)
        self.assertEqual(counts['foreground_pixels'], 3)

    def test_tiny_alpha_is_not_removed_as_noise(self):
        target = np.full((1, 1), np.finfo(np.float32).tiny, np.float32)
        none = np.zeros_like(target)
        counts = paint_counts(none, target, none)
        self.assertEqual(counts['missed_foreground_pixels'], 1)
        self.assertGreater(counts['alpha_absolute_error_sum'], 0)

    def test_unsupported_pixels_remain_in_rgb_error_population(self):
        source = np.full((2, 3, 3), 100., np.float32)
        actual = source.copy()
        actual[0, 0] = 0
        supported = np.ones((2, 3), bool)
        supported[0, 0] = False
        row = frame_metrics(actual, supported, self.truth, source, self.target, self.front)
        self.assertEqual(row['sampling_uncovered_pixels'], 1)
        self.assertEqual(row['rgb_pixels_over_four'], 1)
        self.assertEqual(row['rgb_sampling_covered_pixels_over_four'], 0)
        self.assertEqual(row['rgb_sampling_uncovered_pixels_over_four'], 1)
        self.assertEqual(row['rgb_max_error'], 100.)
        summary = aggregate((row, row))
        self.assertEqual(summary['screen_pixels'], 12)
        self.assertEqual(summary['rgb_pixels_over_four'], 2)
        self.assertEqual(summary['rgb_max_error'], 100.)
        self.assertFalse(summary['artifact_free_claim'])

    def test_invalid_shapes_ranges_and_missing_frame_fields_refused(self):
        with self.assertRaises(ValueError):
            paint_counts(self.truth > 0, self.target, self.front)
        with self.assertRaises(ValueError):
            paint_counts(self.truth*2, self.target, self.front)
        with self.assertRaises(ValueError):
            paint_counts(self.truth[:, :2], self.target, self.front)
        with self.assertRaises(ValueError):
            aggregate(())
        with self.assertRaises(ValueError):
            aggregate((dict(one=1), dict(two=2)))


if __name__ == '__main__':
    unittest.main()
