"""Oracle-only checks for fresh procedural-art recovery holdout cases."""
from dataclasses import fields
import unittest

import numpy as np

from eval.recovery_fixture import ObservationPair, ObservationSequence
from eval.recovery_holdout import _flat_figure, _segmented_figure, make_recovery_holdout


class RecoveryHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_recovery_holdout()

    def test_holdout_is_small_deterministic_and_rgb_only(self):
        repeated = make_recovery_holdout()
        self.assertEqual(len(self.cases), 3)
        self.assertEqual(sum(len(case.observations.frames) - 1 for case in self.cases), 12)
        self.assertEqual([field.name for field in fields(ObservationSequence)], ['frames', 'times', 'source_fps'])
        self.assertEqual([field.name for field in fields(ObservationPair)],
                         ['source', 'target', 'source_time', 'target_time'])
        for first, second in zip(self.cases, repeated):
            np.testing.assert_array_equal(first.observations.frames, second.observations.frames)
            self.assertFalse(first.observations.frames.flags.writeable)

    def test_new_assets_are_valid_premultiplied_complete_cels(self):
        for factory in (_flat_figure, _segmented_figure):
            for pose in range(4):
                pixels, alpha = factory(pose)
                self.assertEqual(pixels.dtype, np.float32)
                self.assertEqual(alpha.dtype, np.float32)
                self.assertGreater((alpha > .99).sum(), 1000)
                self.assertTrue((pixels <= 255 * alpha[..., None] + 1e-4).all())
                self.assertFalse(pixels[alpha == 0].any())

    def test_flat_figure_redraw_is_localized_to_mouth_not_alpha_or_body(self):
        original, alpha = _flat_figure(0)
        for pose in (1, 2, 3):
            changed, new_alpha = _flat_figure(pose)
            np.testing.assert_array_equal(alpha, new_alpha)
            difference = np.abs(changed - original).max(axis=2) > 1
            self.assertGreater(difference.sum(), 10)
            self.assertLess(difference.sum(), 120)
            outside_mouth = difference.copy()
            outside_mouth[40:53, 53:72] = False
            self.assertFalse(outside_mouth.any())

    def test_flat_figure_retains_a_thin_full_length_prop(self):
        _, alpha = _flat_figure(0)
        self.assertGreater((alpha[5:124, 14:29] > .01).sum(), 200)
        truth = self.cases[0].truth
        details = truth.detail_masks(.7)['figure']
        self.assertGreater(details.sum(), 300)
        error = np.abs(truth.render(.7) - truth.control(.7, 'held-placement')).max(axis=2)
        self.assertGreater((error[details] > 10).sum(), 100)

    def test_all_cases_penalize_source_held_placement_during_unchanged_artwork(self):
        for case in self.cases:
            truth = case.truth
            pair = truth.pair(0)
            self.assertTrue(all(pair.drawing_same.values()))
            error = np.abs(truth.render(.7) - truth.control(.7, 'held-placement')).max(axis=2)
            for name in truth.layer_names[1:]:
                self.assertGreater((error[truth.visible_masks(.7)[name]] > 10).sum(), 50, case.name)

    def test_mouth_blending_is_detectable_without_a_global_error_average(self):
        truth = self.cases[0].truth
        error = np.abs(truth.render(1.7) - truth.control(1.7, 'drawing-blend')).max(axis=2)
        self.assertGreater((error > 15).sum(), 8)
        self.assertGreater(error.max(), 50)
        np.testing.assert_array_equal(truth.render(1), truth.control(1, 'drawing-blend'))

    def test_noisy_similarity_case_has_real_occlusion_scale_and_rotation(self):
        case = self.cases[1]
        truth, pair = case.truth, case.truth.pair(0)
        for name in ('rear', 'front'):
            linear = pair.transforms[name][:2, :2]
            self.assertGreater(abs(linear[1, 0]), .015)
            self.assertGreater(abs(np.linalg.det(linear) - 1), .02)
        self.assertGreater(np.abs(case.observations.frames[0] - truth.render(0)).mean(), 1)
        self.assertGreater(np.abs(truth.render(2) - truth.control(2, 'reversed-depth')).max(), 30)
        counts = [truth.visible_masks(t)['rear'].sum() for t in range(5)]
        self.assertLess(min(counts), max(counts) * .8)

    def test_evaluation_truth_keeps_full_layer_denominators_separate(self):
        for case in self.cases:
            for index in range(4):
                pair = case.truth.pair(index)
                for name in pair.transforms:
                    self.assertFalse((pair.feature_masks[name] & ~pair.visible_masks[name]).any())
                    self.assertFalse((pair.target_masks[name] & ~pair.target_visible_masks[name]).any())
                    self.assertGreater(pair.visible_masks[name].sum(), 0)


if __name__ == '__main__':
    unittest.main()
