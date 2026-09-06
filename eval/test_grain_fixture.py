"""Grain controls preserve clean geometry, weak ink, and explicit ambiguity."""
from dataclasses import fields
import unittest

import cv2
import numpy as np

from eval.grain_fixture import GrainSpec, _NoiseControlTruth, _faint_sprite, correlated_grain, make_grain_suite
from eval.recovery_fixture import ObservationPair, ObservationSequence


class GrainFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_grain_suite()
        cls.by_name = {case.name: case for case in cls.cases}

    def test_suite_is_bounded_and_observations_do_not_expose_noise_parameters(self):
        self.assertEqual(len(self.cases), 20)
        self.assertEqual(sum(len(case.observations.frames) - 1 for case in self.cases), 20)
        self.assertEqual([field.name for field in fields(ObservationSequence)], ['frames', 'times', 'source_fps'])
        self.assertEqual([field.name for field in fields(ObservationPair)],
                         ['source', 'target', 'source_time', 'target_time'])
        self.assertFalse(hasattr(self.cases[0].observations, 'grain_spec'))

    def test_noise_is_deterministic_zero_mean_and_has_declared_amplitude(self):
        spec = GrainSpec(2.5, .9, .35, .3, (1., .8, 1.2))
        noise = correlated_grain((224, 384), 2, spec, seed=731)
        np.testing.assert_array_equal(noise, correlated_grain((224, 384), 2, spec, seed=731))
        self.assertLess(abs(float(noise.mean())), .01)
        np.testing.assert_allclose(noise.std(axis=(1, 2)), 2.5, atol=.12)
        self.assertGreater(np.abs(noise[..., 0] - noise[..., 2]).mean(), .3)

    def test_spatial_radius_and_temporal_screen_correlation_are_real(self):
        fine = correlated_grain((224, 384), 2, GrainSpec(3, 0, 0), seed=733)
        coarse = correlated_grain((224, 384), 2, GrainSpec(3, 1.7, .8), seed=733)
        correlation = lambda first, second: np.corrcoef(first.ravel(), second.ravel())[0, 1]
        self.assertLess(abs(correlation(fine[0, :, :-1, 0], fine[0, :, 1:, 0])), .03)
        self.assertGreater(correlation(coarse[0, :, :-1, 0], coarse[0, :, 1:, 0]), .8)
        self.assertLess(abs(correlation(fine[0], fine[1])), .03)
        self.assertGreater(correlation(coarse[0], coarse[1]), .7)
        fixed = correlated_grain((224, 384), 2, GrainSpec(3, 1., 1.), seed=735)
        np.testing.assert_array_equal(fixed[0], fixed[1])

    def test_grain_changes_only_observations_not_clean_truth_or_masks(self):
        for scene in ('camera_pan', 'held_outline', 'moving_mouth_redraw', 'faint_ink_redraw'):
            clean = self.by_name[f'grain_{scene}_clean']
            noisy = self.by_name[f'grain_{scene}_coarse_screen_correlated']
            for time in (0., .4, 1.):
                np.testing.assert_array_equal(clean.truth.render(time), noisy.truth.render(time))
            self.assertGreater(np.abs(noisy.observations.frames[0] - noisy.truth.render(0)).mean(), 2)
            first, second = clean.truth.pair(0), noisy.truth.pair(0)
            for name in first.transforms:
                np.testing.assert_array_equal(first.feature_masks[name], second.feature_masks[name])
                np.testing.assert_array_equal(first.redraw_masks[name], second.redraw_masks[name])
                np.testing.assert_array_equal(first.faint_ink_masks[name], second.faint_ink_masks[name])

    def test_held_artwork_does_not_acquire_false_redraw_truth_from_grain(self):
        case = self.by_name['grain_held_outline_coarse_screen_correlated']
        pair = case.truth.pair(0)
        self.assertTrue(pair.drawing_same['figure'])
        self.assertFalse(pair.redraw_masks['figure'].any())
        np.testing.assert_allclose(pair.transforms['figure'], np.eye(3), atol=1e-10)

    def test_weak_real_mouth_and_eye_changes_remain_explicit_redraws(self):
        old, _ = _faint_sprite(0)
        new, _ = _faint_sprite(1)
        np.testing.assert_array_equal(old[1], new[1])
        changed = np.abs(old[0] - new[0]).max(axis=2)
        self.assertGreater((changed > 0).sum(), 10)
        self.assertEqual(changed.max(), 6)
        pair = self.by_name['grain_faint_ink_redraw_coarse_screen_correlated'].truth.pair(0)
        self.assertFalse(pair.drawing_same['figure'])
        self.assertGreater(pair.redraw_masks['figure'].sum(), 20)
        self.assertGreater(pair.faint_ink_masks['figure'].sum(), 60)

    def test_smoothing_and_loose_threshold_controls_erase_genuine_faint_ink(self):
        old, ink = _faint_sprite(0)
        changed, _ = _faint_sprite(1)
        difference = np.abs(old[0] - changed[0]).max(axis=2)
        self.assertFalse((difference > 8).any(), 'a loose difference threshold misses every real redraw pixel')
        blurred = cv2.GaussianBlur(old[0], (9, 9), 1.5)
        self.assertGreater(np.abs(blurred - old[0])[ink].max(), 3)
        self.assertGreater((difference > 0).sum(), 10)

    def test_flat_and_gradient_controls_cannot_certify_unique_motion(self):
        for case in self.cases[-4:]:
            pair = case.truth.pair(0)
            self.assertFalse(pair.unique_fractional_truth)
            self.assertFalse(pair.clean_motion_identifiable['background'])
        for gradient in (False, True):
            control = _NoiseControlTruth(gradient)
            for time in (0., 1.):
                np.testing.assert_array_equal(control.render(time), control.alternative_render(time))
        fixed = self.by_name['grain_control_flat_screen_fixed'].observations
        np.testing.assert_array_equal(fixed.frames[0], fixed.frames[1])

    def test_grain_parameters_reject_invalid_correlation_and_scale(self):
        for spec in (GrainSpec(-1, 1, .5), GrainSpec(1, -1, .5), GrainSpec(1, 1, 1.1)):
            with self.assertRaises(ValueError):
                correlated_grain((32, 48), 2, spec, seed=1)


if __name__ == '__main__':
    unittest.main()
