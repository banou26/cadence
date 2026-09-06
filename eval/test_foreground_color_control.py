import unittest

import numpy as np

from cadence.foreground_color_control import estimate_foreground_colors, error_summary


class ForegroundColorControlTests(unittest.TestCase):
    def setUp(self):
        self.alpha = np.array([[0, .25, 1], [.5, .75, 1]], np.float32)
        self.foreground = np.full((2, 3, 3), .2, np.float32)
        self.background = np.full((2, 3, 3), .8, np.float32)
        self.image = (self.alpha[..., None] * self.foreground
                      + (1-self.alpha[..., None]) * self.background) * 255

    def estimator(self, image, alpha, *, return_background):
        self.assertTrue(return_background)
        np.testing.assert_array_equal(alpha, self.alpha)
        np.testing.assert_allclose(image * 255, self.image)
        return self.foreground.copy(), self.background.copy()

    def test_opaque_exact_transparent_zero_and_no_coverage_change(self):
        result = estimate_foreground_colors(self.image, self.alpha, estimator=self.estimator)
        np.testing.assert_array_equal(result['offset_ml'][self.alpha == 1], self.image[self.alpha == 1])
        np.testing.assert_array_equal(result['offset_ml'][self.alpha == 0], 0)
        np.testing.assert_array_equal(result['alpha'], self.alpha)
        np.testing.assert_array_equal(result['attenuation'], 1-self.alpha)
        self.assertNotIn('known', result)

    def test_inference_does_not_become_observation_support(self):
        result = estimate_foreground_colors(self.image, self.alpha, estimator=self.estimator)
        np.testing.assert_array_equal(result['inferred_support'], (self.alpha > 0) & (self.alpha < 1))
        self.assertFalse(result['failed_support'].any())

    def test_foreground_separation_removes_naive_color_bleed(self):
        result = estimate_foreground_colors(self.image, self.alpha, estimator=self.estimator)
        background = result['fitted_background_diagnostic'] * result['attenuation'][..., None]
        np.testing.assert_allclose(result['offset_ml'] + background, self.image, atol=3e-5)
        difference = np.abs(result['offset_alpha_source'] + background - self.image)
        self.assertGreater(float(difference[result['inferred_support']].mean()), 25)

    def test_failed_estimate_is_flagged_and_only_numerically_replaced(self):
        self.foreground[1, 0, 0] = np.nan
        result = estimate_foreground_colors(self.image, self.alpha, estimator=self.estimator)
        self.assertTrue(result['failed_support'][1, 0])
        np.testing.assert_allclose(result['offset_ml'][1, 0], result['offset_alpha_source'][1, 0])
        self.assertTrue(np.isfinite(result['offset_ml']).all())

    def test_invalid_alpha_rejected(self):
        for value in (-.1, 1.1, np.nan):
            alpha = self.alpha.copy()
            alpha[0, 0] = value
            with self.assertRaises(ValueError):
                estimate_foreground_colors(self.image, alpha, estimator=self.estimator)

    def test_estimator_geometry_rejected(self):
        with self.assertRaises(ValueError):
            estimate_foreground_colors(self.image, self.alpha,
                                      estimator=lambda *args, **kw: (np.zeros((1, 1, 3)), self.background))

    def test_summary_empty_support_is_not_zero_error_evidence(self):
        summary = error_summary(self.image, self.image, np.zeros(self.alpha.shape, bool))
        self.assertEqual(summary['pixels'], 0)
        self.assertIsNone(summary['mean'])


if __name__ == '__main__':
    unittest.main()
