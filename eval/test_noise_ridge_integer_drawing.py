"""Independent anisotropic-ridge algebra and unchanged physical data contracts."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from cadence.color_line_integer_drawing import (ColorLineIntegerConfig, _source_laplacian,
    _window_laplacian, fit_color_line_integer_drawing)
from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation
from cadence.local_noise_scatter import estimate_local_noise_scatter
from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise
from cadence.noise_ridge_integer_drawing import (_ridge_guide_transform,
    fit_noise_ridge_integer_drawing)
from eval.color_line_fixture import make_color_line_case


def _inputs(noise):
    training = make_color_line_case(noise=noise).training
    observations = tuple(CompositeObservation(o.source_id, o.drawing_id, o.time, o.image,
        o.background, o.local_to_screen, o.unoccluded) for o in training.observations)
    calibration = calibrate_noise(observations,
                                  config=NoiseCalibrationConfig(tile_size=12, coarse_sigma=1.))
    scatter = estimate_local_noise_scatter(observations, calibration=calibration)
    return observations, training.local_shape, calibration, scatter


class NoiseRidgeIntegerDrawingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = _inputs('none')
        cls.noisy = _inputs('shared_bgr')

    def test_transformed_pymatting_equals_direct_anisotropic_window_regression(self):
        rng = np.random.default_rng(490)
        shape = (6, 7)
        image = rng.random((*shape, 3))
        valid = np.ones(shape, bool)
        valid[2, 3] = False
        basis = rng.normal(size=(3, 3))
        scatter = basis @ basis.T * 2e-4
        epsilon = 1e-7
        transform, ridge = _ridge_guide_transform(scatter, epsilon)
        actual, metadata = _window_laplacian(image @ transform, valid, radius=1, epsilon=epsilon)
        expected = np.zeros((np.prod(shape), np.prod(shape)))
        center = np.eye(9) - np.ones((9, 9)) / 9
        windows = 0
        for y in range(1, shape[0] - 1):
            for x in range(1, shape[1] - 1):
                if not valid[y - 1:y + 2, x - 1:x + 2].all():
                    continue
                colors = image[y - 1:y + 2, x - 1:x + 2].reshape(9, 3)
                centered = center @ colors
                term = center - centered @ np.linalg.solve(centered.T @ centered + ridge, centered.T)
                yy, xx = np.indices((3, 3))
                indices = ((yy + y - 1) * shape[1] + xx + x - 1).ravel()
                expected[np.ix_(indices, indices)] += term
                windows += 1
        dense = actual.toarray()
        np.testing.assert_allclose(dense, expected, atol=3e-12, rtol=1e-11)
        np.testing.assert_allclose(dense, dense.T, atol=1e-12)
        np.testing.assert_allclose(dense @ np.ones(np.prod(shape)), 0, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(dense).min(), -1e-12)
        self.assertEqual(metadata['eligible_windows'], windows)

    def test_shared_noise_reduces_only_the_noisy_color_direction(self):
        sigma = 3e-4
        transform, ridge = _ridge_guide_transform(np.full((3, 3), sigma), 1e-7)
        luminance = np.ones(3) / np.sqrt(3)
        chromatic = np.array([1., -1., 0.]) / np.sqrt(2)
        np.testing.assert_allclose(transform @ chromatic, chromatic, atol=1e-11)
        np.testing.assert_allclose(transform @ luminance,
                                   luminance * np.sqrt(1e-7 / (1e-7 + 3 * sigma)), atol=1e-11)
        np.testing.assert_allclose(ridge, np.eye(3) * 1e-7 + sigma, atol=1e-18)

    def test_analysis_guide_is_not_clipped_and_original_source_is_unchanged(self):
        rng = np.random.default_rng(112)
        image = rng.uniform(0, 255, (5, 6, 3))
        observation = CompositeObservation(0, 'a', 0., image, image, np.eye(3), np.ones((5, 6), bool))
        original = observation.image.tobytes()
        transform = np.array([[2., -3., 0.], [0., 2., 0.], [0., 0., 1.]])
        guide = observation.image.astype(float) / 255 @ transform
        self.assertLess(guide.min(), 0)
        self.assertGreater(guide.max(), 1)
        actual, metadata = _source_laplacian(observation, (5, 6), radius=1, epsilon=1e-7,
                                              guide_transform=transform)
        expected, _ = _window_laplacian(guide, observation.unoccluded, radius=1, epsilon=1e-7)
        np.testing.assert_array_equal(actual.toarray(), expected.toarray())
        self.assertEqual(observation.image.tobytes(), original)
        self.assertEqual(metadata['observed_canonical_pixels'], 30)

    def test_zero_scatter_preserves_baseline_arrays_and_certificate_exactly(self):
        observations, shape, calibration, scatter = self.clean
        np.testing.assert_array_equal(scatter.scatter, np.zeros((3, 3)))
        with patch('pymatting.cf_laplacian', side_effect=AssertionError('clean prior must be disabled')):
            result = fit_noise_ridge_integer_drawing(iter(observations), shape,
                noise_calibration=calibration, noise_scatter=scatter)
        baseline = fit_integer_drawing(observations, shape)
        for name in ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'):
            self.assertEqual(getattr(result, name).tobytes(), getattr(baseline, name).tobytes())
        self.assertEqual(result.report['solver'], baseline.report['solver'])
        self.assertIsNone(result.report['noise_ridge_prior']['analysis_guide_transform'])

    def test_zero_scatter_with_explicit_prior_is_exact_original_color_line(self):
        observations, shape, calibration, scatter = self.clean
        settings = ColorLineIntegerConfig(optimizer='newton', strength_override=.001)
        result = fit_noise_ridge_integer_drawing(observations, shape,
            noise_calibration=calibration, noise_scatter=scatter, color_line_config=settings)
        baseline = fit_color_line_integer_drawing(observations, shape,
            noise_sigma=calibration.pooled_sigma, color_line_config=settings)
        np.testing.assert_array_equal(result.alpha, baseline.alpha)
        np.testing.assert_array_equal(result.premultiplied, baseline.premultiplied)
        self.assertEqual(result.report['solver'], baseline.report['solver'])

    def test_noisy_fit_is_physical_and_keeps_data_support_and_certified_convergence(self):
        observations, shape, calibration, scatter = self.noisy
        original = [(o.image.tobytes(), o.background.tobytes(), o.unoccluded.tobytes()) for o in observations]
        result = fit_noise_ridge_integer_drawing(iter(observations), shape,
            noise_calibration=calibration, noise_scatter=scatter)
        baseline = fit_integer_drawing(observations, shape)
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))
        self.assertEqual(result.report['data_only_solver'], baseline.report['solver'])
        self.assertEqual(result.report['global_observability'], baseline.report['global_observability'])
        self.assertTrue(result.report['solver']['converged'])
        self.assertTrue((result.alpha >= 0).all() and (result.alpha <= 1).all())
        self.assertTrue((result.premultiplied >= 0).all())
        self.assertTrue((result.premultiplied <= 255 * result.alpha[..., None] + 2e-5).all())
        unseen = result.observation_count == 0
        self.assertGreater(unseen.sum(), 0)
        self.assertFalse(result.supported[unseen].any())
        self.assertFalse(result.alpha[unseen].any())
        self.assertEqual(original, [(o.image.tobytes(), o.background.tobytes(), o.unoccluded.tobytes()) for o in observations])
        prior = result.report['noise_ridge_prior']
        self.assertEqual(prior['scatter_multiplier'], 1.)
        self.assertFalse(prior['noise_subtraction'])
        self.assertTrue(prior['window_eligibility_unchanged'])
        json.dumps(result.report, allow_nan=False)

    def test_malformed_scatter_transform_and_epsilon_are_rejected(self):
        for scatter in (np.ones((2, 2)), np.eye(3) * np.nan, np.diag([-1e-4, 0., 0.]),
                        np.eye(3, dtype=complex), [[1, 1, 0], [0, 1, 0], [0, 0, 1]]):
            with self.assertRaises(ValueError):
                _ridge_guide_transform(scatter, 1e-7)
        for epsilon in (0, -1, np.nan, True):
            with self.assertRaises(ValueError):
                _ridge_guide_transform(np.eye(3), epsilon)
        observations, shape, calibration, _ = self.clean
        for transform in (np.ones((2, 2)), np.eye(3) * np.nan, np.eye(3, dtype=complex)):
            with self.assertRaises(ValueError):
                fit_color_line_integer_drawing(observations, shape,
                    noise_sigma=calibration.pooled_sigma, guide_transform=transform)

    def test_mismatched_calibration_scatter_and_replayed_source_stream_are_rejected(self):
        observations, shape, calibration, scatter = self.clean
        bad = [dict(noise_calibration=replace(calibration, reliable=False)),
               dict(noise_calibration=replace(calibration, pooled_sigma=np.nan)),
               dict(noise_scatter=replace(scatter, source_ids=(99,))),
               dict(noise_scatter=replace(scatter, radius=2)),
               dict(color_line_config=object())]
        for overrides in bad:
            arguments = dict(noise_calibration=calibration, noise_scatter=scatter)
            arguments.update(overrides)
            with self.assertRaises(ValueError):
                fit_noise_ridge_integer_drawing(observations, shape, **arguments)
        for sources in (observations[:-1], observations[::-1], (*observations, observations[-1])):
            with self.assertRaises(ValueError):
                fit_noise_ridge_integer_drawing(sources, shape, noise_calibration=calibration, noise_scatter=scatter)


if __name__ == '__main__':
    unittest.main()
