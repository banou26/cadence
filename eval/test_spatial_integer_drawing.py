"""Independent tiny controls for an explicit alpha prior, not a recovery claim."""
from dataclasses import replace
import gc
import json
import unittest
import weakref

import numpy as np

from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from cadence.noise_calibration import NoiseCalibration
from cadence.spatial_integer_drawing import SpatialIntegerConfig, _huber_tv, fit_spatial_integer_drawing
from eval.test_integer_drawing import fixture, objective


def calibration(sigma):
    return NoiseCalibration(np.eye(3) * sigma ** 2, np.full(3, sigma), sigma, True,
                            'synthetic test calibration', {}, {}, {})


class SpatialIntegerDrawingTests(unittest.TestCase):
    def test_clean_zero_noise_preserves_original_and_thin_partial_details(self):
        source, alpha, premultiplied, _ = fixture()
        result = fit_spatial_integer_drawing(source, alpha.shape, noise_calibration=calibration(0))
        self.assertTrue(result.report['solver']['converged'])
        np.testing.assert_allclose(result.alpha, alpha, atol=2e-7)
        np.testing.assert_allclose(result.premultiplied, premultiplied, atol=5e-5)
        np.testing.assert_allclose(result.alpha[3, 5:8], 1, atol=2e-7)
        np.testing.assert_allclose(result.alpha[alpha == .4], .4, atol=2e-7)
        self.assertEqual(result.report['spatial_prior']['strength'], 0)
        self.assertFalse(result.alpha.flags.writeable)
        json.dumps(result.report, allow_nan=False)

    def test_zero_strength_preserves_prequantization_certificate_and_every_array(self):
        alpha = np.array([[.6, .7]], np.float32)
        p = alpha[..., None] * np.array([35, 120, 210], np.float32)
        source = []
        for index in range(64):
            below = np.full((1, 2, 3), 10 if index % 2 == 0 else 240, np.float32)
            source.append(CompositeObservation(index, 'quantization', index,
                p + (1 - alpha[..., None]) * below, below, np.eye(3), np.ones((1, 2), bool)))
        baseline = fit_integer_drawing(source, alpha.shape)
        self.assertTrue(baseline.report['solver']['converged'])
        for sigma, factor in ((0., .25), (1.7, 0.)):
            with self.subTest(sigma=sigma, factor=factor):
                result = fit_spatial_integer_drawing(source, alpha.shape,
                    noise_calibration=calibration(sigma), spatial_config=SpatialIntegerConfig(prior_factor=factor))
                self.assertEqual(result.report['solver'], baseline.report['solver'])
                self.assertEqual(result.report['data_only_solver'], baseline.report['solver'])
                self.assertFalse(result.report['spatial_prior']['active'])
                self.assertIn('certificate unchanged', result.report['spatial_prior']['disabled_reason'])
                for name in ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio'):
                    self.assertEqual(getattr(result, name).tobytes(), getattr(baseline, name).tobytes())
        unfinished = fit_spatial_integer_drawing(source, alpha.shape, noise_calibration=calibration(0),
                                                  config=InverseConfig(iterations=1))
        self.assertFalse(unfinished.report['solver']['converged'])

    def test_noisy_prior_lowers_declared_objective_without_support_inflation(self):
        source, alpha, _, _ = fixture(noise=1.7)
        baseline = fit_integer_drawing(source, alpha.shape)
        result = fit_spatial_integer_drawing(iter(source), alpha.shape, noise_calibration=calibration(1.7))
        report = result.report
        self.assertTrue(report['solver']['converged'], report['solver'])
        self.assertLess(report['solver']['objective_final'], report['solver']['objective_initial'])
        self.assertAlmostEqual(objective(result, source)[0], report['solver']['equation_squared_error'], delta=1e-8)
        self.assertGreaterEqual(objective(result, source)[0] + 1e-8, objective(baseline, source)[0])
        np.testing.assert_array_equal(result.supported, baseline.supported)
        self.assertEqual(report['global_observability'], baseline.report['global_observability'])
        self.assertLess(float(np.abs(result.alpha[3, 5:8] - 1).max()), .03)
        self.assertLess(float(np.abs(result.alpha[alpha == .4] - .4).max()), .03)
        self.assertGreaterEqual(float(result.premultiplied.min()), 0)
        self.assertTrue(np.all(result.premultiplied <= 255 * result.alpha[..., None] + 2e-5))

    def test_opacity_labels_remain_in_same_data_objective(self):
        source, alpha, _, _ = fixture(noise=1.7, labels=True)
        config = InverseConfig(opacity_weight=2.)
        result = fit_spatial_integer_drawing(source, alpha.shape, config=config,
                                             noise_calibration=calibration(1.7))
        self.assertAlmostEqual(objective(result, source, 2.)[0],
                               result.report['solver']['equation_squared_error'], delta=1e-8)

    def test_never_observed_has_no_spatial_edges_or_inferred_value(self):
        source, alpha, _, hidden = fixture(hidden=True, noise=1.7)
        result = fit_spatial_integer_drawing(source, alpha.shape, noise_calibration=calibration(1.7))
        self.assertFalse(result.supported[hidden].any())
        self.assertTrue((result.alpha[hidden] == 0).all())
        self.assertTrue((result.premultiplied[hidden] == 0).all())
        valid = ~hidden
        edges = int((valid[:-1] & valid[1:]).sum() + (valid[:, :-1] & valid[:, 1:]).sum())
        self.assertEqual(result.report['spatial_prior']['edges'], edges)

    def test_rank_deficient_data_not_made_observed_by_regularization(self):
        source, alpha, _, _ = fixture(constant=True, noise=1.7)
        result = fit_spatial_integer_drawing(source, alpha.shape, noise_calibration=calibration(1.7))
        self.assertEqual(result.report['global_observability']['status'], 'rank_deficient')
        self.assertFalse(result.supported.any())
        with self.assertRaises(ValueError):
            result.render(np.eye(3), alpha.shape)

    def test_bounded_iterations_leave_nonconvergence_explicit(self):
        source, alpha, _, _ = fixture(noise=1.7)
        result = fit_spatial_integer_drawing(source, alpha.shape, noise_calibration=calibration(1.7),
                                             spatial_config=SpatialIntegerConfig(maximum_iterations=1))
        self.assertFalse(result.report['solver']['converged'])

    def test_huber_gradient_and_unobserved_barrier_against_differences(self):
        shape = (3, 4)
        alpha = np.random.default_rng(42).uniform(.2, .8, np.prod(shape))
        alpha[0:2] = [.3, .301]
        observed = np.ones(len(alpha), bool)
        observed[6] = False
        _, gradient, _ = _huber_tv(alpha, observed, shape, 1 / 255)
        for index in range(len(alpha)):
            plus, minus = alpha.copy(), alpha.copy()
            plus[index] += 1e-7
            minus[index] -= 1e-7
            numerical = (_huber_tv(plus, observed, shape, 1 / 255)[0]
                         - _huber_tv(minus, observed, shape, 1 / 255)[0]) / 2e-7
            self.assertAlmostEqual(gradient[index], numerical, delta=1e-7)
        self.assertEqual(gradient[6], 0)

    def test_validation_and_exact_translation_rejections_are_inherited(self):
        source, alpha, _, _ = fixture()
        with self.assertRaises(ValueError):
            fit_spatial_integer_drawing([source[0], source[0]], alpha.shape)
        with self.assertRaises(ValueError):
            fit_spatial_integer_drawing([source[0], replace(source[1], drawing_id='other')], alpha.shape)
        matrix = source[0].local_to_screen.copy()
        matrix[0, 2] = np.nextafter(matrix[0, 2], 100.)
        with self.assertRaisesRegex(ValueError, 'exact integer'):
            fit_spatial_integer_drawing([replace(source[0], local_to_screen=matrix)], alpha.shape)
        for args in (dict(prior_factor=-1), dict(huber_delta=0), dict(maximum_iterations=True)):
            with self.assertRaises(ValueError):
                SpatialIntegerConfig(**args)

    def test_low_opacity_one_pixel_detail_is_scored_separately(self):
        alpha = np.zeros((5, 8), np.float32)
        alpha[1:4, 1:4] = 1
        alpha[2, 4:7] = .06
        p = alpha[..., None] * np.array([35, 120, 210], np.float32)
        rng, source = np.random.default_rng(28), []
        for index, value in enumerate((20, 80, 160, 220)):
            below = np.full((*alpha.shape, 3), value, np.float32)
            image = np.clip(p + (1 - alpha[..., None]) * below
                            + rng.normal(0, 1.7, p.shape), 0, 255).astype(np.float32)
            source.append(CompositeObservation(index, 'detail', index, image, below,
                                                np.eye(3), np.ones(alpha.shape, bool)))
        result = fit_spatial_integer_drawing(source, alpha.shape, noise_calibration=calibration(1.7))
        self.assertLess(float(np.abs(result.alpha[2, 4:7] - .06).max()), .02)
        self.assertTrue(result.supported[2, 4:7].all())

    def test_single_pass_releases_original_observation_objects(self):
        released = []

        def stream():
            for index, value in enumerate((20., 80., 160., 220.)):
                below = np.full((4, 7, 3), value, np.float32)
                item = CompositeObservation(index, 'stream', index, 35 + .5 * below,
                                            below, np.eye(3), np.ones((4, 7), bool))
                reference = weakref.ref(item)
                yield item
                del item
                gc.collect()
                released.append(reference() is None)

        result = fit_spatial_integer_drawing(stream(), (4, 7), noise_calibration=calibration(0))
        self.assertEqual(released, [True] * 4)
        self.assertEqual(result.report['solver']['retained_source_images'], 0)


if __name__ == '__main__':
    unittest.main()
