"""Optimizer equivalence controls; no prior or heldout-driven parameter changes."""
import json
import unittest

import numpy as np

from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from cadence.preconditioned_integer_drawing import (
    PreconditionedSolverConfig, _scaled_solve, fit_preconditioned_integer_drawing,
)
from cadence.spatial_integer_drawing import SpatialIntegerConfig, _huber_tv, fit_spatial_integer_drawing
from eval.test_integer_drawing import fixture, objective
from eval.test_spatial_integer_drawing import calibration


class PreconditionedIntegerDrawingTests(unittest.TestCase):
    def test_same_physical_and_regularized_objectives_as_frozen_solver(self):
        for labels in (False, True):
            with self.subTest(labels=labels):
                source, alpha, _, _ = fixture(noise=1.7, labels=labels)
                config = InverseConfig(opacity_weight=2.)
                old = fit_spatial_integer_drawing(source, alpha.shape, config=config,
                                                   noise_calibration=calibration(1.7))
                new = fit_preconditioned_integer_drawing(source, alpha.shape, config=config,
                                                          noise_calibration=calibration(1.7))
                self.assertTrue(new.report['solver']['converged'], new.report['solver'])
                self.assertAlmostEqual(new.report['spatial_prior']['strength'], old.report['spatial_prior']['strength'])
                self.assertEqual(new.report['solver']['objective_initial'], old.report['solver']['objective_initial'])
                self.assertAlmostEqual(new.report['solver']['objective_final'], old.report['solver']['objective_final'], delta=1e-10)
                direct_sse, _ = objective(new, source, 2.)
                tv, _, _ = _huber_tv(new.alpha.ravel(), new.observation_count.ravel() > 0,
                                     alpha.shape, 1 / 255)
                expected = .5 * direct_sse + new.report['spatial_prior']['strength'] * tv
                self.assertAlmostEqual(expected, new.report['solver']['objective_final'], delta=1e-8)
                np.testing.assert_allclose(new.alpha, old.alpha, atol=1e-6)
                np.testing.assert_allclose(new.premultiplied, old.premultiplied, atol=2e-4)
                np.testing.assert_array_equal(new.supported, old.supported)
                self.assertEqual(new.report['global_observability'], old.report['global_observability'])
                json.dumps(new.report, allow_nan=False)

    def test_original_coordinate_stationarity_for_extreme_diagonal_scales(self):
        diagonal = np.array([1e-10, 1e-4, 1., 100., 1e6])
        target = np.array([-.1, .2, .8, 1.1, .4])

        def quadratic(value):
            difference = value - target
            return .5 * float(np.sum(diagonal * difference ** 2)), diagonal * difference

        result, report = _scaled_solve(quadratic, np.full(5, .5), np.ones(5), diagonal,
                                        PreconditionedSolverConfig())
        _, gradient = quadratic(result)
        actual = float(np.abs(result - np.clip(result - gradient, 0, 1)).max())
        self.assertEqual(report['stationarity_maximum'], actual)
        self.assertLessEqual(actual, 1e-7)
        self.assertTrue(report['converged'], report)
        self.assertLessEqual(report['scaled_gradient_tolerance'], 1e-10)

    def test_zero_prior_preserves_original_arrays_and_certificate(self):
        alpha = np.array([[.6, .7]], np.float32)
        p = alpha[..., None] * np.array([35, 120, 210], np.float32)
        source = []
        for index in range(64):
            below = np.full((1, 2, 3), 10 if index % 2 == 0 else 240, np.float32)
            source.append(CompositeObservation(index, 'quantized', index,
                p + (1 - alpha[..., None]) * below, below, np.eye(3), np.ones((1, 2), bool)))
        baseline = fit_integer_drawing(source, alpha.shape)
        for sigma, factor in ((0., .25), (1.7, 0.)):
            new = fit_preconditioned_integer_drawing(source, alpha.shape, noise_calibration=calibration(sigma),
                                                       spatial_config=SpatialIntegerConfig(prior_factor=factor))
            self.assertEqual(new.report['solver'], baseline.report['solver'])
            self.assertEqual(new.alpha.tobytes(), baseline.alpha.tobytes())
            self.assertEqual(new.premultiplied.tobytes(), baseline.premultiplied.tobytes())

    def test_never_observed_and_rank_deficiency_not_reclassified_by_prior(self):
        for constant in (False, True):
            source, alpha, _, hidden = fixture(noise=1.7, hidden=True, constant=constant)
            result = fit_preconditioned_integer_drawing(source, alpha.shape, noise_calibration=calibration(1.7))
            baseline = fit_integer_drawing(source, alpha.shape)
            self.assertFalse(result.supported[hidden].any())
            self.assertTrue((result.alpha[hidden] == 0).all())
            np.testing.assert_array_equal(result.supported, baseline.supported)
            self.assertEqual(result.report['global_observability'], baseline.report['global_observability'])

    def test_tiny_budget_is_not_called_converged(self):
        source, alpha, _, _ = fixture(noise=1.7)
        result = fit_preconditioned_integer_drawing(source, alpha.shape, noise_calibration=calibration(1.7),
            solver_config=PreconditionedSolverConfig(maximum_iterations=1))
        self.assertFalse(result.report['solver']['converged'])

    def test_configuration_validation(self):
        for values in (dict(maximum_iterations=True), dict(maximum_iterations=0), dict(gradient_tolerance=0)):
            with self.assertRaises(ValueError):
                PreconditionedSolverConfig(**values)


if __name__ == '__main__':
    unittest.main()
