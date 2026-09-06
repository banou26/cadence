"""Physical and dependence controls for the source-time covariance kernel."""
import unittest

import numpy as np
from scipy.optimize import minimize

from cadence.trajectory_drawing import fit_trajectory_pixel


class TrajectoryDrawingTests(unittest.TestCase):
    def test_clean_fractional_opaque_and_one_pixel_art(self):
        rng = np.random.default_rng(813)
        background = rng.uniform(20, 240, (12, 3))
        for alpha in (0., .125, .35, 1.):
            color = alpha * np.array([0., 89., 255.])
            image = color + (1-alpha) * background
            fit = fit_trajectory_pixel(image, background, np.zeros((36, 36)))
            self.assertAlmostEqual(fit.alpha, alpha, places=11)
            np.testing.assert_allclose(fit.premultiplied, color, atol=1e-9)
            self.assertLess(fit.source_cost, 1e-17)
            self.assertLess(fit.optimality_gap, 1e-7)

    def test_full_metric_matches_independent_scipy_constrained_fit(self):
        rng = np.random.default_rng(1941)
        for _ in range(8):
            n = 8
            background = rng.uniform(30, 230, (n, 3))
            image = rng.uniform(-30, 285, (n, 3))
            matrix = rng.normal(size=(3*n, 3*n))
            covariance = matrix @ matrix.T + np.eye(3*n)
            fit = fit_trajectory_pixel(image, background, covariance)
            precision = np.linalg.inv(covariance + .25**2 * np.eye(3*n))
            design = np.column_stack((-background.ravel(), 255*np.tile(np.eye(3), (n, 1))))
            target = (image-background).ravel()
            scale = 10000.
            def fun(x):
                residual = design @ x-target
                return float(residual @ precision @ residual)/scale
            def jac(x):
                return 2*design.T @ precision @ (design @ x-target)/scale
            constraint = np.column_stack((np.ones(3), -np.eye(3)))
            result = minimize(fun, [.5, .25, .25, .25], jac=jac, method='SLSQP',
                bounds=[(0, 1)]*4, constraints={'type': 'ineq', 'fun': lambda x: constraint @ x,
                    'jac': lambda x: constraint}, options={'ftol': 1e-12, 'maxiter': 1000})
            self.assertTrue(result.success, result.message)
            self.assertAlmostEqual(fit.source_cost, result.fun*scale, delta=1e-5)
            self.assertLess(fit.optimality_gap, 2e-6)
            self.assertLess(fit.opaque_optimality_gap, 2e-6)
            self.assertLessEqual(fit.source_cost, min(fit.transparent_cost, fit.opaque_cost)+1e-7)

    def test_temporal_covariance_can_separate_a_correlated_innovation(self):
        n = 16
        alternating = np.tile([-1., 1.], n//2)
        trend = np.linspace(-1, 1, n)
        trend -= alternating * (alternating @ trend)/(alternating @ alternating)
        background = np.repeat((120 + 8*alternating + 3*trend)[:, None], 3, axis=1)
        image = .35*35 + .65*background + 3*alternating[:, None]
        direction = np.repeat(alternating, 3)
        covariance = 9*np.outer(direction, direction)
        full = fit_trajectory_pixel(image, background, covariance)
        marginal = fit_trajectory_pixel(image, background, np.diag(np.diag(covariance)))
        self.assertLess(abs(full.alpha-.35), .01*abs(marginal.alpha-.35))
        self.assertGreater(abs(marginal.alpha-.35), .05)

    def test_covariance_alone_does_not_remove_unidentifiable_persistent_mean(self):
        background = np.full((8, 3), 120.)
        image = background + 1.
        fit = fit_trajectory_pixel(image, background, np.ones((24, 24)))
        # Multiple alpha/color pairs explain the same constant RGB exactly.
        # A covariance-aware optimizer is still not an opacity certificate.
        self.assertLess(fit.source_cost, 1e-17)
        self.assertGreater(fit.alpha, 0.)
        self.assertGreater(fit.transparent_cost, fit.source_cost)

    def test_joint_source_permutation_preserves_fit(self):
        rng = np.random.default_rng(915)
        background = rng.uniform(20, 200, (9, 3))
        image = .7*60 + .3*background + rng.normal(size=background.shape)
        matrix = rng.normal(size=(27, 27))
        covariance = matrix @ matrix.T
        permutation = rng.permutation(9)
        coordinates = (3*permutation[:, None]+np.arange(3)).ravel()
        a = fit_trajectory_pixel(image, background, covariance)
        b = fit_trajectory_pixel(image[permutation], background[permutation], covariance[np.ix_(coordinates, coordinates)])
        self.assertAlmostEqual(a.alpha, b.alpha, places=10)
        np.testing.assert_allclose(a.premultiplied, b.premultiplied, atol=1e-8)
        self.assertAlmostEqual(a.source_cost, b.source_cost, places=8)

    def test_declared_mean_is_subtracted_without_clipping(self):
        rng = np.random.default_rng(745)
        background = rng.uniform(30, 150, (8, 3))
        mean = rng.normal(size=(8, 3))*100
        image = .8*np.array([0., 25., 100.]) + .2*background + mean
        fit = fit_trajectory_pixel(image, background, np.eye(24), residual_mean=mean)
        self.assertAlmostEqual(fit.alpha, .8, places=11)
        np.testing.assert_allclose(fit.premultiplied, [0., 20., 80.], atol=1e-9)

    def test_invalid_covariance_geometry_and_floor_rejected(self):
        b = np.full((4, 3), 120.)
        covariance = np.eye(12)
        invalid = [np.eye(3), -covariance, np.full((12, 12), np.nan), np.triu(np.ones((12, 12)))]
        for c in invalid:
            with self.assertRaises(ValueError):
                fit_trajectory_pixel(b, b, c)
        for floor in (0., -1., np.nan, True):
            with self.assertRaises(ValueError):
                fit_trajectory_pixel(b, b, covariance, model_floor_sigma=floor)
        with self.assertRaises(ValueError):
            fit_trajectory_pixel(b, b, covariance, maximum_sources=2)
        with self.assertRaises(ValueError):
            fit_trajectory_pixel(b, b, covariance, residual_mean=np.zeros((4, 1)))
        with self.assertRaises(ValueError):
            fit_trajectory_pixel(b, b+200, covariance)


if __name__ == '__main__':
    unittest.main()
