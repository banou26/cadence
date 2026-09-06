"""Independent box-QP, piecewise curvature and color-line integration controls."""
from dataclasses import replace
import itertools
import json
import unittest

import numpy as np
from scipy import sparse

from cadence.profiled_box_newton import BoxNewtonConfig, minimize_profiled_box
from cadence.color_line_integer_drawing import (ColorLineIntegerConfig, _Statistics,
                                                fit_color_line_integer_drawing)
from cadence.integer_drawing import fit_integer_drawing
from eval.test_color_line_integer_drawing import _observations


def _exhaustive_box_qp(matrix, linear):
    best = None
    for state in itertools.product((-1, 0, 1), repeat=len(linear)):
        state = np.array(state)
        free, fixed = state == 0, state != 0
        point = (state == 1).astype(float)
        if free.any():
            point[free] = np.linalg.solve(matrix[np.ix_(free, free)],
                                          -linear[free] - matrix[np.ix_(free, fixed)] @ point[fixed])
        if np.any(point < 0) or np.any(point > 1):
            continue
        value = .5 * point @ matrix @ point + linear @ point
        if best is None or value < best[0]:
            best = float(value), point
    return best


class ProfiledBoxNewtonTests(unittest.TestCase):
    def test_random_box_qps_match_exhaustive_active_sets(self):
        rng = np.random.default_rng(23)
        for _ in range(20):
            factor = rng.normal(size=(4, 4))
            matrix = factor.T @ factor + .05 * np.eye(4)
            linear = rng.normal(size=4) * 3
            expected_value, expected_point = _exhaustive_box_qp(matrix, linear)
            objective = lambda x: (.5 * x @ matrix @ x + linear @ x, matrix @ x + linear)
            result = minimize_profiled_box(objective, lambda x: matrix, np.full(4, .5),
                                            config=BoxNewtonConfig(gradient_tolerance=1e-9))
            self.assertTrue(result.success, result.message)
            self.assertAlmostEqual(result.fun, expected_value, places=10)
            np.testing.assert_allclose(result.x, expected_point, atol=2e-7)
            self.assertLessEqual(result.diagnostics['stationarity_maximum'], 1e-9)
            self.assertEqual(result.diagnostics['hessian_ridge'], 0)

    def test_fixed_variables_and_inward_bound_gradients_are_handled(self):
        target = np.array([.3, .7, 1.4, -.2])
        objective = lambda x: (.5 * np.square(x - target).sum(), x - target)
        result = minimize_profiled_box(objective, lambda x: np.eye(4), [0, 1, .4, .4],
                                        lower=[0, 0, .4, 0], upper=[1, 1, .4, 1])
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.x, [.3, .7, .4, 0], atol=1e-12)

    def test_piecewise_quadratic_changes_curvature_without_changing_objective(self):
        def objective(x):
            excess = np.maximum(x - .35, 0)
            return .5 * np.square(x - .8).sum() + 20 * np.square(excess).sum(), x - .8 + 40 * excess

        hessian = lambda x: sparse.diags(1. + 40 * (x > .35))
        result = minimize_profiled_box(objective, hessian, [.1, .9])
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.x, (14.8 / 41) * np.ones(2), atol=1e-8)
        values = [item['objective'] for item in result.diagnostics['history']]
        self.assertTrue(np.all(np.diff(values) <= 1e-12))

    def test_singular_zero_curvature_uses_descent_without_ridge(self):
        objective = lambda x: (float(np.sum(x)), np.ones_like(x))
        with np.errstate(divide='ignore', invalid='ignore'):
            result = minimize_profiled_box(objective, lambda x: sparse.csr_matrix((2, 2)), [.7, .3],
                                            config=BoxNewtonConfig(cg_maximum_iterations=3))
        self.assertTrue(result.success)
        np.testing.assert_array_equal(result.x, [0, 0])
        self.assertGreaterEqual(result.diagnostics['fallback_steps'], 1)
        self.assertEqual(result.diagnostics['objective_regularization_added'], 0)

    def test_initial_convergence_zero_iteration_cap_and_honest_stall(self):
        objective = lambda x: (float(.5 * x @ x), x.copy())
        initial = minimize_profiled_box(objective, lambda x: self.fail('Hessian not needed'), [0., 0.])
        self.assertTrue(initial.success)
        self.assertEqual(initial.nit, 0)
        capped = minimize_profiled_box(objective, lambda x: np.eye(2), [.5, .5],
                                        config=BoxNewtonConfig(maximum_iterations=0))
        self.assertFalse(capped.success)
        self.assertEqual(capped.status, 1)
        inconsistent = lambda x: (0. if x[0] == .5 else 1., np.ones(1))
        stalled = minimize_profiled_box(inconsistent, lambda x: np.eye(1), [.5],
                                         config=BoxNewtonConfig(maximum_backtracks=3))
        self.assertFalse(stalled.success)
        self.assertEqual(stalled.status, 2)

    def test_profiled_hessian_matches_gradient_finite_differences(self):
        stats = _Statistics((7, 9))
        for obs in _observations():
            stats.add(obs)
        alpha = np.random.default_rng(3).uniform(.05, .95, 63)
        curvature = stats.hessian_diagonal(alpha, 1.)
        for index in (0, 8, 19, 31, 48, 62):
            plus, minus = alpha.copy(), alpha.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            actual = (stats.profiled(plus, 1.)[2][index] - stats.profiled(minus, 1.)[2][index]) / 2e-6
            self.assertAlmostEqual(curvature[index], actual, places=8)

    def test_color_line_newton_has_same_fixed_objective_and_preserves_support(self):
        observations = _observations()
        settings = ColorLineIntegerConfig(strength_override=.02, maximum_iterations=500)
        lbfgs = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=.8, color_line_config=settings)
        newton = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=.8,
                                               color_line_config=replace(settings, optimizer='newton'))
        self.assertTrue(newton.report['solver']['converged'], newton.report['solver']['message'])
        self.assertIsNone(newton.report['solver']['scipy_success'])
        self.assertEqual(lbfgs.report['solver']['objective_initial'], newton.report['solver']['objective_initial'])
        self.assertAlmostEqual(lbfgs.report['solver']['objective_final'], newton.report['solver']['objective_final'], places=10)
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(lbfgs, name), getattr(newton, name))
        self.assertEqual(lbfgs.report['global_observability'], newton.report['global_observability'])
        self.assertEqual(newton.report['solver']['newton']['hessian_ridge'], 0)
        json.dumps(newton.report, allow_nan=False)

    def test_zero_prior_newton_keeps_original_baseline_certificate(self):
        observations = _observations()
        baseline = fit_integer_drawing(observations, (7, 9))
        newton = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=0.,
                                               color_line_config=ColorLineIntegerConfig(optimizer='newton'))
        for name in ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'):
            self.assertEqual(getattr(baseline, name).tobytes(), getattr(newton, name).tobytes())
        self.assertEqual(baseline.report['solver'], newton.report['solver'])

    def test_invalid_contracts_are_rejected(self):
        objective = lambda x: (float(x @ x), 2 * x)
        for initial, lower, upper in (([np.nan], 0, 1), ([.5], 1, 0), ([2.], 0, 1)):
            with self.assertRaises(ValueError):
                minimize_profiled_box(objective, lambda x: np.eye(len(x)), initial, lower=lower, upper=upper)
        with self.assertRaises(ValueError):
            minimize_profiled_box(lambda x: (0., np.zeros(2)), lambda x: np.eye(1), [.5])
        with self.assertRaises(ValueError):
            minimize_profiled_box(objective, lambda x: [[1., 2.], [0., 1.]], [.5, .5])
        with self.assertRaises(ValueError):
            ColorLineIntegerConfig(optimizer='unknown')
        for kwargs in ({'maximum_iterations': -1}, {'gradient_tolerance': 0}, {'armijo': 1},
                         {'maximum_backtracks': True}, {'cg_maximum_iterations': 0}):
            with self.assertRaises(ValueError):
                BoxNewtonConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
