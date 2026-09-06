"""Source-affinity coverage controls, including retained camouflage failures."""
from dataclasses import replace
import json
import unittest

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from cadence.shared_coverage_drawing import (
    SharedCoverageConfig, _profile_context, build_shared_coverage_problem,
    collect_shared_coverage_statistics, coverage_objective, fit_shared_coverage_drawing, profile_colors)
from eval.test_occupancy_graph import calibration


def sources(alpha, color, *, weak_columns=(), covariance=None):
    alpha, color = np.asarray(alpha, float), np.asarray(color, float)
    h, w = alpha.shape
    y, x = np.indices((h, w))
    stream = []
    for index, t in enumerate(np.linspace(-1, 1, 12)):
        background = np.empty((h, w, 3))
        background[:] = np.array([110, 135, 100])+t*np.array([45, -30, 35])
        background += np.stack((x, y, x-y), axis=-1)*np.sin(index*.8)
        for column in weak_columns:
            background[:, column] = 120+.05*t
        image = alpha[..., None]*color+(1-alpha[..., None])*background
        stream.append(CompositeObservation(index, 'drawing-a', index/24, image, background,
            np.eye(3), np.ones((h, w), bool)))
    noise = calibration(np.eye(3) if covariance is None else covariance, range(len(stream)))
    baseline = fit_covariance_integer_drawing(iter(stream), alpha.shape, noise_calibration=noise,
        config=InverseConfig(local_information_ratio=1e-12), outside_known=True)
    return stream, baseline, noise


class SharedCoverageDrawingTests(unittest.TestCase):
    def test_profile_matches_independent_spd_box_solve_and_moving_upper_bound_gradient(self):
        rng = np.random.default_rng(527)
        q = rng.normal(size=(3, 3))
        w = q.T@q+.5*np.eye(3)
        size = 20
        stats = dict(count=np.full(size, 5), mean_b=rng.uniform(0, 1, (size, 3)),
            mean_d=rng.uniform(-1, 1, (size, 3)), variance_b=np.zeros(size),
            variance_d=np.ones(size), covariance=np.zeros(size), precision=w)
        context = _profile_context(stats)
        alpha = rng.uniform(.05, .95, size)
        p, cost, gradient = profile_colors(alpha, context)
        for index in range(size):
            target = context['d'][index]+alpha[index]*context['b'][index]
            oracle = minimize(lambda v: (v-target)@w@(v-target), np.clip(target, 0, alpha[index]),
                jac=lambda v: 2*w@(v-target), bounds=[(0, alpha[index])]*3, method='L-BFGS-B',
                options=dict(ftol=1e-15, gtol=1e-10))
            self.assertAlmostEqual((p[index]-target)@w@(p[index]-target), oracle.fun, places=8)
        delta = 1e-6
        numeric = (profile_colors(alpha+delta, context)[1]-profile_colors(alpha-delta, context)[1])/(2*delta)
        np.testing.assert_allclose(gradient, numeric, atol=1e-7, rtol=1e-6)

    def test_centered_affinity_keeps_gray_and_colored_opaque_ink_independent(self):
        alpha = np.ones((2, 4))
        color = np.full((2, 4, 3), 80.)
        color[:, 2] = [5, 20, 30]
        obs, baseline, noise = sources(alpha, color)
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        np.testing.assert_allclose(result.drawing.alpha, 1, atol=1e-5)
        np.testing.assert_allclose(result.drawing.premultiplied, color, atol=1e-3)
        self.assertGreater(float(result.diagnostics['horizontal_weight'][:, 1].min()), 0)
        self.assertLess(float(result.diagnostics['horizontal_centered_sse'].max()), 1e-6)
        self.assertFalse(result.report['colors_coupled'])
        self.assertTrue(result.report['solver']['converged'])

    def test_equal_fractional_alpha_is_not_snapped_and_different_colors_remain(self):
        alpha = np.full((2, 3), .4)
        color = np.full((2, 3, 3), [35, 170, 80.])
        color[:, 1] = [8, 15, 30]
        obs, baseline, noise = sources(alpha, color)
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        np.testing.assert_allclose(result.drawing.alpha, .4, atol=1e-4)
        np.testing.assert_allclose(result.drawing.premultiplied, alpha[..., None]*color, atol=.01)

    def test_strong_thin_on_off_and_partial_boundary_retain_source_constraints(self):
        alpha = np.zeros((5, 6))
        alpha[1:4, 2] = 1
        alpha[1:4, 1] = .35
        alpha[0, 5] = 1
        color = np.full((5, 6, 3), [8, 20, 35.])
        obs, baseline, noise = sources(alpha, color)
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        np.testing.assert_allclose(result.drawing.alpha, alpha, atol=.015)
        self.assertTrue(result.report['all_emitted_source_cost_caps_passed'])
        self.assertTrue(np.all(result.diagnostics['emitted_source_cost'] <= result.diagnostics['cost_ceiling']))
        self.assertEqual(result.drawing.report['solver'], baseline.report['solver'])
        np.testing.assert_array_equal(result.drawing.supported, baseline.supported)

    def test_weak_partial_recipient_can_still_be_erased_by_coverage_prior(self):
        alpha = np.array([[1., .35]])
        color = np.array([[[80., 80., 80.], [130., 130., 130.]]])
        obs, baseline, noise = sources(alpha, color, weak_columns=(1,))
        self.assertTrue(baseline.supported.all())
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        self.assertGreater(float(result.drawing.alpha[0, 1]), .95)
        self.assertTrue(result.report['all_emitted_source_cost_caps_passed'])
        query = np.array([20., 160., 220.])
        rendered = result.drawing.premultiplied[0, 1]+(1-result.drawing.alpha[0, 1])*query
        truth = .35*color[0, 1]+.65*query
        self.assertGreater(float(np.abs(rendered-truth).max()), 60)
        self.assertLess(float(result.diagnostics['horizontal_difference_information'][0, 0]), .1)

    def test_camouflaged_redraw_and_transparency_have_identical_source_inputs(self):
        obs, baseline, noise = sources(np.zeros((1, 2)), np.zeros((1, 2, 3)), weak_columns=(1,))
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        # The same second-pixel RGB is also opaque gray120 plus the allowed
        # shared-channel perturbation .05*t. Source-only inference cannot tell.
        query = np.array([20., 160., 220.])
        candidate = result.drawing.premultiplied[0, 1]+(1-result.drawing.alpha[0, 1])*query
        np.testing.assert_allclose(candidate, query, atol=.01)
        self.assertGreater(float(np.abs(candidate-120).max()), 99)
        self.assertTrue(result.report['all_emitted_source_cost_caps_passed'])
        wrong = [replace(o, drawing_id='redraw-b') for o in obs]
        with self.assertRaises(ValueError):
            fit_shared_coverage_drawing(lambda: iter(wrong), baseline, noise)

    def test_objective_gradient_and_cap_intervals_match_original_equations(self):
        obs, baseline, noise = sources(np.array([[.2, .7], [.6, .4]]), np.full((2, 2, 3), 90.))
        stats = collect_shared_coverage_statistics(lambda: iter(obs), baseline, noise)
        problem = build_shared_coverage_problem(stats, baseline)
        trial = (problem['lower']+problem['upper'])/2
        value, gradient = coverage_objective(trial, problem)
        colors = profile_colors(trial, problem['context'])[0].reshape(2, 2, 3)*255
        direct = 0.
        for source in obs:
            residual = colors-trial.reshape(2, 2, 1)*source.background-(source.image-source.background)
            direct += np.einsum('ni,ij,nj->', residual.reshape(-1, 3), stats['precision'], residual.reshape(-1, 3))
        field = trial.reshape(2, 2)
        direct += np.sum(problem['weights'][0]*(field[:, :-1]-field[:, 1:])**2)
        direct += np.sum(problem['weights'][1]*(field[:-1]-field[1:])**2)
        self.assertAlmostEqual(value, direct, places=5)
        for index in range(4):
            delta = np.zeros(4)
            delta[index] = 1e-6
            numeric = (coverage_objective(trial+delta, problem)[0]-coverage_objective(trial-delta, problem)[0])/2e-6
            self.assertAlmostEqual(gradient[index], numeric, places=4)
        for bound in ('lower', 'upper'):
            cost = profile_colors(problem[bound], problem['context'])[1]*255**2
            self.assertTrue(np.all(cost <= problem['cost_ceiling']+1e-8))

    def test_small_joint_solution_matches_independent_physical_quadratic_program(self):
        obs, baseline, noise = sources(np.array([[1., .35, 1.]]),
            np.array([[[80., 80., 80.], [130., 130., 130.], [15., 40., 25.]]]), weak_columns=(1,))
        stats = collect_shared_coverage_statistics(lambda: iter(obs), baseline, noise)
        problem = build_shared_coverage_problem(stats, baseline)
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        w = stats['precision']
        b = np.stack([o.background.reshape(-1, 3).astype(float)/255 for o in obs])
        d = np.stack([(o.image.astype(float)-o.background).reshape(-1, 3)/255 for o in obs])
        def objective(vector):
            blocks = vector.reshape(3, 4)
            p, a = blocks[:, :3], blocks[:, 3]
            residual = p[None]-a[None, :, None]*b-d
            value = np.einsum('tni,ij,tnj->', residual, w, residual)
            value += np.sum(problem['weights'][0].ravel()*np.diff(a)**2)/255**2
            return value
        def derivative(vector):
            blocks = vector.reshape(3, 4)
            p, a = blocks[:, :3], blocks[:, 3]
            weighted = (p[None]-a[None, :, None]*b-d)@w
            gradient = np.column_stack((2*weighted.sum(axis=0), -2*np.sum(weighted*b, axis=(0, 2))))
            edge = 2*problem['weights'][0].ravel()*(a[:-1]-a[1:])/255**2
            gradient[:-1, 3] += edge
            gradient[1:, 3] -= edge
            return gradient.ravel()
        inequality = np.zeros((9, 12))
        for pixel in range(3):
            for channel in range(3):
                inequality[3*pixel+channel, 4*pixel+channel] = 1
                inequality[3*pixel+channel, 4*pixel+3] = -1
        alpha = problem['initial']
        p = profile_colors(alpha, problem['context'])[0]
        start = np.column_stack((p, alpha)).ravel()
        bounds = []
        for index in range(3):
            bounds.extend([(0, 1)]*3+[(problem['lower'][index], problem['upper'][index])])
        oracle = minimize(objective, start, jac=derivative, method='SLSQP', bounds=bounds,
            constraints=[LinearConstraint(inequality, -np.inf, 0)],
            options=dict(ftol=1e-13, maxiter=1000))
        self.assertTrue(oracle.success, oracle.message)
        self.assertAlmostEqual(result.report['solver']['final_float64_energy']/255**2, oracle.fun, places=10)

    def test_missing_joint_views_unknown_and_source_replay_contract(self):
        obs, _, noise = sources(np.full((1, 3), .5), np.full((1, 3, 3), 90.))
        obs = [replace(o, unoccluded=np.array([[o.source_id < 6, o.source_id >= 6, False]])) for o in obs]
        baseline = fit_covariance_integer_drawing(iter(obs), (1, 3), noise_calibration=noise)
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        self.assertIs(result.drawing, baseline)
        self.assertEqual(float(result.diagnostics['horizontal_weight'].max()), 0)
        self.assertEqual(result.drawing.alpha[0, 2], baseline.alpha[0, 2])
        np.testing.assert_array_equal(result.drawing.premultiplied[0, 2], baseline.premultiplied[0, 2])
        for stream in (obs[:-1], list(reversed(obs)), obs[:1]+obs[:-1]):
            with self.assertRaises(ValueError):
                fit_shared_coverage_drawing(lambda: iter(stream), baseline, noise)
        with self.assertRaises(ValueError):
            fit_shared_coverage_drawing(lambda: iter(obs), baseline, replace(noise, diagnostics={}))

    def test_zero_covariance_is_byte_exact_baseline_and_valid_configs_serialize(self):
        obs, baseline, noise = sources(np.full((1, 2), .4), np.full((1, 2, 3), 90.), covariance=np.zeros((3, 3)))
        settings = SharedCoverageConfig(minimum_joint_views=np.int64(3), allowance_factor=np.float32(.25))
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise, settings)
        self.assertIs(result.drawing, baseline)
        self.assertEqual(result.diagnostics, {})
        json.dumps(result.report, allow_nan=False)
        for value in (0, -1, float('nan'), True):
            with self.assertRaises(ValueError):
                SharedCoverageConfig(allowance_factor=value)
        with self.assertRaises(ValueError):
            fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise, SharedCoverageConfig(maximum_pixels=1))

    def test_all_unknown_has_no_optimizer_and_no_support_promotion(self):
        obs, _, noise = sources(np.full((1, 2), .4), np.full((1, 2, 3), 90.))
        obs = [replace(o, image=np.full((1, 2, 3), 90.), background=np.full((1, 2, 3), 120.)) for o in obs]
        baseline = fit_covariance_integer_drawing(iter(obs), (1, 2), noise_calibration=noise)
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        self.assertIs(result.drawing, baseline)
        self.assertFalse(result.report['active'])

    def test_emitted_new_colors_obey_their_stored_alpha_physical_bound(self):
        alpha = np.full((2, 3), .317)
        obs, baseline, noise = sources(alpha, np.full((2, 3, 3), [255., 0., 255.]))
        result = fit_shared_coverage_drawing(lambda: iter(obs), baseline, noise)
        self.assertTrue(np.all(result.drawing.premultiplied.astype(float) >= 0))
        self.assertTrue(np.all(result.drawing.premultiplied.astype(float) <= 255*result.drawing.alpha.astype(float)[..., None]))


if __name__ == '__main__':
    unittest.main()
