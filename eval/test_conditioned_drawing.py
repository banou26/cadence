"""Source-equation, coverage and physical-bound controls for nuisance refitting."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import minimize

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.occupancy_graph import fit_occupancy_drawing
from eval.test_occupancy_graph import calibration, fitted, observations


def packets(obs, baseline, means=None, energies=None):
    w = np.asarray(baseline.report['covariance_metric']['precision'])
    return [SimpleNamespace(original=o,
        mean=np.zeros_like(o.image) if means is None else means[i],
        noise_energy=np.ones(o.image.shape[:2]) if energies is None else energies[i], precision=w)
        for i, o in enumerate(obs)]


class ConditionedDrawingTests(unittest.TestCase):
    def test_zero_conditioner_reproduces_fixed_v10_costs_and_cut(self):
        alpha = np.zeros((4, 5))
        alpha[1:3, 2], alpha[1:3, 1] = 1, .4
        obs = observations(alpha, np.full((4, 5, 3), [30, 50, 70]), grain=True)
        baseline, calibration = fitted(obs, np.ones((3, 3)))
        w = np.asarray(baseline.report['covariance_metric']['precision'])
        energy = float(np.trace(w@calibration.bgr_covariance))
        original = fit_occupancy_drawing(lambda: iter(obs), baseline, calibration)
        stream = packets(obs, baseline, energies=[np.full((4, 5), energy)]*len(obs))
        actual = fit_conditioned_drawing(lambda: iter(stream), baseline, calibration)
        np.testing.assert_array_equal(actual.state, original.state)
        np.testing.assert_array_equal(actual.drawing.alpha, original.drawing.alpha)
        np.testing.assert_array_equal(actual.drawing.premultiplied, original.drawing.premultiplied)
        for key in original.diagnostics:
            np.testing.assert_allclose(actual.diagnostics[key], original.diagnostics[key], rtol=2e-13, atol=1e-11)
        for key in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(actual.baseline, key), getattr(baseline, key))
        json.dumps(actual.report, allow_nan=False)

    def test_supplied_nuisance_mean_changes_data_equations_without_source_mutation(self):
        obs = observations(np.full((2, 3), .45), np.full((2, 3, 3), [30, 60, 90]), grain=True)
        baseline, calibration = fitted(obs, np.ones((3, 3)))
        original_images = [o.image.tobytes() for o in obs]
        means = [np.full_like(o.image, ((o.source_id % 3)-1)*.3) for o in obs]
        stream = packets(obs, baseline, means=means)
        result = fit_conditioned_drawing(lambda: iter(stream), baseline, calibration)
        np.testing.assert_allclose(result.baseline.alpha, .45, atol=2e-6)
        np.testing.assert_allclose(result.baseline.premultiplied,
            np.broadcast_to(.45*np.array([30, 60, 90]), (2, 3, 3)), atol=3e-4)
        self.assertEqual(original_images, [o.image.tobytes() for o in obs])
        w = result.stats['precision']
        for y, x in ((0, 0), (1, 2)):
            for endpoint in (0, 1):
                color = np.zeros(3) if endpoint == 0 else np.mean([
                    p.original.image[y, x]-p.mean[y, x] for p in stream], axis=0)
                residuals = np.asarray([color-endpoint*p.original.background[y, x]
                    -(p.original.image[y, x].astype(float)-p.mean[y, x]-p.original.background[y, x]) for p in stream])
                expected = np.einsum('ti,ij,tj->', residuals, w, residuals)
                self.assertAlmostEqual(result.diagnostics['endpoint_sse'][y, x, endpoint], expected, places=5)

    def test_unclipped_negative_corrected_values_match_independent_physical_qp(self):
        obs = observations(np.full((2, 2), .65), np.full((2, 2, 3), [20, 90, 130]))
        baseline, calibration = fitted(obs, np.array([[4., .7, .3], [.7, 2., .2], [.3, .2, 1.]]))
        means = [np.zeros_like(o.image) for o in obs]
        means[0][0, 0, 0] = obs[0].image[0, 0, 0]+5
        stream = packets(obs, baseline, means=means)
        result = fit_conditioned_drawing(lambda: iter(stream), baseline, calibration)
        w = result.stats['precision']
        b = np.asarray([o.background[0, 0] for o in obs], float)/255
        d = np.asarray([p.original.image[0, 0]-p.mean[0, 0]-p.original.background[0, 0] for p in stream], float)/255
        objective = lambda z: np.einsum('ti,ij,tj->', z[:3]-z[3]*b-d, w, z[:3]-z[3]*b-d)
        oracle = minimize(objective, [.1, .2, .3, .7], bounds=[(0, 1)]*4,
            constraints=[{'type': 'ineq', 'fun': lambda z: z[3]-z[:3]}], method='SLSQP',
            options={'ftol': 1e-13, 'maxiter': 200})
        self.assertTrue(oracle.success)
        answer = np.r_[result.baseline.premultiplied[0, 0]/255, result.baseline.alpha[0, 0]]
        self.assertAlmostEqual(objective(answer), oracle.fun, places=10)
        self.assertEqual(result.report['corrected_code_values_outside_range'], 1)
        self.assertFalse(result.report['corrected_images_clipped'])
        self.assertTrue((result.baseline.premultiplied >= 0).all())
        self.assertTrue((result.baseline.premultiplied <= 255*result.baseline.alpha[..., None]+1e-5).all())

    def test_per_texel_and_joint_visibility_noise_budgets_not_global_counts(self):
        obs = observations(np.zeros((2, 3)), np.zeros((2, 3, 3)))
        obs = [replace(o, unoccluded=np.array([[True, o.source_id < 4, o.source_id >= 4],
                                              [True, True, True]])) for o in obs]
        baseline, calibration = fitted(obs)
        energies = [np.full((2, 3), i+1.) for i in range(len(obs))]
        stream = packets(obs, baseline, energies=energies)
        result = fit_conditioned_drawing(lambda: iter(stream), baseline, calibration)
        np.testing.assert_array_equal(result.diagnostics['noise_energy_sum'][0], [36, 10, 26])
        np.testing.assert_array_equal(result.diagnostics['allowance'][0], .25*np.array([36, 10, 26]))
        self.assertEqual(result.diagnostics['horizontal_joint_views'][0, 1], 0)
        self.assertEqual(result.diagnostics['horizontal_noise_energy_sum'][0, 1], 0)
        self.assertEqual(result.diagnostics['horizontal_weight'][0, 1], 0)
        self.assertFalse(result.report['boundary_covariance_measured'])
        self.assertIsNone(result.report['independent_sample_count'])

    def test_zero_prediction_and_zero_conditional_noise_preserve_original_object(self):
        obs = observations(np.full((2, 3), .35), np.full((2, 3, 3), 80.))
        baseline, calibration = fitted(obs, np.zeros((3, 3)))
        stream = packets(obs, baseline, energies=[np.zeros((2, 3))]*len(obs))
        result = fit_conditioned_drawing(lambda: iter(stream), baseline, calibration)
        self.assertIs(result.baseline, baseline)
        self.assertIs(result.drawing, baseline)
        self.assertFalse(result.report['active'])

    def test_unknown_support_not_promoted_and_malformed_packets_refused(self):
        obs = observations(np.full((2, 3), .4), np.full((2, 3, 3), 80.), partial_visibility=True)
        baseline, calibration = fitted(obs)
        stream = packets(obs, baseline)
        result = fit_conditioned_drawing(lambda: iter(stream), baseline, calibration)
        self.assertEqual(result.state[0, 0], -1)
        self.assertFalse(result.drawing.supported[0, 0])
        for stream_bad in (stream[:-1], list(reversed(stream))):
            with self.assertRaises(ValueError):
                fit_conditioned_drawing(lambda: iter(stream_bad), baseline, calibration)
        for bad in (dict(mean=np.zeros((2, 3))), dict(noise_energy=-np.ones((2, 3))),
                    dict(precision=2*np.eye(3))):
            changed = SimpleNamespace(**(vars(stream[0]) | bad))
            with self.assertRaises(ValueError):
                fit_conditioned_drawing(lambda: iter([changed]+stream[1:]), baseline, calibration)

    def test_actual_screen_conditioner_packets_integrate_without_truth_inputs(self):
        from cadence.screen_grain_conditioning import fit_screen_grain
        from eval.test_screen_grain_conditioning import CONFIG, controls
        obs, _ = controls()
        obs = [replace(o, image=o.image+5*o.source_id, background=o.background+5*o.source_id) for o in obs]
        noise = calibration(1.04*np.eye(3), [o.source_id for o in obs])
        baseline = fit_covariance_integer_drawing(iter(obs), (12, 10), noise_calibration=noise, outside_known=True)
        w = np.asarray(baseline.report['covariance_metric']['precision'])
        model = fit_screen_grain(lambda: iter(obs), (12, 10), precision=w,
            original_noise_energy=float(np.trace(w@noise.bgr_covariance)), outside_known=True, config=CONFIG)
        result = fit_conditioned_drawing(lambda: (model.predict(o) for o in obs), baseline, noise)
        self.assertTrue(result.report['packet_precision_bound'])
        self.assertGreater(result.report['maximum_absolute_prediction'], 0)
        self.assertTrue(result.baseline.report['solver']['converged'])
        np.testing.assert_array_equal(result.drawing.observation_count, baseline.observation_count)
        np.testing.assert_array_equal(result.drawing.supported, baseline.supported)


if __name__ == '__main__':
    unittest.main()
