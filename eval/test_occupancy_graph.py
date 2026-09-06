"""Independent energy and failure controls for a supplied-geometry shape prior."""
from dataclasses import replace
from itertools import product
import json
import unittest

import numpy as np
from scipy.optimize import minimize

from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.inverse_drawing import CompositeObservation
from cadence.noise_calibration import NoiseCalibration
from cadence.occupancy_graph import (OccupancyConfig, _opaque_colors, build_occupancy_costs,
    collect_occupancy_statistics, fit_occupancy_drawing, solve_occupancy_costs)


def calibration(covariance, ids):
    covariance = np.asarray(covariance, float)
    return NoiseCalibration(covariance, np.sqrt(np.diag(covariance)),
        float(np.sqrt(np.trace(covariance)/3)), True, 'analytic_training_control', {}, {},
        {'source_ids': list(ids), 'scope': 'declared analytic nuisance control; no oracle selection'})


def observations(alpha, color, *, covariance=None, partial_visibility=False, grain=False):
    alpha, color = np.asarray(alpha, float), np.asarray(color, float)
    h, w = alpha.shape
    y, x = np.indices((h, w))
    result = []
    for source_id in range(8):
        bg = np.empty((h, w, 3))
        bg[:] = [45+18*source_id, 180-15*source_id, 70+13*source_id]
        bg += np.stack((x, y, x+y), axis=-1)
        rgb = alpha[..., None]*color+(1-alpha[..., None])*bg
        if grain:
            rgb += ((source_id % 3)-1)*.3
        visible = np.ones((h, w), bool)
        if partial_visibility:
            visible[0, 0] = False
        result.append(CompositeObservation(source_id, 'a', source_id/24, rgb.astype(np.float32),
            bg.astype(np.float32), np.eye(3), visible))
    return result


def fitted(obs, covariance=None):
    calibration_result = calibration(np.eye(3) if covariance is None else covariance,
                                     [o.source_id for o in obs])
    baseline = fit_covariance_integer_drawing(iter(obs), obs[0].image.shape[:2],
        noise_calibration=calibration_result, outside_known=True)
    return baseline, calibration_result


class OccupancyGraphTests(unittest.TestCase):
    def test_exact_binary_energy_matches_exhaustive_tiny_graphs(self):
        rng = np.random.default_rng(307)
        for _ in range(30):
            unary = rng.uniform(0, 4, (2, 3, 2))
            allowed = rng.random((2, 3, 2)) > .25
            allowed[..., 0] |= ~allowed.any(axis=-1)
            active = np.ones((2, 3), bool)
            weights = [rng.uniform(0, 2, (2, 2)), rng.uniform(0, 2, (1, 3))]
            labels, report = solve_occupancy_costs(dict(unary=unary, admissible=allowed,
                active=active, weights=weights))
            values = []
            for trial in product((0, 1), repeat=6):
                trial = np.asarray(trial).reshape(2, 3)
                if not allowed.reshape(-1, 2)[np.arange(6), trial.ravel()].all():
                    continue
                data = unary.reshape(-1, 2)[np.arange(6), trial.ravel()].sum()
                pair = (weights[0]*(trial[:, :-1] != trial[:, 1:])).sum()
                pair += (weights[1]*(trial[:-1] != trial[1:])).sum()
                values.append(data+pair)
            self.assertAlmostEqual(report['total_energy'], min(values), places=10)
            self.assertAlmostEqual(report['flow'], min(values), places=10)

    def test_joint_cut_suppresses_an_isolated_weak_endpoint_not_by_erosion(self):
        unary = np.zeros((3, 3, 2))
        unary[..., 1] = 2
        unary[1, 1] = [.3, 0]
        weights = [np.full((3, 2), .2), np.full((2, 3), .2)]
        costs = dict(unary=unary, admissible=np.ones((3, 3, 2), bool),
                     active=np.ones((3, 3), bool), weights=weights)
        labels, _ = solve_occupancy_costs(costs)
        self.assertFalse(labels.any())
        costs['unary'][1, 1, 0] = 2
        labels, _ = solve_occupancy_costs(costs)
        self.assertEqual(labels[1, 1], 1)

    def test_opaque_profile_matches_independent_bounded_gls_oracle(self):
        rng = np.random.default_rng(35)
        a = rng.normal(size=(3, 3))
        precision = a.T@a+.5*np.eye(3)
        mean = rng.uniform(-.5, 1.5, (35, 3))
        actual = _opaque_colors(mean, precision)
        for value, answer in zip(mean, actual):
            oracle = minimize(lambda f: (f-value)@precision@(f-value), np.clip(value, 0, 1),
                jac=lambda f: 2*precision@(f-value), bounds=[(0, 1)]*3, method='L-BFGS-B',
                options={'ftol': 1e-15, 'gtol': 1e-11})
            self.assertAlmostEqual((answer-value)@precision@(answer-value), oracle.fun, places=9)

    def test_strong_partial_edges_and_disconnected_one_pixel_ink_survive(self):
        alpha = np.zeros((8, 9))
        alpha[2:7, 4] = 1
        alpha[1, 7] = 1
        alpha[2:7, 3] = .4
        color = np.full((*alpha.shape, 3), [12, 20, 30])
        obs = observations(alpha, color, partial_visibility=True, grain=True)
        baseline, noise = fitted(obs, np.ones((3, 3)))
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, noise)
        np.testing.assert_array_equal(result.state[2:7, 4], 1)
        self.assertEqual(result.state[1, 7], 1)
        np.testing.assert_array_equal(result.state[2:7, 3], 2)
        np.testing.assert_array_equal(result.drawing.alpha[2:7, 3], baseline.alpha[2:7, 3])
        self.assertEqual(result.state[0, 0], -1)
        np.testing.assert_array_equal(result.drawing.supported, baseline.supported)
        np.testing.assert_array_equal(result.drawing.observation_count, baseline.observation_count)
        np.testing.assert_array_equal(result.drawing.information_ratio, baseline.information_ratio)
        self.assertEqual(result.drawing.report['solver'], baseline.report['solver'])
        json.dumps(result.report, allow_nan=False)

    def test_unaries_and_boundary_profiles_equal_original_source_equations(self):
        alpha = np.full((3, 4), .5)
        alpha[:, :2] = 1
        color = np.full((3, 4, 3), [20, 40, 80])
        obs = observations(alpha, color, grain=True)
        baseline, noise = fitted(obs, np.ones((3, 3)))
        stats = collect_occupancy_statistics(lambda: iter(obs), baseline, noise)
        costs = build_occupancy_costs(stats, baseline)
        w = stats['precision']
        for y, x in ((0, 0), (1, 2)):
            for state in (0, 1):
                p = np.zeros(3) if state == 0 else costs['opaque_colors'][y, x]
                residual = np.array([p-state*o.background[y, x].astype(float)
                    -(o.image[y, x].astype(float)-o.background[y, x].astype(float)) for o in obs])
                expected = np.einsum('ni,ij,nj->', residual, w, residual)
                self.assertAlmostEqual(costs['endpoint_sse'][y, x, state], expected, places=5)
        for y, x in ((0, 0), (1, 1), (2, 2)):
            db = np.array([o.background[y, x].astype(float)-o.background[y, x+1] for o in obs])
            di = np.array([o.image[y, x].astype(float)-o.image[y, x+1] for o in obs])
            objective = lambda a: np.einsum('ni,ij,nj->', di-(1-a)*db, w, di-(1-a)*db)
            oracle = minimize(lambda a: objective(a[0]), [.5], bounds=[(0, 1)], method='L-BFGS-B')
            self.assertAlmostEqual(costs['pair_profile_sse'][0][y, x], oracle.fun, places=6)

    def test_missing_joint_visibility_does_not_create_a_smoothness_edge(self):
        obs = observations(np.zeros((1, 2)), np.zeros((1, 2, 3)))
        obs = [replace(o, unoccluded=np.array([[o.source_id < 4, o.source_id >= 4]])) for o in obs]
        baseline, noise = fitted(obs)
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, noise)
        self.assertTrue(baseline.supported.all())
        self.assertEqual(result.diagnostics['horizontal_joint_views'][0, 0], 0)
        self.assertEqual(result.diagnostics['horizontal_weight'][0, 0], 0)

    def test_integer_registration_ignores_unrelated_screen_pixels(self):
        obs = observations(np.zeros((3, 4)), np.zeros((3, 4, 3)), grain=True)
        baseline, noise = fitted(obs)
        original = fit_occupancy_drawing(lambda: iter(obs), baseline, noise)
        padded = []
        for o in obs:
            dx, dy = 1+o.source_id % 2, 2
            rgb, bg = np.full((7, 8, 3), 250., np.float32), np.full((7, 8, 3), 7., np.float32)
            rgb[dy:dy+3, dx:dx+4], bg[dy:dy+3, dx:dx+4] = o.image, o.background
            matrix = np.eye(3)
            matrix[:2, 2] = dx, dy
            padded.append(replace(o, image=rgb, background=bg, local_to_screen=matrix,
                unoccluded=np.ones((7, 8), bool), known_opaque=None, known_transparent=None))
        shifted_baseline = fit_covariance_integer_drawing(iter(padded), (3, 4),
            noise_calibration=noise, outside_known=True)
        shifted = fit_occupancy_drawing(lambda: iter(padded), shifted_baseline, noise)
        np.testing.assert_array_equal(original.state, shifted.state)
        for key in original.diagnostics:
            np.testing.assert_array_equal(original.diagnostics[key], shifted.diagnostics[key])
        self.assertNotEqual(original.report['sources'][0]['sha256'], shifted.report['sources'][0]['sha256'])

    def test_zero_noise_returns_exact_original_object_after_stream_checks(self):
        obs = observations(np.full((2, 3), .35), np.full((2, 3, 3), 80.))
        baseline, noise = fitted(obs, np.zeros((3, 3)))
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, noise)
        self.assertIs(result.drawing, baseline)
        self.assertFalse(result.report['active'])
        self.assertEqual(result.diagnostics, {})

    def test_source_stream_ids_visibility_calibration_and_masks_are_checked(self):
        obs = observations(np.zeros((2, 3)), np.zeros((2, 3, 3)))
        baseline, noise = fitted(obs)
        for wrong in (obs[:-1], list(reversed(obs)), [obs[0]]+obs[:-1]):
            with self.assertRaises(ValueError):
                fit_occupancy_drawing(lambda: iter(wrong), baseline, noise)
        wrong = [replace(obs[0], unoccluded=np.zeros((2, 3), bool))]+obs[1:]
        with self.assertRaisesRegex(ValueError, 'counts'):
            fit_occupancy_drawing(lambda: iter(wrong), baseline, noise)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            fit_occupancy_drawing(lambda: iter(obs), baseline, replace(noise, diagnostics={}))
        wrong = [replace(obs[0], known_opaque=np.ones((2, 3), bool))]+obs[1:]
        with self.assertRaisesRegex(ValueError, 'opacity seeds'):
            fit_occupancy_drawing(lambda: iter(wrong), baseline, noise)

    def test_camouflaged_opaque_redraw_can_be_erased_despite_valid_source_costs(self):
        # The exact same frozen input has two explanations: a transparent pixel
        # with zero noise, or an opaque grey pixel with shared residual t. No
        # source-only occupancy rule can distinguish their novel-context color.
        obs = []
        for index, t in enumerate(np.linspace(-.3, .3, 8)):
            bg = np.full((3, 3, 3), 120+t, np.float32)
            obs.append(CompositeObservation(index, 'redraw-b', index/24, bg, bg, np.eye(3), np.ones((3, 3), bool)))
        baseline, noise = fitted(obs, np.ones((3, 3)))
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, noise)
        self.assertTrue(baseline.supported.all())
        self.assertTrue((result.state == 0).all())
        new_background = np.array([20., 160., 220.])
        prediction = result.drawing.premultiplied[1, 1]+(1-result.drawing.alpha[1, 1])*new_background
        self.assertEqual(float(np.abs(prediction-new_background).max()), 0.)
        self.assertEqual(float(np.abs(prediction-120).max()), 100.)

    def test_strong_one_pixel_redraw_on_off_is_not_borrowed_across_identity(self):
        alpha = np.zeros((3, 4))
        alpha[1, 2] = 1
        on = observations(alpha, np.full((3, 4, 3), 15.))
        off = [replace(o, drawing_id='b') for o in observations(np.zeros_like(alpha),
                                                               np.full((3, 4, 3), 15.))]
        a, noise_a = fitted(on)
        b, noise_b = fitted(off)
        self.assertEqual(fit_occupancy_drawing(lambda: iter(on), a, noise_a).state[1, 2], 1)
        self.assertEqual(fit_occupancy_drawing(lambda: iter(off), b, noise_b).state[1, 2], 0)
        with self.assertRaisesRegex(ValueError, 'drawing/source-ID'):
            fit_occupancy_drawing(lambda: iter(on[:4]+off[4:]), a, noise_a)

    def test_unknown_nodes_and_invalid_cost_arrays_cannot_be_silently_connected(self):
        costs = dict(unary=np.zeros((1, 2, 2)), admissible=np.array([[[True, True], [False, False]]]),
            active=np.array([[True, False]]), weights=[np.ones((1, 1)), np.zeros((0, 2))])
        with self.assertRaisesRegex(ValueError, 'unknown'):
            solve_occupancy_costs(costs)
        costs['weights'][0][:] = 0
        labels, _ = solve_occupancy_costs(costs)
        self.assertEqual(labels[0, 1], 2)


if __name__ == '__main__':
    unittest.main()
