"""Independent equations and explicit failure controls for the F-only prior."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from cadence.color_line_integer_drawing import _Statistics
from cadence.foreground_prior_integer_drawing import (
    ForegroundPriorConfig, _color_tv, _foreground_edges, _foreground_objective,
    _profile_opacity, _singular_profiles,
    fit_foreground_prior_integer_drawing)
from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig


def _observations(*, hole=True, labels=False, noise=.2):
    shape = (3, 4)
    yy, xx = np.indices(shape)
    alpha = np.array([[0., .25, .75, 1.], [.4, .6, .8, .2], [.3, .9, .5, 1.]])
    foreground = np.stack((50 + 9 * xx, 165 - 13 * yy, 210 - 8 * xx), axis=2)
    result = []
    for index in range(4):
        background = np.broadcast_to([65 + 24 * index, 180 - 15 * index,
                                      85 + 18 * index], (*shape, 3)).copy()
        image = alpha[..., None] * foreground + (1 - alpha[..., None]) * background
        image += noise * np.random.default_rng(231 + index).normal(size=image.shape)
        visible = np.ones(shape, bool)
        if hole:
            visible[1, 2] = False
        opaque, transparent = np.zeros(shape, bool), np.zeros(shape, bool)
        if labels:
            opaque[0, 3], transparent[0, 0] = True, True
        result.append(CompositeObservation(index, 'a', index / 24, image, background,
            np.eye(3), visible, opaque, transparent))
    return tuple(result)


def _stats(observations, shape):
    result = _Statistics(shape)
    for observation in observations:
        result.add(observation)
    return result


def _samples(observations, shape):
    """Direct source lookup, deliberately independent of sufficient statistics."""
    result = [[] for _ in range(int(np.prod(shape)))]
    for observation in observations:
        dx, dy = observation.local_to_screen[:2, 2].astype(int)
        for y in range(shape[0]):
            for x in range(shape[1]):
                sx, sy = x + dx, y + dy
                if (0 <= sy < observation.image.shape[0] and
                        0 <= sx < observation.image.shape[1] and observation.unoccluded[sy, sx]):
                    result[y * shape[1] + x].append((
                        observation.image[sy, sx].astype(float) / 255,
                        observation.background[sy, sx].astype(float) / 255,
                        bool(observation.known_opaque[sy, sx]),
                        bool(observation.known_transparent[sy, sx])))
    return result


def _pixel_sse(foreground, alpha, samples, weight):
    value = 0.
    for image, background, opaque, transparent in samples:
        residual = alpha * foreground + (1 - alpha) * background - image
        value += float(residual @ residual)
        value += weight ** 2 * (opaque * (alpha - 1) ** 2 + transparent * alpha ** 2)
    return value


def _direct_profile(foreground, observations, shape, weight):
    samples = _samples(observations, shape)
    alpha, loss = np.zeros(len(samples)), 0.
    for index, values in enumerate(samples):
        numerator, denominator = 0., 0.
        for image, background, opaque, transparent in values:
            direction = foreground[index] - background
            numerator += direction @ (image - background) + weight ** 2 * opaque
            denominator += direction @ direction + weight ** 2 * (opaque or transparent)
        alpha[index] = np.clip(numerator / denominator, 0, 1) if denominator else 0
        loss += _pixel_sse(foreground[index], alpha[index], values, weight)
    return alpha, loss


class ForegroundPriorIntegerDrawingTests(unittest.TestCase):
    def test_profile_matches_direct_registered_source_equations_and_labels(self):
        observations = list(_observations(labels=True))
        matrix = np.eye(3)
        matrix[:2, 2] = (-1, 1)
        observations[1] = replace(observations[1], local_to_screen=matrix)
        foreground = np.random.default_rng(25).uniform(.05, .95, (12, 3))
        stats = _stats(observations, (3, 4))
        for weight in (.1, 1., 3.):
            alpha, loss, _, _ = _profile_opacity(foreground, stats, weight)
            expected_alpha, expected_loss = _direct_profile(foreground, observations, (3, 4), weight)
            np.testing.assert_allclose(alpha, expected_alpha, atol=3e-15)
            self.assertAlmostEqual(loss, expected_loss, places=12)

    def test_alpha_matches_independent_scalar_minimization_including_bounds(self):
        image = np.full((2, 3, 3), 191.25)
        background = np.full_like(image, 127.5)
        observation = CompositeObservation(0, 'a', 0., image, background, np.eye(3),
                                             np.ones((2, 3), bool))
        foreground = np.array([[.2] * 3, [.6] * 3, [.9] * 3] * 2)
        alpha, _, _, _ = _profile_opacity(foreground, _stats([observation], (2, 3)), 1.)
        np.testing.assert_allclose(alpha, [0, 1, .625, 0, 1, .625], atol=1e-14)
        for index, samples in enumerate(_samples([observation], (2, 3))):
            objective = lambda a: _pixel_sse(foreground[index], a, samples, 1.)
            interior = minimize_scalar(objective, bounds=(0, 1), method='bounded',
                                       options={'xatol': 1e-13})
            candidates = [0., 1., interior.x]
            expected = min(candidates, key=objective)
            self.assertAlmostEqual(alpha[index], expected, places=7)

    def test_envelope_gradient_matches_finite_differences_with_opacity_labels(self):
        observations = _observations(labels=True)
        stats = _stats(observations, (3, 4))
        foreground = np.random.default_rng(102).uniform(.12, .88, (12, 3))
        _, _, gradient, _ = _profile_opacity(foreground, stats, 1.7)
        for index in np.ndindex(foreground.shape):
            plus, minus = foreground.copy(), foreground.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numeric = (_profile_opacity(plus, stats, 1.7)[1] -
                       _profile_opacity(minus, stats, 1.7)[1]) / 4e-6
            self.assertAlmostEqual(gradient[index], numeric, places=8)

    def test_envelope_gradient_at_strict_zero_and_one_alpha_endpoints(self):
        observation = CompositeObservation(0, 'a', 0., np.full((2, 3, 3), 191.25),
            np.full((2, 3, 3), 127.5), np.eye(3), np.ones((2, 3), bool))
        foreground = np.array([[.2] * 3, [.6] * 3, [.9] * 3] * 2)
        stats = _stats([observation], (2, 3))
        alpha, _, gradient, alpha_gradient = _profile_opacity(foreground, stats, 1.)
        self.assertTrue((alpha == 0).any())
        self.assertTrue((alpha == 1).any())
        self.assertTrue((alpha_gradient[alpha == 0] >= -1e-12).all())
        self.assertTrue((alpha_gradient[alpha == 1] <= 1e-12).all())
        for index in np.ndindex(foreground.shape):
            plus, minus = foreground.copy(), foreground.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numeric = (_profile_opacity(plus, stats, 1.)[1] -
                       _profile_opacity(minus, stats, 1.)[1]) / 4e-6
            self.assertAlmostEqual(gradient[index], numeric, places=8)

    def test_alpha_gradient_matches_independent_unprofiled_derivative(self):
        observations = _observations(labels=True)
        foreground = np.random.default_rng(67).uniform(.1, .9, (12, 3))
        alpha, _, _, gradient = _profile_opacity(foreground, _stats(observations, (3, 4)), .4)
        for index, samples in enumerate(_samples(observations, (3, 4))):
            numeric = (_pixel_sse(foreground[index], alpha[index] + 1e-6, samples, .4) -
                       _pixel_sse(foreground[index], alpha[index] - 1e-6, samples, .4)) / 4e-6
            self.assertAlmostEqual(gradient[index], numeric, places=8)

    def test_vector_tv_matches_direct_energy_and_gradient(self):
        shape = (3, 4)
        observed = np.ones(12, bool)
        observed[6] = False
        edges = _foreground_edges(observed, shape)
        actual_pairs = set(zip(*edges))
        expected_pairs = {(y * 4 + x, ny * 4 + nx)
            for y in range(3) for x in range(4) for ny, nx in ((y + 1, x), (y, x + 1))
            if ny < 3 and nx < 4 and observed[y * 4 + x] and observed[ny * 4 + nx]}
        self.assertEqual(actual_pairs, expected_pairs)
        self.assertEqual(len(edges[0]), len(expected_pairs))
        foreground = np.random.default_rng(77).uniform(0, 1, (12, 3))
        energy, gradient = _color_tv(foreground, edges, .03)
        expected = sum(np.sqrt(np.sum((foreground[a] - foreground[b]) ** 2) + .03 ** 2) - .03
                       for a, b in expected_pairs)
        self.assertAlmostEqual(energy, expected, places=13)
        np.testing.assert_array_equal(gradient[6], 0)
        np.testing.assert_allclose(gradient.sum(axis=0), 0, atol=1e-15)
        for index in np.ndindex(foreground.shape):
            plus, minus = foreground.copy(), foreground.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numeric = (_color_tv(plus, edges, .03)[0] - _color_tv(minus, edges, .03)[0]) / 2e-6
            self.assertAlmostEqual(gradient[index], numeric, places=8)
        poisoned = foreground.copy()
        poisoned[6] = np.nan
        other_energy, other_gradient = _color_tv(poisoned, edges, .03)
        self.assertEqual(energy, other_energy)
        np.testing.assert_array_equal(gradient, other_gradient)

    def test_vector_tv_is_color_rotation_invariant_and_empty_safe(self):
        foreground = np.random.default_rng(78).uniform(0, 1, (6, 3))
        rotation, _ = np.linalg.qr(np.random.default_rng(79).normal(size=(3, 3)))
        edges = _foreground_edges(np.ones(6, bool), (2, 3))
        energy, gradient = _color_tv(foreground, edges, .1)
        rotated_energy, rotated_gradient = _color_tv(foreground @ rotation, edges, .1)
        self.assertAlmostEqual(energy, rotated_energy, places=13)
        np.testing.assert_allclose(rotated_gradient, gradient @ rotation, atol=1e-14)
        empty = _foreground_edges(np.zeros(6, bool), (2, 3))
        energy, gradient = _color_tv(foreground, empty, .1)
        self.assertEqual(energy, 0.)
        np.testing.assert_array_equal(gradient, 0)

    def test_clean_and_zero_strength_preserve_every_baseline_array_and_solver(self):
        observations = _observations()
        baseline = fit_integer_drawing(observations, (3, 4), outside_known=True)
        for sigma, settings in ((0., ForegroundPriorConfig()),
                (1e-9, ForegroundPriorConfig()), (2., ForegroundPriorConfig(prior_factor=0)),
                (2., ForegroundPriorConfig(strength_override=0))):
            with patch('cadence.foreground_prior_integer_drawing.minimize',
                       side_effect=AssertionError('zero prior must not optimize')):
                result = fit_foreground_prior_integer_drawing(iter(observations), (3, 4),
                    noise_sigma=sigma, foreground_config=settings, outside_known=True)
            for name in ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio'):
                self.assertEqual(getattr(result, name).tobytes(), getattr(baseline, name).tobytes())
            self.assertEqual(result.report['solver'], baseline.report['solver'])
            self.assertEqual(result.outside_known, baseline.outside_known)
            self.assertFalse(result.report['foreground_color_prior']['active'])

    def test_active_fit_preserves_support_and_physical_bounds_without_source_mutation(self):
        observations = _observations(labels=True)
        before = [(o.image.tobytes(), o.background.tobytes(), o.unoccluded.tobytes()) for o in observations]
        baseline = fit_integer_drawing(observations, (3, 4))
        result = fit_foreground_prior_integer_drawing(iter(observations), (3, 4), noise_sigma=.2,
            foreground_config=ForegroundPriorConfig(strength_override=.001, maximum_iterations=300))
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))
        self.assertEqual(result.report['global_observability'], baseline.report['global_observability'])
        self.assertEqual(result.report['data_only_solver'], baseline.report['solver'])
        self.assertEqual(before, [(o.image.tobytes(), o.background.tobytes(), o.unoccluded.tobytes())
                                  for o in observations])
        self.assertTrue(np.isfinite(result.alpha).all())
        self.assertTrue((result.alpha >= 0).all() and (result.alpha <= 1).all())
        self.assertTrue((result.premultiplied >= 0).all())
        self.assertTrue((result.premultiplied <= 255 * result.alpha[..., None] + 2e-5).all())
        self.assertEqual(result.alpha[1, 2], 0)
        np.testing.assert_array_equal(result.premultiplied[1, 2], 0)
        self.assertFalse(result.supported[1, 2])
        for array in (result.alpha, result.premultiplied):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        solver, prior = result.report['solver'], result.report['foreground_color_prior']
        self.assertFalse(solver['global_optimum_certified'])
        self.assertEqual(solver['retained_source_images'], 0)
        self.assertLessEqual(solver['objective_final'], solver['objective_initial'] + 1e-12)
        self.assertEqual(len(prior['starts']), 2)
        self.assertEqual(prior['selected_start'], min(range(2), key=lambda i: prior['starts'][i]['final_objective']))
        self.assertEqual(solver['converged'],
            prior['starts'][prior['selected_start']]['converged'] and
            solver['alpha_stationarity_maximum'] <= solver['stationarity_tolerance'])
        json.dumps(result.report, allow_nan=False)

    def test_iteration_cap_does_not_claim_convergence(self):
        result = fit_foreground_prior_integer_drawing(_observations(), (3, 4), noise_sigma=0.,
            foreground_config=ForegroundPriorConfig(strength_override=.1, maximum_iterations=1,
                                                    gradient_tolerance=1e-12))
        self.assertTrue(result.report['foreground_color_prior']['active'])
        self.assertFalse(result.report['solver']['converged'])
        self.assertTrue(all(run['iterations'] <= 1 for run in result.report['foreground_color_prior']['starts']))

    def test_constant_background_color_sharing_retains_exact_alpha_scale_ambiguity(self):
        shape = (2, 3)
        background = np.full((*shape, 3), .25)
        foreground = np.broadcast_to([.5, .625, .75], (*shape, 3)).copy()
        alpha = np.array([[.125, .5, 1.], [.25, .75, .375]])
        image = alpha[..., None] * foreground + (1 - alpha[..., None]) * background
        observation = CompositeObservation(0, 'a', 0., 255 * image, 255 * background,
                                             np.eye(3), np.ones(shape, bool))
        stats, edges = _stats([observation], shape), _foreground_edges(np.ones(6, bool), shape)
        alternate = background + 1.5 * (foreground - background)
        first = _profile_opacity(foreground.reshape(-1, 3), stats, 1.)
        second = _profile_opacity(alternate.reshape(-1, 3), stats, 1.)
        np.testing.assert_allclose(first[0], alpha.ravel(), atol=1e-14)
        np.testing.assert_allclose(second[0], alpha.ravel() / 1.5, atol=1e-14)
        self.assertLess(first[1], 1e-14)
        self.assertLess(second[1], 1e-14)
        self.assertEqual(_color_tv(foreground.reshape(-1, 3), edges, .01)[0], 0.)
        self.assertEqual(_color_tv(alternate.reshape(-1, 3), edges, .01)[0], 0.)
        result = fit_foreground_prior_integer_drawing([observation], shape, noise_sigma=1.,
            foreground_config=ForegroundPriorConfig(strength_override=.01, maximum_iterations=30))
        self.assertFalse(result.supported.any())
        self.assertEqual(result.report['global_observability']['status'], 'rank_deficient')

    def test_unique_one_pixel_color_can_be_penalized_into_wrong_alpha(self):
        # Same-ray colors permit a wrong shared color to fit exactly while
        # eliminating every prior edge cost, even without smoothing alpha.
        shape = (3, 3)
        background = np.full((*shape, 3), .25)
        foreground = np.broadcast_to([.5, .625, .75], (*shape, 3)).copy()
        foreground[1, 1] = [.375, .4375, .5]
        alpha = np.full(shape, .5)
        alpha[1, 1] = 1.
        image = alpha[..., None] * foreground + (1 - alpha[..., None]) * background
        observation = CompositeObservation(0, 'a', 0., image * 255, background * 255,
                                             np.eye(3), np.ones(shape, bool))
        stats = _stats([observation], shape)
        edges = _foreground_edges(np.ones(9, bool), shape)
        wrong_foreground = np.broadcast_to([.5, .625, .75], (*shape, 3)).copy()
        true_alpha, true_loss, _, _ = _profile_opacity(foreground.reshape(-1, 3), stats, 1.)
        wrong_alpha, wrong_loss, _, _ = _profile_opacity(wrong_foreground.reshape(-1, 3), stats, 1.)
        self.assertAlmostEqual(true_alpha[4], 1.)
        self.assertAlmostEqual(wrong_alpha[4], .5)
        self.assertLess(true_loss, 1e-14)
        self.assertLess(wrong_loss, 1e-14)
        true_objective = .5 * true_loss + .01 * _color_tv(foreground.reshape(-1, 3), edges, .01)[0]
        wrong_objective = .5 * wrong_loss + .01 * _color_tv(wrong_foreground.reshape(-1, 3), edges, .01)[0]
        self.assertLess(wrong_objective, true_objective)
        self.assertGreater(np.max(np.abs(foreground[1, 1] -
            wrong_alpha[4] * wrong_foreground[1, 1])), .1)

    def test_one_pixel_bias_can_outweigh_weak_but_full_rank_source_evidence(self):
        shape = (3, 3)
        foreground = np.broadcast_to([.5, .625, .75], (*shape, 3)).copy()
        foreground[1, 1] = [.375, .4375, .5]
        alpha = np.full(shape, .5)
        alpha[1, 1] = 1.
        observations = []
        for index, value in enumerate((.25, .28125, .21875)):
            background = np.full((*shape, 3), value)
            image = alpha[..., None] * foreground + (1 - alpha[..., None]) * background
            observations.append(CompositeObservation(index, 'a', index / 24,
                255 * image, 255 * background, np.eye(3), np.ones(shape, bool)))
        baseline = fit_integer_drawing(observations, shape)
        self.assertTrue(baseline.supported.all())
        self.assertAlmostEqual(float(baseline.alpha[1, 1]), 1., places=5)
        stats = _stats(observations, shape)
        edges = _foreground_edges(np.ones(9, bool), shape)
        wrong_foreground = np.broadcast_to([.5, .625, .75], (*shape, 3)).copy()
        wrong_alpha, wrong_loss, _, _ = _profile_opacity(wrong_foreground.reshape(-1, 3), stats, 1.)
        true_value, _ = _foreground_objective(foreground.reshape(-1, 3), stats, edges, .01, .01, 1.)
        wrong_value, _ = _foreground_objective(wrong_foreground.reshape(-1, 3), stats, edges, .01, .01, 1.)
        self.assertGreater(wrong_loss, 1e-6)
        self.assertGreater(abs(wrong_alpha[4] - 1), .4)
        self.assertLess(wrong_value, true_value)

    def test_zero_curvature_data_profile_uses_nonzero_descent_branch(self):
        # The old alpha-zero branch has zero gradients here despite available
        # descent. The alpha-one branch exposes that direction explicitly.
        shape = (2, 2)
        observation = CompositeObservation(0, 'a', 0., np.full((*shape, 3), 191.25),
            np.full((*shape, 3), 127.5), np.eye(3), np.ones(shape, bool))
        stats = _stats([observation], shape)
        foreground = np.full((4, 3), .5)
        alpha, loss, gradient, alpha_gradient = _profile_opacity(foreground, stats, 1.)
        np.testing.assert_array_equal(alpha, 1)
        np.testing.assert_array_equal(gradient, -.25)
        np.testing.assert_array_equal(alpha_gradient, 0)
        np.testing.assert_array_equal(_singular_profiles(foreground, stats, 1.), True)
        self.assertEqual(loss, sum(_pixel_sse(foreground[i], 0., samples, 1.)
            for i, samples in enumerate(_samples([observation], shape))))
        shifted_alpha, shifted_loss, _, _ = _profile_opacity(foreground + .001, stats, 1.)
        np.testing.assert_array_equal(shifted_alpha, 1)
        self.assertLess(shifted_loss, loss)

    def test_singular_tie_does_not_make_unobserved_pixels_opaque(self):
        observations = _observations()
        stats = _stats(observations, (3, 4))
        foreground = stats.mean_b.copy()
        alpha, _, gradient, _ = _profile_opacity(foreground, stats, 1.)
        self.assertEqual(alpha[6], 0)
        np.testing.assert_array_equal(gradient[6], 0)
        self.assertFalse(_singular_profiles(foreground, stats, 1.).any())

    def test_tv_cancellation_still_checks_other_singular_endpoint_branch(self):
        shape = (2, 2)
        image = np.full((*shape, 3), 102.)
        image[0, 0] = 130.05
        observation = CompositeObservation(0, 'a', 0., image,
            np.full((*shape, 3), 127.5), np.eye(3), np.ones(shape, bool))
        stats = _stats([observation], shape)
        foreground = np.full((4, 3), .4)
        foreground[0] = .5
        edges, delta = _foreground_edges(np.ones(4, bool), shape), .1
        strength = stats.mean_d[0, 0]
        _, _, data_gradient, _ = _profile_opacity(foreground, stats, 1.)
        _, prior_gradient = _color_tv(foreground, edges, delta)
        one_gradient = data_gradient + strength * prior_gradient
        np.testing.assert_allclose(one_gradient[0], 0, atol=1e-15)
        value, gradient = _foreground_objective(foreground, stats, edges, delta, strength, 1.)
        np.testing.assert_allclose(gradient[0], strength, atol=1e-15)
        shifted = foreground.copy()
        shifted[0] -= 1e-5
        shifted_value, _ = _foreground_objective(shifted, stats, edges, delta, strength, 1.)
        self.assertLess(shifted_value, value)
        self.assertLess(float(gradient[0] @ (shifted[0] - foreground[0])), 0)

    def test_combined_objective_matches_sources_and_envelope_gradient(self):
        observations = _observations(labels=True)
        stats = _stats(observations, (3, 4))
        foreground = np.random.default_rng(38).uniform(.05, .95, (12, 3))
        edges, delta, strength = _foreground_edges(stats.count > 0, (3, 4)), .02, .07
        self.assertFalse(_singular_profiles(foreground, stats, 1.4).any())
        value, gradient = _foreground_objective(foreground, stats, edges, delta, strength, 1.4)
        _, data_loss = _direct_profile(foreground, observations, (3, 4), 1.4)
        self.assertAlmostEqual(value, .5 * data_loss + strength * _color_tv(foreground, edges, delta)[0], places=12)
        for index in np.ndindex(foreground.shape):
            plus, minus = foreground.copy(), foreground.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numeric = (_foreground_objective(plus, stats, edges, delta, strength, 1.4)[0] -
                       _foreground_objective(minus, stats, edges, delta, strength, 1.4)[0]) / 2e-6
            self.assertAlmostEqual(gradient[index], numeric, places=8)

    def test_strength_formula_and_numpy_scalar_json_contract(self):
        settings = ForegroundPriorConfig(maximum_iterations=np.int64(1), prior_factor=np.float64(.3),
                                        huber_sigma_factor=np.float64(2.))
        result = fit_foreground_prior_integer_drawing(_observations(), (3, 4), noise_sigma=np.float64(2.),
                                                     foreground_config=settings)
        prior = result.report['foreground_color_prior']
        self.assertEqual(prior['strength'], .3 * 4 * (2 / 255) ** 2)
        self.assertEqual(prior['huber_delta'], 4 / 255)
        self.assertIs(type(settings.maximum_iterations), int)
        self.assertIs(type(settings.prior_factor), float)
        json.dumps(result.report, allow_nan=False)

    def test_invalid_settings_and_source_contracts_are_rejected(self):
        for kwargs in ({'prior_factor': -1}, {'prior_factor': True}, {'strength_override': np.inf},
                {'huber_sigma_factor': 0}, {'minimum_huber_delta': 0}, {'minimum_noise_sigma': -1},
                {'maximum_iterations': True}, {'maximum_iterations': 1.5}, {'maximum_pixels': 0},
                {'gradient_tolerance': np.nan}, {'gradient_tolerance': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ForegroundPriorConfig(**kwargs)
        observations = _observations()
        for sigma in (-1, np.nan, np.inf, None, True):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                fit_foreground_prior_integer_drawing(observations, (3, 4), noise_sigma=sigma)
        for kwargs in ({'config': object()}, {'foreground_config': object()}, {'outside_known': 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_foreground_prior_integer_drawing(observations, (3, 4), noise_sigma=1., **kwargs)
        invalid_inputs = ([], [object()], [observations[0], observations[0]],
            [replace(observations[0], unoccluded=np.zeros((3, 4), bool))],
            [observations[0], replace(observations[1], drawing_id='b')])
        for inputs in invalid_inputs:
            with self.assertRaises(ValueError):
                fit_foreground_prior_integer_drawing(inputs, (3, 4), noise_sigma=1.)
        fractional = np.eye(3)
        fractional[0, 2] = .5
        with self.assertRaises(ValueError):
            fit_foreground_prior_integer_drawing([replace(observations[0], local_to_screen=fractional)],
                                                  (3, 4), noise_sigma=1.)
        with self.assertRaises(ValueError):
            fit_foreground_prior_integer_drawing(observations, (3, 4), noise_sigma=1.,
                foreground_config=ForegroundPriorConfig(maximum_pixels=11))


if __name__ == '__main__':
    unittest.main()
