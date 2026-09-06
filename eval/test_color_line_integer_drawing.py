"""Window exclusion, joint objective, support preservation and solver controls."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from cadence.color_line_integer_drawing import (ColorLineIntegerConfig, _Statistics,
    _center_rectangles, _source_laplacian, _window_laplacian, fit_color_line_integer_drawing)
from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig


def _observations(*, shape=(7, 9), noisy=True, constant_background=False, hole=True):
    yy, xx = np.indices(shape)
    alpha = np.where(xx < shape[1] // 2, .3, .8)
    color = np.broadcast_to([70, 155, 205], (*shape, 3)).copy()
    observations = []
    for index in range(5):
        background = np.empty((*shape, 3), np.float32)
        background[:] = [100, 130, 150] if constant_background else [70 + 17 * index, 170 - 11 * index, 95 + 9 * index]
        image = alpha[..., None] * color + (1 - alpha[..., None]) * background
        if noisy:
            image += np.random.default_rng(150 + index).normal(0, .8, (*shape, 3))
        visible = np.ones(shape, bool)
        if hole:
            visible[3, 4] = False
        observations.append(CompositeObservation(index, 'a', index / 24, image, background,
                                                   np.eye(3), visible))
    return tuple(observations)


class ColorLineIntegerDrawingTests(unittest.TestCase):
    def test_complete_blocks_equal_whole_image_pymatting(self):
        from pymatting import cf_laplacian

        image = np.random.default_rng(4).uniform(0, 1, (8, 11, 3))
        for radius in (1, 2):
            actual, metadata = _window_laplacian(image, np.ones(image.shape[:2], bool),
                                                 radius=radius, epsilon=1e-7)
            expected = cf_laplacian(image, radius=radius, epsilon=1e-7)
            np.testing.assert_allclose(actual.toarray(), expected.toarray(), atol=1e-12)
            self.assertEqual(metadata['eligible_windows'], (8 - 2 * radius) * (11 - 2 * radius))
            self.assertEqual(metadata['valid_blocks'], 1)

    def test_missing_windows_are_excluded_without_is_known_or_poison_leak(self):
        from pymatting import cf_laplacian

        shape = (7, 9)
        image = np.random.default_rng(8).uniform(0, 1, (*shape, 3))
        valid = np.ones(shape, bool)
        valid[3, 4] = False
        actual, metadata = _window_laplacian(image, valid, radius=1, epsilon=1e-7)
        expected = np.zeros((np.prod(shape), np.prod(shape)))
        windows = 0
        for y in range(1, shape[0] - 1):
            for x in range(1, shape[1] - 1):
                if not valid[y - 1:y + 2, x - 1:x + 2].all():
                    continue
                patch_image = np.ascontiguousarray(image[y - 1:y + 2, x - 1:x + 2])
                block = cf_laplacian(patch_image).toarray()
                yy, xx = np.indices((3, 3))
                indices = ((yy + y - 1) * shape[1] + xx + x - 1).ravel()
                expected[np.ix_(indices, indices)] += block
                windows += 1
        np.testing.assert_allclose(actual.toarray(), expected, atol=1e-12)
        self.assertEqual(metadata['eligible_windows'], windows)
        self.assertEqual(windows, 26)
        poisoned = image.copy()
        poisoned[~valid] = np.nan
        with patch('pymatting.cf_laplacian', wraps=cf_laplacian) as wrapped:
            second, _ = _window_laplacian(poisoned, valid, radius=1, epsilon=1e-7)
        np.testing.assert_array_equal(actual.toarray(), second.toarray())
        self.assertTrue(all('is_known' not in call.kwargs for call in wrapped.call_args_list))
        self.assertFalse(actual[3 * shape[1] + 4].nnz)

    def test_rectangle_partition_has_no_duplicate_or_missing_centers(self):
        centers = np.random.default_rng(9).random((11, 13)) > .35
        coverage = np.zeros(centers.shape, int)
        for y0, y1, x0, x1 in _center_rectangles(centers):
            coverage[y0:y1, x0:x1] += 1
        np.testing.assert_array_equal(coverage, centers.astype(int))

    def test_laplacian_is_symmetric_psd_with_constant_null_direction(self):
        image = np.random.default_rng(7).random((5, 6, 3))
        matrix, _ = _window_laplacian(image, np.ones((5, 6), bool), radius=1, epsilon=1e-7)
        dense = matrix.toarray()
        np.testing.assert_allclose(dense, dense.T, atol=1e-12)
        np.testing.assert_allclose(dense @ np.ones(30), 0, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(dense).min(), -1e-12)

    def test_integer_registration_and_viewport_bounds_have_correct_direction(self):
        rng = np.random.default_rng(31)
        image = rng.uniform(50, 180, (8, 10, 3))
        visible = np.ones((8, 10), bool)
        visible[3, 3] = False
        matrix = np.eye(3)
        matrix[:2, 2] = (-2, 1)
        observation = CompositeObservation(0, 'a', 0., image, image, matrix, visible)
        shape = (9, 11)
        expected_image = np.zeros((*shape, 3))
        expected_valid = np.zeros(shape, bool)
        for y in range(shape[0]):
            for x in range(shape[1]):
                sx, sy = x - 2, y + 1
                if 0 <= sx < 10 and 0 <= sy < 8:
                    expected_image[y, x] = observation.image[sy, sx].astype(float) / 255.
                    expected_valid[y, x] = visible[sy, sx]
        actual, metadata = _source_laplacian(observation, shape, radius=1, epsilon=1e-7)
        reference, reference_metadata = _window_laplacian(expected_image, expected_valid, radius=1, epsilon=1e-7)
        np.testing.assert_allclose(actual.toarray(), reference.toarray(), atol=1e-12)
        self.assertEqual(metadata['eligible_windows'], reference_metadata['eligible_windows'])
        self.assertEqual(metadata['observed_canonical_pixels'], expected_valid.sum())

    def test_profiled_objective_gradient_matches_direct_equations_and_finite_difference(self):
        observations = _observations()
        stats = _Statistics((7, 9))
        for observation in observations:
            stats.add(observation)
        alpha = np.random.default_rng(5).uniform(.15, .85, 63)
        colors, sse, gradient = stats.profiled(alpha, 1.)
        direct = 0.
        for observation in observations:
            prediction = colors.reshape(7, 9, 3) + (1 - alpha.reshape(7, 9, 1)) * observation.background.astype(float) / 255
            residual = prediction - observation.image.astype(float) / 255
            direct += np.square(residual[observation.unoccluded]).sum()
        self.assertAlmostEqual(sse, direct, places=11)
        for index in (0, 13, 31, 50, 62):
            plus, minus = alpha.copy(), alpha.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numerical = (stats.profiled(plus, 1.)[1] - stats.profiled(minus, 1.)[1]) / 4e-6
            self.assertAlmostEqual(numerical, gradient[index], places=8)

    def test_zero_prior_and_near_zero_clean_preserve_baseline_exactly(self):
        observations = _observations()
        baseline = fit_integer_drawing(observations, (7, 9))
        controls = ((2., ColorLineIntegerConfig(prior_factor=0)),
                    (2., ColorLineIntegerConfig(strength_override=0)),
                    (0., ColorLineIntegerConfig()), (1e-9, ColorLineIntegerConfig()))
        for sigma, settings in controls:
            with patch('pymatting.cf_laplacian', side_effect=AssertionError('zero prior must not build windows')):
                result = fit_color_line_integer_drawing(iter(observations), (7, 9), noise_sigma=sigma,
                                                        color_line_config=settings)
            for name in ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'):
                self.assertEqual(getattr(result, name).tobytes(), getattr(baseline, name).tobytes())
            self.assertEqual(result.report['solver'], baseline.report['solver'])
            self.assertFalse(result.report['color_line_prior']['active'])

    def test_supplied_opacity_equations_and_joint_quadratic_gradient_are_preserved(self):
        observations = []
        for source in _observations():
            opaque, transparent = np.zeros((7, 9), bool), np.zeros((7, 9), bool)
            opaque[1, 1], transparent[2, 6] = True, True
            observations.append(replace(source, known_opaque=opaque, known_transparent=transparent))
        stats = _Statistics((7, 9))
        for observation in observations:
            stats.add(observation)
        alpha = np.random.default_rng(19).uniform(.2, .8, 63)
        matrix, _ = _source_laplacian(observations[0], (7, 9), radius=1, epsilon=1e-7)
        strength, weight = .03, 2.

        def objective(value):
            colors, sse, gradient = stats.profiled(value, weight)
            direct = 0.
            for observation in observations:
                prediction = colors.reshape(7, 9, 3) + (1 - value.reshape(7, 9, 1)) * observation.background.astype(float) / 255
                residual = prediction - observation.image.astype(float) / 255
                direct += np.square(residual[observation.unoccluded]).sum()
                direct += weight ** 2 * ((value[10] - 1) ** 2 + value[24] ** 2)
            self.assertAlmostEqual(sse, direct, places=11)
            return .5 * sse + .5 * strength * float(value @ (matrix @ value)), gradient + strength * (matrix @ value)

        _, gradient = objective(alpha)
        for index in (0, 10, 24, 31, 50):
            plus, minus = alpha.copy(), alpha.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numerical = (objective(plus)[0] - objective(minus)[0]) / 2e-6
            self.assertAlmostEqual(numerical, gradient[index], places=7)

    def test_positive_prior_is_physical_and_preserves_data_only_support_and_rank(self):
        observations = _observations()
        baseline = fit_integer_drawing(observations, (7, 9))
        result = fit_color_line_integer_drawing(iter(observations), (7, 9), noise_sigma=.8,
            color_line_config=ColorLineIntegerConfig(strength_override=.02, maximum_iterations=1000))
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))
        self.assertEqual(result.report['global_observability'], baseline.report['global_observability'])
        self.assertEqual(result.report['data_only_solver'], baseline.report['solver'])
        self.assertTrue((result.alpha >= 0).all() and (result.alpha <= 1).all())
        self.assertTrue((result.premultiplied >= 0).all())
        self.assertTrue((result.premultiplied <= result.alpha[..., None] * 255 + 2e-5).all())
        self.assertEqual(result.alpha[3, 4], 0)
        self.assertFalse(result.premultiplied[3, 4].any())
        prior, solver = result.report['color_line_prior'], result.report['solver']
        self.assertTrue(prior['active'])
        self.assertLessEqual(solver['objective_final'], solver['objective_initial'] + 1e-12)
        self.assertEqual(solver['converged'], solver['scipy_success'] and solver['stationarity_maximum'] <= 1e-7)
        self.assertTrue(solver['converged'])
        self.assertEqual(solver['retained_source_images'], 0)
        json.dumps(result.report, allow_nan=False)
        with self.assertRaises(ValueError):
            result.alpha.setflags(write=True)

    def test_no_complete_windows_preserves_baseline_and_records_denominator(self):
        observations = tuple(replace(o, unoccluded=np.indices((7, 9)).sum(axis=0) % 2 == 0)
                             for o in _observations(hole=False))
        baseline = fit_integer_drawing(observations, (7, 9))
        result = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=1.)
        self.assertEqual(result.alpha.tobytes(), baseline.alpha.tobytes())
        self.assertFalse(result.report['color_line_prior']['active'])
        self.assertEqual(result.report['color_line_prior']['eligible_windows'], 0)
        self.assertEqual(result.report['color_line_prior']['source_count'], 5)

    def test_ambiguous_pixels_are_not_promoted_by_prior(self):
        observations = _observations(constant_background=True)
        baseline = fit_integer_drawing(observations, (7, 9))
        result = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=1.,
                                               color_line_config=ColorLineIntegerConfig(strength_override=.01))
        self.assertFalse(baseline.supported.any())
        self.assertFalse(result.supported.any())
        self.assertEqual(result.report['global_observability']['status'], 'rank_deficient')
        np.testing.assert_array_equal(result.observation_count, baseline.observation_count)

    def test_zero_window_source_is_not_removed_from_laplacian_mean(self):
        observations = _observations()
        empty = replace(observations[0], source_id=99, time=99 / 24,
                        unoccluded=np.zeros((7, 9), bool))
        settings = ColorLineIntegerConfig(strength_override=.1, maximum_iterations=1)
        one = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=1., color_line_config=settings)
        two = fit_color_line_integer_drawing((*observations, empty), (7, 9), noise_sigma=1., color_line_config=settings)
        first, second = one.report['color_line_prior'], two.report['color_line_prior']
        self.assertEqual(first['eligible_windows'], second['eligible_windows'])
        self.assertEqual(second['source_count'], 6)
        self.assertEqual(second['source_windows'][-1]['eligible_windows'], 0)
        self.assertEqual(one.report['data_only_solver'], two.report['data_only_solver'])
        baseline = fit_integer_drawing(observations, (7, 9))
        stats = _Statistics((7, 9))
        for observation in observations:
            stats.add(observation)
        data_value = .5 * stats.profiled(baseline.alpha.ravel().astype(float), 1.)[1]
        self.assertAlmostEqual(second['initial_objective'] - data_value,
                               (first['initial_objective'] - data_value) * 5 / 6, places=12)

    def test_clean_prior_requires_explicit_override_and_iteration_limit_is_honest(self):
        observations = _observations(noisy=False)
        result = fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=0.,
            color_line_config=ColorLineIntegerConfig(strength_override=.1, maximum_iterations=1,
                                                     gradient_tolerance=1e-12))
        self.assertTrue(result.report['color_line_prior']['active'])
        self.assertFalse(result.report['solver']['converged'])
        self.assertEqual(result.report['solver']['iterations'], 1)

    def test_scale_formula_input_validation_and_small_prototype_limit(self):
        result = fit_color_line_integer_drawing(_observations(), (7, 9), noise_sigma=2.,
            color_line_config=ColorLineIntegerConfig(maximum_iterations=1))
        self.assertEqual(result.report['color_line_prior']['strength'], .25 * 5 * (2 / 255) ** 2)
        for sigma in (-1, np.nan, True, None):
            with self.assertRaises(ValueError):
                fit_color_line_integer_drawing(_observations(), (7, 9), noise_sigma=sigma)
        for arguments in ({'radius': 0}, {'radius': 3}, {'epsilon': 0}, {'strength_override': -1},
                           {'maximum_iterations': True}, {'prior_factor': np.nan}):
            with self.assertRaises(ValueError):
                ColorLineIntegerConfig(**arguments)
        with self.assertRaises(ValueError):
            fit_color_line_integer_drawing([], (1080, 1920), noise_sigma=1.)
        fractional = np.eye(3)
        fractional[0, 2] = .5
        observations = [replace(_observations()[0], local_to_screen=fractional)]
        with self.assertRaises(ValueError):
            fit_color_line_integer_drawing(observations, (7, 9), noise_sigma=1.)
        settings = ColorLineIntegerConfig(radius=np.int64(1), prior_factor=np.float64(.25))
        self.assertIs(type(settings.radius), int)
        self.assertIs(type(settings.prior_factor), float)


if __name__ == '__main__':
    unittest.main()
