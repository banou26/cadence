"""Independent GLS geometry, constrained envelopes and cohort ambiguity oracles."""
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from cadence.foreground_cohort import (ForegroundCohortConfig, _clusters,
    _color_envelopes, _cost_roundoff_scale, _half_sse_gap, _profile_color)


def _statistics(backgrounds, images, precision):
    mean_b, mean_d = backgrounds.mean(axis=0), (images - backgrounds).mean(axis=0)
    db, dd = backgrounds - mean_b, images - backgrounds - mean_d
    return (np.array([len(backgrounds)]), mean_b[None], mean_d[None],
            np.array([np.einsum('ni,ij,nj->', db, precision, db)]),
            np.array([np.einsum('ni,ij,nj->', dd, precision, dd)]),
            np.array([np.einsum('ni,ij,nj->', db, precision, dd)]))


def _normal_matrix(backgrounds, precision):
    design = np.zeros((len(backgrounds), 3, 4))
    design[:, :, :3] = np.eye(3)
    design[:, :, 3] = -backgrounds
    matrix = np.einsum('nki,kl,nlj->ij', design, precision, design)
    return design, matrix


def _source_cost(vector, backgrounds, images, precision):
    residual = vector[:3] + (1 - vector[3]) * backgrounds - images
    return float(np.einsum('ni,ij,nj->', residual, precision, residual))


class ForegroundCohortOracleTests(unittest.TestCase):
    def setUp(self):
        self.precision = np.array([[1.4, .45, -.3], [.45, .9, .2], [-.3, .2, .7]])
        self.precision *= 3 / np.trace(self.precision)
        self.backgrounds = np.random.default_rng(62).uniform(70, 130, (9, 3))

    def test_cross_channel_profile_matches_direct_scalar_source_objective(self):
        rng = np.random.default_rng(18)
        for index in range(18):
            images = rng.uniform(35, 210, self.backgrounds.shape)
            color = rng.uniform(20, 235, 3)
            stats = _statistics(self.backgrounds, images, self.precision)
            alpha, loss, curvature = _profile_color(color, *stats, self.precision)

            def direct(value):
                return _source_cost(np.r_[value * color, value], self.backgrounds, images, self.precision)

            fit = minimize_scalar(direct, bounds=(0, 1), method='bounded', options={'xatol': 1e-13})
            candidates = (0., 1., fit.x)
            expected = min(candidates, key=direct)
            self.assertAlmostEqual(float(alpha[0]), expected, places=7)
            self.assertAlmostEqual(float(loss[0]), direct(alpha[0]), places=8)
            expected_curvature = sum((color - b) @ self.precision @ (color - b)
                                     for b in self.backgrounds)
            self.assertAlmostEqual(float(curvature[0]), expected_curvature, places=8)

    def test_tiny_positive_curvature_is_not_mislabeled_zero_information(self):
        backgrounds = np.zeros((4, 3))
        foreground = np.full(3, 1e-7)
        images = np.broadcast_to(.4 * foreground, backgrounds.shape).copy()
        stats = _statistics(backgrounds, images, self.precision)
        alpha, loss, curvature = _profile_color(foreground, *stats, self.precision)
        self.assertGreater(float(curvature[0]), 0)
        self.assertLess(float(curvature[0]), 1e-12)
        self.assertAlmostEqual(float(alpha[0]), .4, places=14)
        self.assertLess(float(loss[0]), 1e-28)

    def test_envelope_formula_matches_full_four_variable_inverse(self):
        alpha, foreground, allowance = .82, np.array([80., 155., 220.]), 3.
        images = alpha * foreground + (1 - alpha) * self.backgrounds
        count, mean_b, _, variance_b, _, _ = _statistics(self.backgrounds, images, self.precision)
        _, matrix = _normal_matrix(self.backgrounds, self.precision)
        inverse = np.linalg.inv(matrix)
        lower, radius = _color_envelopes(np.array([alpha]), foreground[None], count,
            mean_b, variance_b, self.precision, np.array([allowance]))
        expected_lower = alpha - np.sqrt(allowance * inverse[3, 3])
        self.assertAlmostEqual(float(lower[0]), expected_lower, places=13)
        for channel in range(3):
            direction = np.zeros(4)
            direction[channel], direction[3] = 1., -foreground[channel]
            expected = np.sqrt(allowance * (direction @ inverse @ direction)) / expected_lower
            self.assertAlmostEqual(float(radius[0, channel]), expected, places=12)
        # Off-diagonal precision cannot be replaced by channelwise reciprocals.
        self.assertGreater(np.max(np.abs(np.diag(np.linalg.inv(self.precision)) -
                                        1 / np.diag(self.precision))), .1)

    def test_ellipsoid_samples_obey_alpha_and_ratio_envelopes(self):
        alpha, foreground, allowance = .8, np.array([80., 155., 220.]), 10.
        baseline = np.r_[alpha * foreground, alpha]
        images = alpha * foreground + (1 - alpha) * self.backgrounds
        count, mean_b, _, variance_b, _, _ = _statistics(self.backgrounds, images, self.precision)
        _, matrix = _normal_matrix(self.backgrounds, self.precision)
        lower, radius = _color_envelopes(np.array([alpha]), foreground[None], count,
            mean_b, variance_b, self.precision, np.array([allowance]))
        rng = np.random.default_rng(47)
        root = np.linalg.cholesky(matrix)
        checked = 0
        for _ in range(250):
            direction = rng.normal(size=4)
            delta = np.linalg.solve(root.T, direction / np.linalg.norm(direction))
            delta *= np.sqrt(allowance) * rng.uniform(.1, 1.)
            candidate = baseline + delta
            if not (0 < candidate[3] <= 1 and np.all(candidate[:3] >= 0) and
                    np.all(candidate[:3] <= 255 * candidate[3])):
                continue
            self.assertLessEqual(_source_cost(candidate, self.backgrounds, images, self.precision), allowance + 1e-9)
            self.assertGreaterEqual(candidate[3], lower[0] - 1e-12)
            self.assertTrue((np.abs(candidate[:3] / candidate[3] - foreground) <= radius[0] + 1e-10).all())
            checked += 1
        self.assertGreater(checked, 200)

    def test_constrained_boundary_optimum_still_has_conservative_envelopes(self):
        alpha, foreground = .75, np.array([0., 180., 255.])
        baseline = np.r_[alpha * foreground, alpha]
        design, matrix = _normal_matrix(self.backgrounds, self.precision)
        # This gradient lies in the minimizing normal cone for P0=0 and
        # P2=255*alpha. It gives a known constrained optimum without a solver.
        half_sse_gradient = np.array([2., 0., -1., 255.])
        residual = np.einsum('nij,j->ni', design, np.linalg.solve(matrix, half_sse_gradient))
        images = baseline[:3] + (1 - alpha) * self.backgrounds - residual
        self.assertTrue(((images >= 0) & (images <= 255)).all())
        actual_gradient = np.einsum('nki,kl,nl->i', design, self.precision, residual)
        np.testing.assert_allclose(actual_gradient, half_sse_gradient, atol=1e-10)
        count, mean_b, _, variance_b, _, _ = _statistics(self.backgrounds, images, self.precision)
        allowance = 4.
        lower, radius = _color_envelopes(np.array([alpha]), foreground[None], count,
            mean_b, variance_b, self.precision, np.array([allowance]))
        initial_cost = _source_cost(baseline, self.backgrounds, images, self.precision)
        rng = np.random.default_rng(17)
        for _ in range(100):
            target_alpha = rng.uniform(.4, .95)
            target = np.r_[target_alpha * rng.uniform(0, 255, 3), target_alpha]
            direction = target - baseline
            linear = float(half_sse_gradient @ direction)
            quadratic = float(direction @ matrix @ direction)
            self.assertGreaterEqual(linear, -1e-12)
            limit = allowance / (np.sqrt(linear ** 2 + quadratic * allowance) + linear)
            candidate = baseline + min(.9 * limit, 1.) * direction
            delta = candidate - baseline
            increase = _source_cost(candidate, self.backgrounds, images, self.precision) - initial_cost
            self.assertGreaterEqual(increase + 1e-9, float(delta @ matrix @ delta))
            self.assertLessEqual(increase, allowance + 1e-9)
            self.assertGreaterEqual(candidate[3], lower[0] - 1e-12)
            self.assertTrue((np.abs(candidate[:3] / candidate[3] - foreground) <= radius[0] + 1e-10).all())

    def test_twice_half_sse_gap_conservatively_covers_inexact_center(self):
        alpha, foreground = .8, np.array([80., 155., 220.])
        optimum = np.r_[alpha * foreground, alpha]
        images = optimum[:3] + (1 - alpha) * self.backgrounds
        _, matrix = _normal_matrix(self.backgrounds, self.precision)
        center = optimum + [.02, -.01, .01, .0001]
        gradient = matrix @ (center - optimum)
        vertices = [np.zeros(4)]
        for code in range(8):
            vertices.append(np.r_[[255. * ((code >> c) & 1) for c in range(3)], 1.])
        gap = float(gradient @ center - min(gradient @ vertex for vertex in vertices))
        delta = optimum - center
        quadratic_distance = float(delta @ matrix @ delta)
        # A lower-cost feasible point belongs to even a zero-increase budget,
        # but not to a zero-radius ellipsoid around an inexact center.
        self.assertLess(_source_cost(optimum, self.backgrounds, images, self.precision),
                        _source_cost(center, self.backgrounds, images, self.precision))
        self.assertGreater(quadratic_distance, 0)
        self.assertLessEqual(quadratic_distance, 2 * gap)

    def test_half_sse_gap_matches_direct_nine_vertex_gradient_oracle(self):
        rng = np.random.default_rng(88)
        design, _ = _normal_matrix(self.backgrounds, self.precision)
        vertices = [np.zeros(4)] + [np.r_[[255. * ((code >> c) & 1) for c in range(3)], 1.]
                                    for code in range(8)]
        for _ in range(20):
            alpha = rng.uniform(.05, .95)
            p = alpha * rng.uniform(0, 255, 3)
            images = rng.uniform(30, 220, self.backgrounds.shape)
            count, mean_b, mean_d, variance_b, _, covariance = _statistics(self.backgrounds, images, self.precision)
            vector = np.r_[p, alpha]
            residual = p + (1 - alpha) * self.backgrounds - images
            gradient = np.einsum('nki,kl,nl->i', design, self.precision, residual)
            expected = float(gradient @ vector - min(gradient @ vertex for vertex in vertices))
            actual = _half_sse_gap(np.array([alpha]), p[None], count, mean_b, mean_d,
                                    variance_b, covariance, self.precision)
            self.assertAlmostEqual(float(actual[0]), expected, places=7)

    def test_numerical_cost_allowance_scales_quadratically_without_fixed_floor(self):
        alpha, foreground = .8, np.array([80., 155., 220.])
        p = alpha * foreground
        images = p + (1 - alpha) * self.backgrounds + 2.
        count, mean_b, mean_d, variance_b, variance_d, covariance = _statistics(self.backgrounds, images, self.precision)
        first = _cost_roundoff_scale(alpha, p, count[0], mean_b[0], mean_d[0],
                                      variance_b[0], variance_d[0], covariance[0], self.precision)
        scale = 1e-8
        second = _cost_roundoff_scale(alpha, p * scale, count[0], mean_b[0] * scale, mean_d[0] * scale,
            variance_b[0] * scale ** 2, variance_d[0] * scale ** 2,
            covariance[0] * scale ** 2, self.precision)
        self.assertGreater(first, 0.)
        self.assertAlmostEqual(second / first, scale ** 2, delta=1e-30)
        self.assertLess(second, 1e-20)

    def test_code_units_scale_cost_and_radius_but_not_alpha(self):
        foreground, alpha, allowance = np.array([80., 155., 220.]), .8, 3.
        images = alpha * foreground + (1 - alpha) * self.backgrounds
        stats = _statistics(self.backgrounds, images, self.precision)
        first_alpha, first_loss, _ = _profile_color(foreground + 2, *stats, self.precision)
        first_lower, first_radius = _color_envelopes(np.array([alpha]), foreground[None], stats[0],
            stats[1], stats[3], self.precision, np.array([allowance]))
        scale = 1 / 255
        scaled_stats = _statistics(self.backgrounds * scale, images * scale, self.precision)
        second_alpha, second_loss, _ = _profile_color((foreground + 2) * scale, *scaled_stats, self.precision)
        second_lower, second_radius = _color_envelopes(np.array([alpha]), foreground[None] * scale,
            scaled_stats[0], scaled_stats[1], scaled_stats[3], self.precision, np.array([allowance * scale ** 2]))
        np.testing.assert_allclose(first_alpha, second_alpha, atol=1e-14)
        np.testing.assert_allclose(second_loss, first_loss * scale ** 2, atol=1e-14)
        np.testing.assert_allclose(first_lower, second_lower, atol=1e-14)
        np.testing.assert_allclose(second_radius, first_radius * scale, atol=1e-14)

    def test_replicated_correlated_observations_do_not_shrink_allowance_envelopes(self):
        foreground, alpha = np.array([80., 155., 220.]), .8
        images = alpha * foreground + (1 - alpha) * self.backgrounds
        stats = _statistics(self.backgrounds, images, self.precision)
        covariance = np.array([[2., 1., .5], [1., 3., .2], [.5, .2, 1.]])
        allowance = .25 * stats[0] * np.trace(self.precision @ covariance)
        first = _color_envelopes(np.array([alpha]), foreground[None], stats[0], stats[1], stats[3],
                                 self.precision, allowance)
        second = _color_envelopes(np.array([alpha]), foreground[None], 7 * stats[0], stats[1], 7 * stats[3],
                                  self.precision, 7 * allowance)
        for a, b in zip(first, second):
            np.testing.assert_allclose(a, b, atol=1e-14)

    def test_rank_zero_and_nonpositive_alpha_lower_bound_cannot_donate(self):
        foreground = np.array([[80., 155., 220.], [80., 155., 220.]])
        lower, radii = _color_envelopes(np.array([.9, .01]), foreground, np.array([9, 9]),
            np.full((2, 3), 100.), np.array([0., 1.]), self.precision, np.array([2., 2.]))
        self.assertTrue((lower <= 0).all())
        self.assertTrue(np.isinf(radii).all())

    def test_overlapping_valid_donor_cohorts_are_not_mistaken_for_unique_color(self):
        colors = np.array([[100., 80., 70.], [104., 80., 70.],
                           [108., 80., 70.], [112., 80., 70.]])
        radii = np.full_like(colors, 4.)
        settings = ForegroundCohortConfig(minimum_donors=3, maximum_cluster_diameter=8.)
        candidates = _clusters(np.arange(4), colors, radii, settings)
        # Both triples independently satisfy all declared donor criteria. A
        # disjoint greedy partition loses the second valid color hypothesis.
        for members in ([0, 1, 2], [1, 2, 3]):
            lower = np.max(colors[members] - radii[members], axis=0)
            upper = np.min(colors[members] + radii[members], axis=0)
            self.assertTrue((lower <= upper).all())
            self.assertTrue((np.ptp(colors[members], axis=0) <= 8).all())
        self.assertGreaterEqual(len(candidates), 2)
        self.assertTrue(any(np.allclose(candidate['color'], [104., 80., 70.]) for candidate in candidates))
        self.assertTrue(any(np.allclose(candidate['color'], [108., 80., 70.]) for candidate in candidates))

    def test_clusters_respect_common_envelopes_and_full_diameter(self):
        colors = np.array([[100., 80., 70.], [101., 81., 71.], [102., 80., 70.],
                           [200., 60., 30.], [201., 60., 30.], [202., 61., 31.]])
        radii = np.full_like(colors, 2.)
        settings = ForegroundCohortConfig(minimum_donors=3, maximum_cluster_diameter=8.)
        candidates = _clusters(np.arange(6), colors, radii, settings)
        self.assertEqual(len(candidates), 2)
        for candidate in candidates:
            members = candidate['members']
            self.assertGreaterEqual(len(set(members)), 3)
            self.assertTrue((np.ptp(colors[members], axis=0) <= 8).all())
            self.assertTrue((candidate['color'] >= np.max(colors[members] - radii[members], axis=0)).all())
            self.assertTrue((candidate['color'] <= np.min(colors[members] + radii[members], axis=0)).all())


if __name__ == '__main__':
    unittest.main()
