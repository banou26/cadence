"""Dense Gaussian and explicit donor-availability controls, not native tests."""
import unittest

import numpy as np

from probes.spatial_noise_diagnostic import (OFFSETS, PatchGaussian, fit_patch_covariance,
    radius_nodes, validate_patch_split, wrong_location_permutation)


class PatchGeometryTests(unittest.TestCase):
    def test_radii_have_fixed_center_left_right_up_down_order(self):
        for radius in (1, 4, 16):
            np.testing.assert_array_equal(OFFSETS[radius_nodes(radius)],
                [[0, 0], [-radius, 0], [radius, 0], [0, -radius], [0, radius]])
        with self.assertRaises(ValueError):
            radius_nodes(True)

    def test_disjoint_centers_are_not_enough_when_patch_sites_overlap(self):
        training = np.array([[20, 20]], np.int64)[:, None]+OFFSETS
        validation = np.array([[52, 20]], np.int64)[:, None]+OFFSETS
        self.assertFalse(np.array_equal(training[:, 0], validation[:, 0]))
        with self.assertRaisesRegex(ValueError, 'footprint'):
            validate_patch_split(training, validation)
        validate_patch_split(training, np.array([[70, 20]], np.int64)[:, None]+OFFSETS)

    def test_wrong_location_control_abstains_instead_of_searching_around_a_collision(self):
        nearby = np.array([[20, 20], [36, 20]], np.int64)[:, None]+OFFSETS
        self.assertIsNone(wrong_location_permutation(nearby))
        separated = np.array([[20, 20], [100, 100]], np.int64)[:, None]+OFFSETS
        np.testing.assert_array_equal(wrong_location_permutation(separated), [1, 0])


class PatchCovarianceTests(unittest.TestCase):
    def test_covariance_keeps_same_time_cross_site_terms_and_matches_temporal_marginal(self):
        rng = np.random.default_rng(992)
        values = rng.normal(size=(70, 5, 3, 3))
        values[:, 1] += values[:, 0]
        fitted = fit_patch_covariance(values)
        data = values.reshape(70, 45)
        mean = data.mean(0)
        covariance = (data-mean).T@(data-mean)/70
        np.testing.assert_allclose(fitted['mean'], mean, atol=0, rtol=0)
        np.testing.assert_allclose(fitted['empirical_covariance'], covariance, atol=1e-15, rtol=1e-14)
        block = fitted['within_time_covariance']
        self.assertEqual(block[0, 9], fitted['empirical_covariance'][0, 9])
        self.assertEqual(block[0, 12], 0)
        center = covariance[:9, :9]
        center_block = np.zeros((9, 9))
        for t in range(3):
            center_block[3*t:3*t+3, 3*t:3*t+3] = center[3*t:3*t+3, 3*t:3*t+3]
        np.testing.assert_allclose(fitted['covariance'][:9, :9], .95*center+.05*center_block+.0625*np.eye(9))

    def test_clean_zero_data_uses_fixed_ridge_not_a_scene_switch(self):
        fitted = fit_patch_covariance(np.zeros((8, 5, 3, 3)))
        np.testing.assert_array_equal(fitted['mean'], np.zeros(45))
        np.testing.assert_array_equal(fitted['covariance'], .0625*np.eye(45))

    def test_invalid_inputs_and_policy_changes_are_rejected(self):
        for value in (np.zeros((1, 5, 3, 3)), np.zeros((2, 4, 3, 3)),
                np.zeros((2, 5, 3, 3), complex), np.ones((2, 5, 3, 3), bool),
                np.full((2, 5, 3, 3), np.nan)):
            with self.assertRaises(ValueError):
                fit_patch_covariance(value)
        with self.assertRaises(ValueError):
            fit_patch_covariance(np.zeros((8, 5, 3, 3)), temporal_weight=.9)


class GaussianConditioningTests(unittest.TestCase):
    def test_precision_complement_conditioning_matches_direct_covariance_solve(self):
        rng = np.random.default_rng(874)
        matrix = rng.normal(size=(45, 45))
        covariance = matrix@matrix.T+np.eye(45)
        mean, values = rng.normal(size=45), rng.normal(size=(4, 5, 3, 3))
        model = PatchGaussian(mean, covariance, sites=5, times=3)
        for mode in ('observed_neighbors', 'shared_occlusion'):
            for held in (np.array([1]), np.arange(3)):
                q = (3*held[:, None]+np.arange(3)).ravel()
                missing = q if mode == 'observed_neighbors' else np.concatenate([q+9*i for i in range(5)])
                observed = np.setdiff1d(np.arange(45), missing)
                cross = covariance[np.ix_(q, observed)]
                gain = np.linalg.solve(covariance[np.ix_(observed, observed)], cross.T).T
                conditional = covariance[np.ix_(q, q)]-gain@cross.T
                packet = model.condition(held, donor_mode=mode)
                np.testing.assert_array_equal(packet['query'], q)
                np.testing.assert_array_equal(packet['observed'], observed)
                np.testing.assert_allclose(packet['gain'], gain, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(packet['covariance'], conditional, atol=1e-12, rtol=1e-12)
                flat = values.reshape(4, 45)
                residual = flat[:, q]-mean[q]-(flat[:, observed]-mean[observed])@gain.T
                energy = np.sum(residual.T*np.linalg.solve(conditional, residual.T), axis=0)
                expected = .5*(len(q)*np.log(2*np.pi)+np.linalg.slogdet(conditional)[1]+energy)/len(q)
                scores = model.score(values, held, donor_mode=mode)
                np.testing.assert_allclose(scores['nll'], expected, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(scores['mse'], np.mean(residual**2, axis=1), atol=1e-12)

    def test_disconnected_spatial_covariance_reduces_to_temporal_prediction(self):
        rng = np.random.default_rng(217)
        matrix = rng.normal(size=(9, 9))
        covariance = matrix@matrix.T+np.eye(9)
        mean, values = rng.normal(size=9), rng.normal(size=(6, 5, 3, 3))
        temporal = PatchGaussian(mean, covariance, sites=1, times=3)
        spatial = PatchGaussian(np.tile(mean, 5), np.kron(np.eye(5), covariance), sites=5, times=3)
        for mode in ('observed_neighbors', 'shared_occlusion'):
            expected = temporal.score(values[:, :1], np.array([1]), donor_mode='temporal')
            actual = spatial.score(values, np.array([1]), donor_mode=mode)
            for name in expected:
                np.testing.assert_allclose(actual[name], expected[name], atol=1e-12, rtol=1e-12)

    def test_independent_noise_and_wrong_donor_falsifiers_are_explicit(self):
        values = np.ones((2, 5, 2, 3))
        independent = PatchGaussian(np.zeros(30), np.eye(30), sites=5, times=2)
        score = independent.score(values, np.arange(2), donor_mode='observed_neighbors')
        np.testing.assert_array_equal(score['mse'], [1, 1])
        covariance = np.eye(30)
        covariance[:6, 6:12] = .8*np.eye(6)
        covariance[6:12, :6] = .8*np.eye(6)
        correlated = PatchGaussian(np.zeros(30), covariance, sites=5, times=2)
        correct = correlated.score(values, np.arange(2), donor_mode='observed_neighbors')
        wrong = values.copy(); wrong[:, 1:] *= -1
        negative = correlated.score(wrong, np.arange(2), donor_mode='observed_neighbors')
        np.testing.assert_allclose(correct['mse'], [.04, .04])
        np.testing.assert_allclose(negative['mse'], [3.24, 3.24])

    def test_held_center_and_hidden_neighbor_values_never_enter_prediction(self):
        covariance = np.eye(30)+.1*np.ones((30, 30))
        model = PatchGaussian(np.zeros(30), covariance, sites=5, times=2)
        values = np.zeros((2, 5, 2, 3))
        held = np.array([1])
        before = model.score(values, held, donor_mode='shared_occlusion')
        changed = values.copy(); changed[:, 1:, 1] = 100
        after = model.score(changed, held, donor_mode='shared_occlusion')
        for name in before:
            np.testing.assert_array_equal(after[name], before[name])
        changed[:, 0, 1] = 10
        scored = model.score(changed, held, donor_mode='shared_occlusion')
        np.testing.assert_allclose(scored['mse'], [100, 100])
        prediction = model.condition(held, donor_mode='shared_occlusion')
        self.assertFalse(np.intersect1d(prediction['query'], prediction['observed']).size)
        for site in range(5):
            self.assertFalse(np.intersect1d(np.arange(3)+3+6*site, prediction['observed']).size)

    def test_invalid_covariance_modes_and_indices_fail(self):
        with self.assertRaises(ValueError):
            PatchGaussian(np.zeros(30), np.zeros((30, 30)), sites=5, times=2)
        model = PatchGaussian(np.zeros(30), np.eye(30), sites=5, times=2)
        for held in ([True], [-1], [2], [0, 0], []):
            with self.assertRaises(ValueError):
                model.condition(np.asarray(held), donor_mode='observed_neighbors')
        with self.assertRaises(ValueError):
            model.condition(np.array([0]), donor_mode='temporal')


if __name__ == '__main__':
    unittest.main()
