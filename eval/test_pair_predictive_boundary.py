"""Source-pair prediction oracles and explicit non-certification controls."""
import json
from itertools import product
import unittest

import numpy as np

from cadence.pair_predictive_boundary import (
    PairPredictiveConfig, _fit_separate, _fit_shared, _losses,
    validate_pair_boundaries,
)
from cadence.occupancy_graph import solve_occupancy_costs


def pair_inputs(difference=None, *, count=12, pairs=1):
    b = np.full((count, pairs, 2, 3), 100.)
    d = np.zeros_like(b) if difference is None else np.asarray(difference, float).copy()
    return dict(background=b, difference=d, observed=np.ones(b.shape[:-1], bool),
        folds=np.repeat([0, 1], [count//2, count-count//2]),
        admissible=np.ones((pairs, 2, 2), bool), weights=np.full(pairs, .01),
        maximum_weights=np.full(pairs, 2.), precision=np.eye(3),
        loss_margin=np.zeros((pairs, 2)))


class PairPredictiveBoundaryTests(unittest.TestCase):
    def test_equal_in_sample_cost_persistent_ink_and_fold_noise_diverge(self):
        values = pair_inputs(pairs=2)
        values['difference'][:, 0, 0] = 5
        values['difference'][:6, 1, 0] = 5
        values['difference'][6:, 1, 0] = -5
        # An in-sample shared-profile cost alone gives the same boundary weight.
        difference = values['difference'][:, :, 0]-values['difference'][:, :, 1]
        np.testing.assert_array_equal(np.sum(difference**2, axis=(0, 2)), [900., 900.])
        actual = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.weights, [.01, 2.])
        np.testing.assert_allclose(actual.diagnostics['shared_heldout_sse'], 450.)
        np.testing.assert_allclose(actual.diagnostics['separate_heldout_sse'][0], 0., atol=1e-15)
        np.testing.assert_allclose(actual.diagnostics['separate_heldout_sse'][1], 1800., atol=1e-8)
        self.assertEqual(actual.report['reason_counts']['strengthened'], 1)

    def test_true_opaque_and_fractional_one_pixel_crossings_keep_their_boundaries(self):
        values = pair_inputs(pairs=2)
        background = np.array([65., 120., 75., 130., 80., 140., 135., 70., 145., 85., 150., 90.])
        values['background'][:] = background[:, None, None, None]
        values['difference'][:, 0, 0] = (100-background)[:, None]
        values['difference'][:, 1, 0] = .35*(100-background)[:, None]
        actual = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.weights, values['weights'])
        self.assertTrue(np.all(actual.diagnostics['separate_heldout_sse'] < 1e-6))
        self.assertTrue(np.all(actual.diagnostics['paired_loss_advantage'] < 0))
        self.assertTrue(np.isin(actual.diagnostics['reason'], [4, 5]).all())

    def test_original_binary_cut_can_remove_burst_without_filtering_persistent_one_pixel(self):
        values = pair_inputs(pairs=2)
        values['difference'][:, :, 0] = 5
        persistent = validate_pair_boundaries(**values)
        values['difference'][6:, :, 0] = -5
        burst = validate_pair_boundaries(**values)
        unaries = np.array([[[0., 10.], [1., 0.], [0., 10.]]])
        allowed = np.ones(unaries.shape, bool)
        costs = dict(unary=unaries, admissible=allowed, active=allowed.any(axis=-1))
        def labels(weights):
            return solve_occupancy_costs(dict(costs, weights=[weights[None], np.empty((0, 3))]))[0]
        np.testing.assert_array_equal(labels(values['weights']), [[0, 1, 0]])
        np.testing.assert_array_equal(labels(persistent.weights), [[0, 1, 0]])
        np.testing.assert_array_equal(labels(burst.weights), [[0, 0, 0]])
        # The same fixed endpoint domains and unaries are used for both cuts.
        # Weak artwork hidden in that burst can be erased, as tested below.
        np.testing.assert_array_equal(costs['unary'], unaries)
        np.testing.assert_array_equal(costs['admissible'], allowed)

    def test_both_directions_and_explicit_margins_are_required(self):
        values = pair_inputs()
        values['difference'][:6, 0, 0] = 5
        actual = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.weights, values['weights'])
        self.assertAlmostEqual(actual.diagnostics['paired_loss_advantage'][0, 0], 0.)
        self.assertGreater(actual.diagnostics['paired_loss_advantage'][0, 1], 0.)
        values['difference'][6:, 0, 0] = -5
        values['loss_margin'][:] = 1400
        np.testing.assert_array_equal(validate_pair_boundaries(**values).weights, values['weights'])
        values['loss_margin'] = None
        actual = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.weights, values['weights'])
        self.assertEqual(actual.report['reason_counts']['missing_margin'], 1)

    def test_unidentified_fold_extrapolation_cannot_destroy_a_true_opaque_boundary(self):
        values = pair_inputs()
        values['background'][:6] = 80
        values['background'][6:] = 120
        values['difference'][:, :, 0] = 100-values['background'][:, :, 0]
        actual = validate_pair_boundaries(**values)
        # Each training background is constant, so the arbitrary selected
        # separate-model coefficients extrapolate worse than the shared fit.
        self.assertTrue((actual.diagnostics['paired_loss_advantage'] > 0).all())
        self.assertTrue((actual.diagnostics['training_null_prediction_leakage'][..., 1]
            > actual.diagnostics['training_null_prediction_tolerance'][..., 1]).all())
        self.assertEqual(actual.report['reason_counts']['unidentifiable_heldout_prediction'], 1)
        np.testing.assert_array_equal(actual.weights, values['weights'])

    def test_domains_joint_coverage_and_existing_bonds_are_immutable_gates(self):
        values = pair_inputs(pairs=5)
        values['difference'][:6, :, 0] = 5
        values['difference'][6:, :, 0] = -5
        values['admissible'][0, 0, 0] = False
        values['admissible'][1, 1] = False
        values['weights'][2] = 0
        values['observed'][:6, 3, 0] = False
        values['observed'][:3, 3, 1] = False
        values['weights'][4] = values['maximum_weights'][4]
        before = {key: value.copy() for key, value in values.items()}
        actual = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.weights, values['weights'])
        np.testing.assert_array_equal(actual.diagnostics['reason'], [0, 0, 1, 3, 7])
        for key in values:
            np.testing.assert_array_equal(values[key], before[key])
        self.assertFalse(actual.weights.flags.writeable)
        self.assertFalse(actual.report['endpoint_domains_changed'])
        self.assertFalse(actual.report['endpoint_unaries_changed'])
        self.assertFalse(actual.report['maximum_weights_changed'])
        json.dumps(actual.report, allow_nan=False)

    def test_shared_scalar_and_separate_full_rank_source_model_oracles(self):
        rng = np.random.default_rng(8021)
        background = rng.uniform(25, 220, (36, 2, 3))
        alpha = np.array([.73, .28])
        color = np.array([[70., 190., 130.], [110., 30., 210.]])
        difference = alpha[None, :, None]*(color[None]-background)
        w = np.array([[1.4, .2, -.1], [.2, .9, .15], [-.1, .15, 1.1]])
        delta_b = background[:, 0]-background[:, 1]
        delta_d = difference[:, 0]-difference[:, 1]
        slope = sum(float(x@w@y) for x, y in zip(delta_b, delta_d))
        curvature = sum(float(x@w@x) for x in delta_b)
        expected_shared = np.clip(-slope/curvature, 0, 1)
        shared = _fit_shared(background, difference, w)
        self.assertAlmostEqual(shared, expected_shared, places=13)
        separate, gap, converged = _fit_separate(background, difference, w, shared, 1e-8)
        expected = np.r_[(alpha[0]*color[0]-alpha[1]*color[1])/255, alpha]
        np.testing.assert_allclose(separate, expected, atol=3e-7, rtol=0)
        self.assertTrue(converged)
        self.assertLessEqual(gap, 1e-8)
        common_loss, separate_loss = _losses(background, difference, w, shared, separate)
        independent_loss = sum(float((y+shared*x)@w@(y+shared*x)) for x, y in zip(delta_b, delta_d))
        self.assertAlmostEqual(common_loss, independent_loss, places=7)
        self.assertLess(separate_loss, 1e-6)

    def test_constrained_fit_vertex_certificate_matches_exhaustive_vertices(self):
        rng = np.random.default_rng(9203)
        for _ in range(5):
            b = rng.uniform(0, 255, (18, 2, 3))
            d = rng.normal(0, 200, b.shape)
            w = np.array([[1., .3, -.1], [.3, 1.2, .2], [-.1, .2, .8]])
            z, gap, converged = _fit_separate(b, d, w, _fit_shared(b, d, w), 1e-8)
            residual = z[:3]-z[3]*b[:, 0]/255+z[4]*b[:, 1]/255-(d[:, 0]-d[:, 1])/255
            gradient = np.r_[2*np.sum(residual@w, axis=0),
                -2*np.sum((b[:, 0]/255)*(residual@w)),
                2*np.sum((b[:, 1]/255)*(residual@w))]
            vertices = [np.r_[color, ai, aj] for ai, aj in product([0, 1], repeat=2)
                for color in product([-aj, ai], repeat=3)]
            minimum = min(float(gradient@vertex) for vertex in vertices)
            expected_gap = max(0., float(gradient@z-minimum))/len(b)
            self.assertAlmostEqual(gap, expected_gap, places=13)
            self.assertEqual(converged, gap <= 1e-8)
            self.assertTrue(np.all(z[:3] >= -z[4]))
            self.assertTrue(np.all(z[:3] <= z[3]))

    def test_stable_noise_and_weak_detail_aliases_prevent_a_safety_certificate(self):
        persistent = pair_inputs()
        persistent['difference'][:, 0, 0] = 5
        stable_noise = validate_pair_boundaries(**persistent)
        np.testing.assert_array_equal(stable_noise.weights, persistent['weights'])
        # Exactly those inputs describe either an opaque 105-code pixel or a
        # transparent pixel plus perfectly persistent, shared-BGR residual 5.
        burst = pair_inputs()
        burst['difference'][:6, 0, 0] = 5
        burst['difference'][6:, 0, 0] = -5
        weak_art = np.zeros_like(burst['difference'])
        weak_art[:, 0, 0] = .5
        residual = burst['difference']-weak_art
        np.testing.assert_array_equal(weak_art+residual, burst['difference'])
        indistinguishable = validate_pair_boundaries(**burst)
        np.testing.assert_array_equal(indistinguishable.weights, burst['maximum_weights'])
        for key in ('statistical_confidence_claimed', 'source_null_margin_calibrated_here',
                    'upstream_conditioner_cross_fitted', 'independent_observations_assumed', 'native_promoted'):
            self.assertFalse(indistinguishable.report[key])
        self.assertTrue(any('no-erasure' in value for value in indistinguishable.report['limitations']))

    def test_nonconverged_separate_fit_abstains_and_outputs_are_deterministic(self):
        values = pair_inputs()
        values['difference'][:6, 0, 0] = [4.17, 3.21, 2.89]
        values['difference'][6:, 0, 0] = [-3.79, -4.27, -2.36]
        first = validate_pair_boundaries(**values)
        second = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(first.weights, second.weights)
        np.testing.assert_array_equal(first.diagnostics['separate_normalized_vertex_gap'],
            second.diagnostics['separate_normalized_vertex_gap'])
        strict = validate_pair_boundaries(**values,
            config=PairPredictiveConfig(stationarity_tolerance=np.finfo(float).tiny))
        self.assertEqual(strict.report['reason_counts']['unresolved_separate_fit'], 1)
        np.testing.assert_array_equal(strict.weights, values['weights'])

    def test_missing_samples_are_excluded_and_empty_pair_set_is_supported(self):
        values = pair_inputs(count=14)
        values['difference'][:7, 0, 0] = 5
        values['difference'][7:, 0, 0] = -5
        values['observed'][[0, 7], 0, 0] = False
        values['background'][[0, 7], 0, 0] = np.nan
        values['difference'][[0, 7], 0, 0] = np.nan
        actual = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.diagnostics['joint_fold_views'], [[6, 6]])
        np.testing.assert_array_equal(actual.weights, [2.])
        empty = validate_pair_boundaries(**pair_inputs(pairs=0))
        self.assertEqual(empty.weights.shape, (0,))
        json.dumps(empty.report, allow_nan=False)

    def test_invalid_inputs_and_numpy_configuration_scalars(self):
        config = PairPredictiveConfig(minimum_fold_views=np.int64(3), maximum_pairs=np.int32(4),
            stationarity_tolerance=np.float32(1e-8))
        json.dumps(validate_pair_boundaries(**pair_inputs(), config=config).report, allow_nan=False)
        for options in ({'minimum_fold_views': True}, {'maximum_pairs': 0},
                        {'stationarity_tolerance': np.nan}, {'stationarity_tolerance': 0},
                        {'stationarity_tolerance': '0.01'}):
            with self.assertRaises(ValueError):
                PairPredictiveConfig(**options)
        variants = [dict(precision=np.zeros((3, 3))), dict(precision=np.eye(4)),
            dict(precision=np.array([[1., 1., 0.], [0., 1., 0.], [0., 0., 1.]])),
            dict(folds=np.zeros(12, bool)), dict(folds=np.full(12, 2)),
            dict(observed=np.ones((12, 1, 2))), dict(admissible=np.ones((1, 2, 2))),
            dict(weights=np.array([-1.])), dict(maximum_weights=np.array([.001])),
            dict(loss_margin=np.array([[0., -1.]])), dict(loss_margin=np.zeros((2, 2))),
            dict(loss_margin=np.zeros((1, 2), complex)),
            dict(background=np.full((12, 1, 2, 3), np.nan)),
            dict(background=np.full((12, 1, 2, 3), '0', dtype=object)),
            dict(difference=np.zeros((12, 1, 2, 3), complex))]
        for replacement in variants:
            with self.subTest(keys=list(replacement)):
                values = pair_inputs()
                values.update(replacement)
                with self.assertRaises(ValueError):
                    validate_pair_boundaries(**values)
        with self.assertRaises(ValueError):
            validate_pair_boundaries(**pair_inputs(pairs=2), config=PairPredictiveConfig(maximum_pairs=1))

    def test_precision_roundoff_is_symmetrized_without_changing_its_quadratic_metric(self):
        values = pair_inputs()
        values['difference'][:6, 0, 0] = 5
        values['difference'][6:, 0, 0] = -5
        values['precision'][0, 1] = 1e-13
        actual = validate_pair_boundaries(**values)
        values['precision'] = (values['precision']+values['precision'].T)/2
        symmetric = validate_pair_boundaries(**values)
        np.testing.assert_array_equal(actual.weights, symmetric.weights)
        np.testing.assert_array_equal(actual.diagnostics['paired_loss_advantage'],
            symmetric.diagnostics['paired_loss_advantage'])
        self.assertEqual(actual.report['precision_antisymmetric_maximum'], 1e-13)
        values['precision'][0, 1] += 1e-6
        with self.assertRaises(ValueError):
            validate_pair_boundaries(**values)


if __name__ == '__main__':
    unittest.main()
