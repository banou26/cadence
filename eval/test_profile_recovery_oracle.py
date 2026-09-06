"""Independent source-identical ambiguity and emitted-cost controls."""
import unittest

import numpy as np

from cadence.endpoint_complexity_prior import fit_endpoint_complexity_prior
from cadence.inverse_drawing import CompositeObservation, InverseDrawing
from cadence.occupancy_graph import _fingerprint
from eval.test_endpoint_complexity_prior import conditioned


class ProfileRecoveryIndependentTests(unittest.TestCase):
    def test_disconnected_tied_component_keeps_incoming_with_current_cut_backend(self):
        from cadence.occupancy_graph import solve_occupancy_costs
        from cadence.profile_recovery import direct_energy, expansion_costs

        alpha = np.ones((1, 3))
        proposed = np.full((1, 3), .5)
        eligible = np.ones((1, 3), bool)
        keep = np.array([[2., 1., 0.]])
        profile = np.array([[1., 0., 1.]])
        horizontal = np.array([[0., 4.]])
        vertical = np.empty((0, 3))
        costs, _ = expansion_costs(alpha, proposed, eligible, keep, profile, horizontal, vertical)
        labels, _ = solve_occupancy_costs(costs)
        # First component strictly improves. In the second, both uniform
        # assignments tie; mixed assignments pay a positive boundary cost.
        np.testing.assert_array_equal(labels, [[1, 0, 0]])
        chosen = labels.astype(bool)
        current_energy = direct_energy(alpha, eligible, np.zeros_like(chosen),
                                       keep, profile, horizontal, vertical)
        recovered = np.where(chosen, proposed, alpha)
        self.assertEqual(direct_energy(recovered, eligible, chosen, keep, profile,
                                       horizontal, vertical), current_energy-1)

    def test_source_identical_opaque_grain_and_fractional_material_are_not_distinguishable(self):
        from cadence.profile_recovery import recover_continuous_profile

        backgrounds = np.array([196.] + [200.] * 15)
        fractional_alpha = .75
        fractional_color = 80.
        opaque_color = 110.
        images = fractional_alpha * fractional_color + (1-fractional_alpha) * backgrounds
        grain = images-opaque_color
        np.testing.assert_array_equal(grain, [-1.] + [0.] * 15)
        fractional_sources, opaque_sources = [], []
        for index, background in enumerate(backgrounds):
            b = np.full((1, 1, 3), background, np.float32)
            visible = np.ones((1, 1), bool)
            first = np.full_like(b, fractional_alpha*fractional_color+(1-fractional_alpha)*background)
            second = np.full_like(b, opaque_color+grain[index])
            np.testing.assert_array_equal(first, second)
            fractional_sources.append(CompositeObservation(index, 'a', index/24, first, b,
                                                           np.eye(3), visible))
            opaque_sources.append(CompositeObservation(index, 'a', index/24, second, b,
                                                       np.eye(3), visible))
        self.assertEqual([_fingerprint(o) for o in fractional_sources],
                         [_fingerprint(o) for o in opaque_sources])
        # The same analytic nuisance scale is supplied for either explanation.
        # It is a declared control, not estimated IID variance or a truth input.
        original = conditioned(np.array([[fractional_alpha]]), np.full((1, 1, 3), fractional_color),
                               backgrounds, energy=.75)
        current = fit_endpoint_complexity_prior(original)
        self.assertEqual(current.state[0, 0], 1)
        self.assertTrue(current.diagnostics['admissible'][0, 0, 1])
        self.assertLess(current.diagnostics['penalized_continuous_sse'][0, 0],
                        current.diagnostics['penalized_endpoint_sse'][0, 0, 1])
        actual = recover_continuous_profile(current.drawing, current.baseline,
                                           current.drawing, current.diagnostics, current.state,
                                           precision=current.stats['precision'])
        self.assertEqual(actual.state[0, 0], 4)
        self.assertAlmostEqual(float(actual.drawing.alpha[0, 0]), fractional_alpha, places=6)
        np.testing.assert_array_equal(actual.drawing.premultiplied, current.baseline.premultiplied)
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(actual.drawing, name), getattr(current.drawing, name))
        # Evaluation only: exact same sources imply opposite unseen-context
        # preferences. A better prior objective cannot certify material truth.
        query_background = 40.
        proposed = actual.drawing.premultiplied+(1-actual.drawing.alpha[..., None])*query_background
        old = current.drawing.premultiplied+(1-current.drawing.alpha[..., None])*query_background
        fractional_truth = fractional_alpha*fractional_color+(1-fractional_alpha)*query_background
        self.assertLess(float(np.abs(proposed-fractional_truth).max()), 1e-4)
        self.assertGreater(float(np.abs(proposed-opaque_color).max()), 30.)
        self.assertLess(float(np.abs(old-opaque_color).max()), .1)

    def test_float32_allowance_bounds_direct_source_cost_with_correlated_precision(self):
        from cadence.profile_recovery import source_storage_allowance

        rng = np.random.default_rng(170517)
        count, shape = 23, (2, 3)
        alpha = np.array([[1/3, .75, 1.], [0., 1e-44, .513872091]])
        color = rng.uniform(0, 255, (*shape, 3))
        color[0, 0, 0], color[0, 0, 1] = 0, 255
        premultiplied = alpha[..., None]*color
        background = rng.uniform(0, 255, (count, *shape, 3)).astype(np.float32).astype(float)
        noise = rng.normal(0, .3, (count, *shape, 1))
        image = (premultiplied+(1-alpha[..., None])*background+noise).astype(np.float32).astype(float)
        drawing = InverseDrawing('a', premultiplied.astype(np.float32), alpha.astype(np.float32),
            np.ones(shape, bool), np.full(shape, count, np.int64), np.ones(shape, np.float32),
            True, {})
        old_residual = premultiplied+(1-alpha[..., None])*background-image
        stored_residual = (drawing.premultiplied.astype(float)
            +(1-drawing.alpha.astype(float)[..., None])*background-image)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        metrics = (np.eye(3), (q*np.array([2.97, .029, .001]))@q.T)
        for precision in metrics:
            old_cost = np.einsum('thwc,cd,thwd->hw', old_residual, precision, old_residual)
            stored_cost = np.einsum('thwc,cd,thwd->hw', stored_residual, precision, stored_residual)
            allowance = source_storage_allowance(drawing, old_cost, precision)
            self.assertEqual(allowance.shape, shape)
            self.assertTrue(np.isfinite(allowance).all())
            self.assertTrue((allowance >= 0).all())
            self.assertTrue(np.all(stored_cost <= old_cost+allowance+1e-12))
            perturbation = stored_residual-old_residual
            exact_delta_squared = np.einsum('thwc,cd,thwd->hw', perturbation, precision, perturbation)
            direct_bound = 2*np.sqrt(old_cost*exact_delta_squared)+exact_delta_squared
            self.assertTrue(np.all(allowance+1e-12 >= direct_bound))


if __name__ == '__main__':
    unittest.main()
