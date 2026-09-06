"""Fixed prior energy oracles plus strong-detail and ambiguity controls."""
from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.endpoint_complexity_prior import EndpointComplexityConfig, fit_endpoint_complexity_prior
from cadence.inverse_drawing import CompositeObservation
from eval.test_occupancy_graph import fitted


def conditioned(alpha, color, temporal_background, *, noise=None, energy=.3):
    alpha, color = np.asarray(alpha, float), np.asarray(color, float)
    t = np.asarray(temporal_background)
    b = np.broadcast_to(t[:, None, None, None], (len(t), *alpha.shape, 3)).copy()
    images = alpha[None, ..., None]*color+(1-alpha[None, ..., None])*b
    if noise is not None:
        images += noise
    obs = [CompositeObservation(i, 'a', i/24, images[i].astype(np.float32), b[i].astype(np.float32),
        np.eye(3), np.ones(alpha.shape, bool)) for i in range(len(t))]
    baseline, calibration = fitted(obs)
    w = np.asarray(baseline.report['covariance_metric']['precision'])
    def packets():
        for o in obs:
            yield SimpleNamespace(original=o, mean=np.zeros_like(o.image),
                noise_energy=np.full(alpha.shape, energy), precision=w)
    return fit_conditioned_drawing(packets, baseline, calibration)


class EndpointComplexityPriorTests(unittest.TestCase):
    def test_free_opaque_color_charge_removes_a_noise_fitted_flat_patch(self):
        original = conditioned(np.zeros((3, 3)), np.zeros((3, 3, 3)),
            120+np.linspace(-.1, .1, 8), noise=.15)
        self.assertTrue((original.state == 1).all())
        actual = fit_endpoint_complexity_prior(original)
        self.assertTrue((actual.state == 0).all())
        self.assertIs(actual.baseline, original.baseline)
        self.assertIs(actual.stats, original.stats)
        np.testing.assert_allclose(actual.diagnostics['complexity_charge'], .6)
        np.testing.assert_allclose(actual.diagnostics['penalized_endpoint_sse'][..., 0],
            original.diagnostics['endpoint_sse'][..., 0])
        np.testing.assert_allclose(actual.diagnostics['penalized_endpoint_sse'][..., 1],
            original.diagnostics['endpoint_sse'][..., 1]+.6)
        self.assertFalse(actual.report['endpoint_complexity_prior']['opacity_certainty_claimed'])

    def test_extra_alpha_profile_allowance_reopens_a_noise_forbidden_opaque_endpoint(self):
        t = np.linspace(-1, 1, 8)
        noise = np.zeros((8, 3, 3, 3))
        noise[:, 1, 1] = .2*t[:, None]
        original = conditioned(np.ones((3, 3)), np.full((3, 3, 3), 80.), 120+t, noise=noise, energy=.15)
        self.assertEqual(original.state[1, 1], 2)
        self.assertAlmostEqual(float(original.baseline.alpha[1, 1]), .8, places=4)
        self.assertFalse(original.diagnostics['admissible'][1, 1, 1])
        actual = fit_endpoint_complexity_prior(original)
        self.assertEqual(actual.state[1, 1], 1)
        self.assertEqual(actual.drawing.alpha[1, 1], 1)
        self.assertGreater(actual.report['endpoint_complexity_prior']['selected_outside_original_domain'], 0)
        excess = actual.diagnostics['raw_endpoint_excess'][1, 1, 1]
        self.assertGreater(excess, original.diagnostics['allowance'][1, 1])
        self.assertLessEqual(excess, actual.diagnostics['effective_endpoint_allowance'][1, 1, 1])

    def test_new_graph_matches_direct_raw_cost_plus_charge_and_exhaustive_energy(self):
        alpha = np.array([[0., .15, 1.], [0., .4, 1.]])
        original = conditioned(alpha, np.full((2, 3, 3), 100.), 120+np.linspace(-1, 1, 8))
        actual = fit_endpoint_complexity_prior(original)
        d = actual.diagnostics
        active = d['active']
        positions = list(zip(*np.nonzero(active)))
        minimum = np.inf
        for choices in product((0, 1), repeat=len(positions)):
            labels = np.zeros(active.shape, int)
            valid = True
            for position, choice in zip(positions, choices):
                labels[position] = choice
                valid &= d['admissible'][position][choice]
            if not valid:
                continue
            raw = sum(d['endpoint_sse'][p][v] for p, v in zip(positions, choices))
            charge = sum(d['complexity_charge'][p]*v for p, v in zip(positions, choices))
            boundary = (d['horizontal_weight']*(labels[:, :-1] != labels[:, 1:])).sum()
            boundary += (d['vertical_weight']*(labels[:-1] != labels[1:])).sum()
            minimum = min(minimum, raw+charge+boundary)
        report = actual.report['endpoint_complexity_prior']
        self.assertAlmostEqual(report['raw_plus_prior_and_boundary_energy'], minimum, places=9)
        self.assertAlmostEqual(actual.report['solver']['total_energy']+report['subtracted_unary_offset'], minimum, places=9)
        for state in (0, 1):
            chosen = actual.state == state
            self.assertTrue(np.all(d['raw_endpoint_excess'][..., state][chosen]
                <= d['effective_endpoint_allowance'][..., state][chosen]+d['arithmetic_allowance'][chosen]))
        json.dumps(actual.report, allow_nan=False)

    def test_strong_isolated_one_pixel_and_strong_fractional_edge_survive(self):
        alpha = np.zeros((5, 6))
        alpha[2, 2], alpha[2, 3] = 1, .35
        original = conditioned(alpha, np.full((5, 6, 3), 20.), np.linspace(40, 180, 8))
        actual = fit_endpoint_complexity_prior(original)
        self.assertEqual(actual.state[2, 2], 1)
        self.assertEqual(actual.state[2, 3], 2)
        self.assertEqual(actual.drawing.alpha[2, 3], original.baseline.alpha[2, 3])
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(actual.drawing, name), getattr(original.drawing, name))

    def test_weak_partial_and_camouflaged_opaque_remain_explicit_failure_controls(self):
        background = 120+np.linspace(-.1, .1, 8)
        weak = conditioned(np.full((3, 3), .1), np.full((3, 3, 3), 120.), background)
        actual = fit_endpoint_complexity_prior(weak)
        self.assertTrue((actual.state == 0).all())
        self.assertTrue((actual.drawing.alpha == 0).all())
        # Exactly these inputs can also be an opaque 120-code drawing plus
        # the .9*(B-120) residual. The prior cannot distinguish that explanation.
        report = actual.report['endpoint_complexity_prior']
        self.assertFalse(report['opacity_certainty_claimed'])
        self.assertFalse(report['calibrated_probability_bound'])
        self.assertTrue(any('camouflaged' in text for text in report['limitations']))

    def test_average_energy_charge_does_not_claim_to_fix_fully_correlated_nuisance(self):
        original = conditioned(np.zeros((3, 3)), np.zeros((3, 3, 3)),
            120+np.linspace(-.1, .1, 8), noise=1., energy=12.)
        actual = fit_endpoint_complexity_prior(original)
        # With n=8 and an observed common residual 1 inside a +/-2 calibration,
        # the declared charge can still prefer transparency. At common 2 the
        # O(n) fitted-mean benefit exceeds the O(1) average-energy charge.
        second = conditioned(np.zeros((3, 3)), np.zeros((3, 3, 3)),
            120+np.linspace(-.1, .1, 8), noise=2., energy=12.)
        still_wrong = fit_endpoint_complexity_prior(second)
        self.assertTrue((still_wrong.state == 1).all())
        self.assertFalse(actual.report['endpoint_complexity_prior']['iid_samples_assumed'])

    def test_zero_factor_zero_energy_and_invalid_inputs(self):
        original = conditioned(np.full((2, 3), .4), np.full((2, 3, 3), 80.), np.linspace(40, 160, 8))
        self.assertIs(fit_endpoint_complexity_prior(original, EndpointComplexityConfig(0)), original)
        clean = conditioned(np.full((2, 3), .4), np.full((2, 3, 3), 80.), np.linspace(40, 160, 8), energy=0)
        self.assertIs(fit_endpoint_complexity_prior(clean), clean)
        for value in (-1, True, np.nan, np.inf, '2'):
            with self.assertRaises(ValueError):
                EndpointComplexityConfig(value)
        with self.assertRaises(ValueError):
            fit_endpoint_complexity_prior(None)
        self.assertEqual(EndpointComplexityConfig(np.float32(2)).complexity_factor, 2.)


if __name__ == '__main__':
    unittest.main()
