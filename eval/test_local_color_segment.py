"""Fractional foreground-palette controls and indistinguishable-art negatives."""
from dataclasses import replace
from itertools import product
import json
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import minimize

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.inverse_drawing import CompositeObservation
from cadence.local_color_segment import (LocalColorSegmentConfig, _alpha_profile,
    _palette_hypotheses, donor_uncertainty_energy, fit_local_color_segment,
    fit_segment_profile, segment_quadratic)
from eval.test_occupancy_graph import fitted


def edge_control(*, segment=True, partial=.35, noise_slope=.2, background_slope=1.5, energy=.3, hidden=False):
    shape = (5, 7)
    first, middle, second = np.array([30., 65., 180.]), np.array([95., 55., 115.]), np.array([160., 45., 50.])
    colors = np.broadcast_to(first, (*shape, 3)).copy()
    colors[2, 4] = second
    colors[1, 3] = middle if segment else first
    colors[2, 3] = first+.3*(second-first)
    alpha = np.ones(shape)
    alpha[2, 3] = partial
    observations = []
    for index, t in enumerate(np.linspace(-1, 1, 12)):
        background = np.broadcast_to(np.array([110., 130., 90.])+t*np.array([45., -30., 35.]), (*shape, 3)).copy()
        background[2, 3] = np.array([70., 170., 100.])+background_slope*t
        image = alpha[..., None]*colors+(1-alpha[..., None])*background
        image[2, 3] += noise_slope*t
        visible = np.ones(shape, bool)
        if hidden:
            visible[2, 3] = False
        observations.append(CompositeObservation(index, 'art-a', index/24, image, background, np.eye(3), visible))
    baseline, calibration = fitted(observations)
    precision = np.asarray(baseline.report['covariance_metric']['precision'])
    def packets():
        for obs in observations:
            yield SimpleNamespace(original=obs, mean=np.zeros_like(obs.image),
                noise_energy=np.full(shape, energy), precision=precision)
    conditioned = fit_conditioned_drawing(packets, baseline, calibration)
    return conditioned, observations, alpha, colors


class LocalColorSegmentTests(unittest.TestCase):
    def test_triangle_profile_matches_independent_full_source_gls(self):
        rng = np.random.default_rng(828)
        for _ in range(15):
            q = rng.normal(size=(3, 3)); w = q.T@q+.5*np.eye(3)
            b = rng.uniform(20, 230, (8, 3)); d = rng.uniform(-15, 15, (8, 3))
            first, second = rng.uniform(0, 255, (2, 3))
            bm, dm = b.mean(0), d.mean(0)
            bc, dc = b-bm, d-dm
            quadratic = segment_quadratic(8, bm, dm, np.einsum('ni,ij,nj->', bc, w, bc),
                np.einsum('ni,ij,nj->', dc, w, dc), np.einsum('ni,ij,nj->', bc, w, dc), w, first, second)
            result = fit_segment_profile(quadratic, 1e8)
            def objective(z):
                residual = z[0]*first+z[1]*(second-first)-z[0]*b-d
                return np.einsum('ni,ij,nj->', residual, w, residual)/255**2
            oracle = minimize(objective, [.5, .25], bounds=[(0, 1)]*2,
                constraints=[{'type': 'ineq', 'fun': lambda z:z[0]-z[1]}], method='SLSQP',
                options=dict(ftol=1e-13, maxiter=500))
            self.assertTrue(oracle.success)
            self.assertAlmostEqual(result['cost']/255**2, oracle.fun, places=9)
            for a in np.linspace(0, 1, 5):
                cost, point = _alpha_profile(a, quadratic)
                self.assertAlmostEqual(cost/255**2, objective(point), places=10)

    def test_donor_box_expansion_bounds_every_sampled_uncertain_segment(self):
        rng = np.random.default_rng(61)
        q = rng.normal(size=(3, 3)); w = q.T@q+.3*np.eye(3)
        r0, r1 = np.array([1., 2., 3.]), np.array([4., .5, 2.])
        bound = donor_uncertainty_energy(9, w, r0, r1)
        for signs0, signs1 in product(product((-1, 1), repeat=3), repeat=2):
            for fraction in np.linspace(0, 1, 5):
                error = (1-fraction)*r0*signs0+fraction*r1*signs1
                self.assertLessEqual(np.sqrt(9*error@w@error), bound+1e-12)

    def test_unobserved_palette_bridge_is_not_manufactured(self):
        config = LocalColorSegmentConfig()
        colors = np.array([[0., 20., 200.], [200., 20., 0.]])
        points = _palette_hypotheses(np.arange(2), colors, np.zeros_like(colors), config)
        self.assertTrue(all(a == b for a, b, _ in points))
        colors = np.vstack((colors, colors.mean(0)))
        with_bridge = _palette_hypotheses(np.arange(3), colors, np.zeros_like(colors), config)
        self.assertIn((0, 1, 2), with_bridge)

    def test_radial_color_segment_retains_broad_alpha_ambiguity(self):
        quadratic = segment_quadratic(8, np.full(3, 100.), np.full(3, -10.), 0., 0., 0.,
                                      np.eye(3), np.zeros(3), np.full(3, 80.))
        profile = fit_segment_profile(quadratic, .01)
        self.assertEqual(profile['status'], 'compatible')
        self.assertLessEqual(profile['interval'][0], .1)
        self.assertGreaterEqual(profile['interval'][1], .5)
        for alpha in np.linspace(.1, .5, 9):
            self.assertLessEqual(_alpha_profile(alpha, quadratic)[0], .01)

    def test_weak_background_fractional_edge_uses_color_segment_not_neighbor_alpha(self):
        conditioned, _, alpha, colors = edge_control()
        actual = fit_local_color_segment(conditioned)
        reason = actual.diagnostics['reasons'][2, 3]
        self.assertEqual(reason, actual.report['reason_codes']['accepted'], actual.report['reason_counts'])
        self.assertLess(abs(float(actual.drawing.alpha[2, 3])-alpha[2, 3]), .01)
        self.assertGreater(abs(float(conditioned.baseline.alpha[2, 3])-alpha[2, 3]), .05)
        np.testing.assert_allclose(actual.drawing.premultiplied[2, 3], alpha[2, 3]*colors[2, 3], atol=.5)
        self.assertFalse(actual.report['neighboring_alpha_copied'])
        self.assertTrue(actual.report['all_emitted_source_caps_passed'])
        np.testing.assert_array_equal(actual.drawing.supported, conditioned.baseline.supported)
        self.assertIs(actual.baseline, conditioned.baseline)
        json.dumps(actual.report, allow_nan=False)

    def test_two_palette_step_without_intermediate_witness_abstains(self):
        conditioned, _, _, _ = edge_control(segment=False)
        actual = fit_local_color_segment(conditioned)
        self.assertNotEqual(actual.diagnostics['reasons'][2, 3], actual.report['reason_codes']['accepted'])
        self.assertEqual(actual.drawing.alpha[2, 3], conditioned.baseline.alpha[2, 3])

    def test_strong_one_pixel_opaque_palette_is_preserved_exactly(self):
        conditioned, _, _, _ = edge_control()
        actual = fit_local_color_segment(conditioned)
        # This differently colored 1px donor is surrounded by another palette.
        np.testing.assert_array_equal(actual.drawing.premultiplied[2, 4], conditioned.baseline.premultiplied[2, 4])
        self.assertEqual(actual.drawing.alpha[2, 4], conditioned.baseline.alpha[2, 4])
        self.assertEqual(actual.diagnostics['reasons'][2, 4], actual.report['reason_codes']['strong_opaque_retained'])

    def test_missing_support_and_null_ambiguity_do_not_gain_palette_inference(self):
        hidden, _, _, _ = edge_control(hidden=True)
        actual = fit_local_color_segment(hidden)
        self.assertFalse(actual.drawing.supported[2, 3])
        np.testing.assert_array_equal(actual.drawing.premultiplied[2, 3], hidden.baseline.premultiplied[2, 3])
        null, _, _, _ = edge_control(partial=0, noise_slope=0)
        actual = fit_local_color_segment(null)
        self.assertEqual(actual.diagnostics['reasons'][2, 3], actual.report['reason_codes']['null_compatible'])
        self.assertEqual(actual.drawing.alpha[2, 3], null.baseline.alpha[2, 3])

    def test_unrepresented_partial_palette_is_indistinguishable_within_source_budget(self):
        conditioned, observations, _, colors = edge_control()
        actual = fit_local_color_segment(conditioned)
        # Another physical alpha and palette explains these same observations
        # within the source allowance, but that palette is absent from donors.
        alternative_alpha = .38
        mean_b = np.mean([o.background[2, 3] for o in observations], axis=0)
        mean_i = np.mean([o.image[2, 3] for o in observations], axis=0)
        alternative_p = mean_i-(1-alternative_alpha)*mean_b
        self.assertTrue(np.all((alternative_p >= 0) & (alternative_p <= 255*alternative_alpha)))
        residual = np.asarray([o.image[2, 3]-(alternative_p+(1-alternative_alpha)*o.background[2, 3]) for o in observations])
        precision = conditioned.stats['precision']
        cost = np.einsum('ni,ij,nj->', residual, precision, residual)
        self.assertLessEqual(cost, actual.diagnostics['source_ceiling'][2, 3])
        query = np.array([230., 20., 240.])
        prediction = actual.drawing.premultiplied[2, 3]+(1-actual.drawing.alpha[2, 3])*query
        alternative = alternative_p+(1-alternative_alpha)*query
        self.assertGreater(float(np.max(np.abs(prediction-alternative))), 4)
        self.assertEqual(actual.diagnostics['reasons'][2, 3], actual.report['reason_codes']['accepted'])
        self.assertTrue(any('camouflaged' in text for text in actual.report['limitations']))

    def test_subcode_background_excitation_remains_unsupported_without_promotion(self):
        conditioned, _, _, _ = edge_control(background_slope=.1, noise_slope=.06)
        actual = fit_local_color_segment(conditioned)
        self.assertFalse(actual.drawing.supported[2, 3])
        self.assertEqual(actual.diagnostics['reasons'][2, 3], actual.report['reason_codes']['unsupported'])

    def test_zero_noise_original_object_and_config_validation(self):
        conditioned, _, _, _ = edge_control(energy=0, noise_slope=0)
        actual = fit_local_color_segment(conditioned)
        self.assertIs(actual.drawing, conditioned.baseline)
        json.dumps(actual.report, allow_nan=False)
        for value in (0, -1, np.inf, np.nan, True):
            with self.assertRaises(ValueError):
                LocalColorSegmentConfig(allowance_factor=value)
        self.assertEqual(LocalColorSegmentConfig(radius=np.int64(3)).radius, 3)
        with self.assertRaises(ValueError):
            fit_local_color_segment(conditioned, LocalColorSegmentConfig(maximum_pixels=1))


if __name__ == '__main__':
    unittest.main()
