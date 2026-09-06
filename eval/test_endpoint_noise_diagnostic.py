"""Independent endpoint-noise identities and existing v10 failure controls."""
import json
import unittest

import numpy as np

from cadence.endpoint_noise_diagnostic import NoiseTrajectoryControls, diagnose_endpoint_noise
from cadence.occupancy_graph import (build_occupancy_costs, collect_occupancy_statistics,
                                     fit_occupancy_drawing)
from cadence.inverse_drawing import CompositeObservation
from eval.test_occupancy_graph import fitted


def control(residuals):
    return NoiseTrajectoryControls(residuals, tuple(range(residuals.shape[1])),
        'analytic independent background-null calibration paths; no target alpha supplied')


def observations(images, backgrounds):
    return [CompositeObservation(i, 'a', i/24, images[i].astype(np.float32),
        backgrounds[i].astype(np.float32), np.eye(3), np.ones(images.shape[1:3], bool))
        for i in range(len(images))]


class EndpointNoiseDiagnosticTests(unittest.TestCase):
    def test_exact_endpoint_identity_with_correlated_channels_and_nonzero_mean(self):
        rng = np.random.default_rng(93)
        b = rng.uniform(60, 160, (8, 3))
        e = rng.normal(size=(12, 8, 3))+np.array([2., -1., 3.])
        a = rng.normal(size=(3, 3))
        w = a.T@a+.5*np.eye(3)
        report = diagnose_endpoint_noise(b+e[0], b, control(e), source_ids=range(8), precision=w)
        gains = []
        for path in e:
            image = b+path
            zero = sum(x@w@x for x in path)
            one = sum(x@w@x for x in image-image.mean(axis=0))
            gains.append(zero-one)
        self.assertAlmostEqual(report['opaque_advantage'], gains[0], places=8)
        self.assertAlmostEqual(report['transparent_null_opaque_advantage']['mean'], np.mean(gains), places=8)
        self.assertAlmostEqual(report['transparent_null_opaque_advantage']['maximum'], max(gains), places=8)
        json.dumps(report, allow_nan=False)

    def test_equal_marginal_covariance_does_not_imply_equal_temporal_optimism(self):
        n = 8
        b = np.full((n, 3), 120.)
        # Complete sign enumeration gives exact independent and shared moments,
        # without Monte Carlo tolerances or a fitted temporal model.
        signs = np.array([[1 if bits & (1 << t) else -1 for t in range(n)] for bits in range(2**n)])
        independent = np.repeat(signs[..., None], 3, axis=-1)
        shared = np.repeat(np.array([-1., 1.])[:, None, None], n, axis=1)*np.ones((1, 1, 3))
        a = diagnose_endpoint_noise(b+1, b, control(independent), source_ids=range(n), precision=np.eye(3))
        c = diagnose_endpoint_noise(b+1, b, control(shared), source_ids=range(n), precision=np.eye(3))
        self.assertEqual(a['fitted_mean_nuisance_gain']['mean'], 3.)
        self.assertEqual(c['fitted_mean_nuisance_gain']['mean'], 3*n)
        self.assertFalse(c['source_advantage_above_empirical_null_max'])
        self.assertIsNone(c['controls']['independent_observation_count'])

    def test_existing_graph_can_prefer_opaque_for_transparency_with_shared_noise(self):
        n = 8
        t = np.linspace(-.1, .1, n)
        b = np.broadcast_to((120+t)[:, None, None, None], (n, 3, 3, 3)).copy()
        image = b+1
        obs = observations(image, b)
        # Match per-frame variance from a +/-2 null-path calibration. The tested
        # common +1 residual is inside that envelope, not a truth-supplied seed.
        baseline, calibration = fitted(obs, np.full((3, 3), 4.))
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, calibration)
        stats = collect_occupancy_statistics(lambda: iter(obs), baseline, calibration)
        costs = build_occupancy_costs(stats, baseline)
        self.assertTrue((result.state == 1).all())
        paths = np.broadcast_to(np.array([-2., 2.])[:, None, None], (2, n, 3))
        report = diagnose_endpoint_noise(image[:, 1, 1], b[:, 1, 1], control(paths),
            source_ids=range(n), precision=stats['precision'])
        np.testing.assert_allclose([report['transparent_sse'], report['opaque_sse']],
            costs['endpoint_sse'][1, 1], rtol=1e-5, atol=1e-7)
        self.assertGreater(report['opaque_advantage'], 0)
        self.assertFalse(report['source_advantage_above_empirical_null_max'])
        self.assertIsNone(report['opacity_decision'])

    def test_opaque_coat_noise_projection_creates_continuous_speckle(self):
        n = 8
        t = np.linspace(-1, 1, n)
        b = np.broadcast_to((120+t)[:, None, None, None], (n, 3, 3, 3)).copy()
        image = np.full_like(b, 80.)
        image[:, 1, 1] += .6*t[:, None]
        obs = observations(image, b)
        baseline, calibration = fitted(obs, np.full((3, 3), np.mean((.6*t)**2)))
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, calibration)
        self.assertEqual(result.state[1, 1], 2)
        self.assertAlmostEqual(float(result.drawing.alpha[1, 1]), .4, places=4)
        self.assertTrue((result.drawing.alpha[np.indices((3, 3)).sum(axis=0) == 0] == 1).all())
        paths = np.stack((-.6*t, .6*t))[:, :, None]*np.ones((1, 1, 3))
        stats = collect_occupancy_statistics(lambda: iter(obs), baseline, calibration)
        report = diagnose_endpoint_noise(image[:, 1, 1], b[:, 1, 1], control(paths),
            source_ids=range(n), precision=stats['precision'])
        self.assertAlmostEqual(report['alpha_profile']['relaxed_alpha'], .4, places=10)
        self.assertAlmostEqual(report['alpha_profile']['opaque_null_alpha_drop']['maximum'], .6, places=10)

    def test_strong_single_pixel_and_fractional_edge_are_not_reclassified(self):
        n = 8
        b = np.tile(np.linspace(40, 180, n)[:, None], (1, 3))
        paths = np.repeat(np.array([-1., 1.])[:, None, None], n, axis=1)*np.ones((1, 1, 3))
        for alpha in (1., .35):
            image = alpha*20+(1-alpha)*b
            report = diagnose_endpoint_noise(image, b, control(paths), source_ids=range(n), precision=np.eye(3))
            self.assertAlmostEqual(report['alpha_profile']['relaxed_alpha'], alpha, places=12)
            self.assertIsNone(report['opacity_decision'])
        self.assertTrue(diagnose_endpoint_noise(np.full_like(b, 20), b, control(paths),
            source_ids=range(n), precision=np.eye(3))['source_advantage_above_empirical_null_max'])
        alpha = np.zeros((3, 5))
        alpha[1, 1], alpha[1, 2] = 1., .35
        background = np.broadcast_to(b[:, None, None], (n, 3, 5, 3)).copy()
        images = alpha[None, ..., None]*20+(1-alpha[None, ..., None])*background
        obs = observations(images, background)
        baseline, noise = fitted(obs, np.ones((3, 3)))
        result = fit_occupancy_drawing(lambda: iter(obs), baseline, noise)
        self.assertEqual(result.state[1, 1], 1)
        self.assertEqual(result.state[1, 2], 2)
        self.assertAlmostEqual(float(result.drawing.alpha[1, 2]), .35, places=6)

    def test_same_source_can_be_transparent_or_opaque_with_different_nuisance(self):
        b = np.full((8, 3), 120.)
        image = np.full_like(b, 121.)
        paths = np.stack((-np.ones_like(b), np.ones_like(b)))
        report = diagnose_endpoint_noise(image, b, control(paths), source_ids=range(8), precision=np.eye(3))
        self.assertIsNone(report['alpha_profile']['relaxed_alpha'])
        self.assertIsNone(report['opacity_decision'])
        self.assertFalse(report['source_advantage_above_empirical_null_max'])

    def test_controls_are_immutable_and_malformed_or_misaligned_inputs_refused(self):
        paths = np.zeros((2, 8, 3))
        c = control(paths)
        paths[:] = 7
        self.assertFalse(c.residuals.any())
        with self.assertRaises(ValueError):
            c.residuals.setflags(write=True)
        b = np.full((8, 3), 120.)
        for kw in ({'source_ids': range(1, 9), 'precision': np.eye(3)},
                   {'source_ids': range(8), 'precision': np.diag([1, 1, 0])}):
            with self.assertRaises(ValueError):
                diagnose_endpoint_noise(b, b, c, **kw)
        with self.assertRaises(ValueError):
            NoiseTrajectoryControls(np.zeros((2, 8, 2)), tuple(range(8)), 'bad channels')
        with self.assertRaises(ValueError):
            NoiseTrajectoryControls(np.zeros((1, 8, 3)), tuple(range(8)), 'one path')


if __name__ == '__main__':
    unittest.main()
