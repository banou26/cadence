"""Independent physical-QP and model-limit checks for channel-weighted fitting."""
from dataclasses import replace
import gc
import json
import unittest
import weakref

import cv2
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from cadence.covariance_integer_drawing import (
    CovarianceIntegerConfig, _solve_blocks, fit_covariance_integer_drawing,
)
from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig, _readonly
from cadence.noise_calibration import NoiseCalibration
from eval.test_integer_drawing import fixture


def calibration(covariance):
    covariance = np.asarray(covariance, np.float64)
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0))
    return NoiseCalibration(_readonly(covariance), _readonly(sigma), float(np.sqrt(np.mean(sigma**2))),
                            True, 'independently supplied test covariance', {}, {}, {})


class CovarianceIntegerTests(unittest.TestCase):
    def test_isotropic_and_zero_covariance_preserve_exact_baseline(self):
        observations, alpha, _, _ = fixture(noise=1.7)
        for covariance in (np.zeros((3, 3)), np.eye(3)*2):
            for iterations in (1, 1000):
                config = InverseConfig(iterations=iterations)
                baseline = fit_integer_drawing(observations, alpha.shape, config=config)
                result = fit_covariance_integer_drawing(observations, alpha.shape, config=config,
                                                        noise_calibration=calibration(covariance))
                for name in ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio'):
                    np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))
                self.assertEqual(result.report['solver'], baseline.report['solver'])
                self.assertFalse(result.report['covariance_metric']['active'])

    def test_exact_faces_match_independent_scipy_constrained_quadratics(self):
        rng = np.random.default_rng(8329)
        constraint = LinearConstraint(np.c_[np.eye(3), -np.ones(3)], -np.inf, 0)
        for index in range(30):
            matrix = rng.normal(size=(3, 3))
            precision = matrix.T@matrix + .05*np.eye(3)
            precision *= 3/np.trace(precision)
            background = rng.uniform(.05, .95, (7, 3))
            delta = rng.uniform(-.65, .65, (7, 3))
            mb, md = background.mean(axis=0), delta.mean(axis=0)
            db, dd = background-mb, delta-md
            vb = np.einsum('ni,ij,nj->', db, precision, db)
            vd = np.einsum('ni,ij,nj->', dd, precision, dd)
            cov = np.einsum('ni,ij,nj->', db, precision, dd)
            label, opaque = (2., 1.) if index % 2 else (0., 0.)
            alpha, colors, loss = _solve_blocks(np.array([7]), mb[None], md[None], np.array([vb]),
                np.array([vd]), np.array([cov]), np.array([label]), np.array([opaque]), precision)

            def objective(x):
                residual = x[:3]-background*x[3]-delta
                weighted = residual@precision
                value = .5*(np.sum(residual*weighted)+label*x[3]**2-2*opaque*x[3]+opaque)
                gradient = np.r_[weighted.sum(axis=0), -np.sum(weighted*background)+label*x[3]-opaque]
                return value, gradient

            oracle = minimize(objective, [.2, .3, .4, .7], jac=True, method='SLSQP',
                bounds=Bounds(np.zeros(4), np.ones(4)), constraints=[constraint],
                options={'ftol': 1e-12, 'maxiter': 500})
            self.assertTrue(oracle.success, oracle.message)
            actual = np.r_[colors[0], alpha[0]]
            self.assertAlmostEqual(objective(actual)[0], oracle.fun, delta=2e-10)
            self.assertAlmostEqual(loss[0], 2*objective(actual)[0], delta=1e-12)
            self.assertTrue(np.all(colors >= 0))
            self.assertTrue(np.all(colors <= alpha[:, None]))

    def test_weighted_fit_preserves_support_missing_data_and_inputs(self):
        observations, alpha, _, hidden = fixture(noise=1.7, hidden=True)
        copies = [(o.image.copy(), o.background.copy()) for o in observations]
        baseline = fit_integer_drawing(observations, alpha.shape)
        result = fit_covariance_integer_drawing(observations, alpha.shape,
            noise_calibration=calibration(np.full((3, 3), 2.89)))
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))
        self.assertFalse(result.supported[hidden].any())
        self.assertFalse(result.alpha[hidden].any())
        self.assertFalse(result.premultiplied[hidden].any())
        self.assertTrue(result.report['solver']['converged'])
        self.assertLess(result.report['solver']['stationarity_maximum'], 1e-10)
        self.assertEqual(result.report['global_observability'], baseline.report['global_observability'])
        json.dumps(result.report, allow_nan=False)
        for observation, (image, background) in zip(observations, copies):
            np.testing.assert_array_equal(observation.image, image)
            np.testing.assert_array_equal(observation.background, background)

    def test_off_diagonal_color_projection_is_not_channelwise_clipping(self):
        precision = np.array([[1., .8, 0], [.8, 1., 0], [0, 0, 1.]])
        delta = np.array([[1.2, .2, .4]])
        alpha, colors, loss = _solve_blocks(np.ones(1), np.zeros((1, 3)), delta,
            np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), precision)
        np.testing.assert_allclose(alpha, 1, atol=1e-12)
        np.testing.assert_allclose(colors, [[1., .36, .4]], atol=1e-12)
        self.assertAlmostEqual(loss[0], .0144, places=12)
        clipped = np.clip(delta, 0, 1)-delta
        self.assertAlmostEqual(float((clipped@precision*clipped).sum()), .04, places=12)

    def test_weighted_equations_and_opacity_labels_match_independent_replay(self):
        observations, alpha, _, _ = fixture(noise=1.7, labels=True, hidden=True)
        config = InverseConfig(opacity_weight=2.)
        result = fit_covariance_integer_drawing(observations, alpha.shape, config=config,
            noise_calibration=calibration([[2., 1., .3], [1., 3., .4], [.3, .4, 1.]]))
        precision = np.array(result.report['covariance_metric']['precision'])
        loss = 0.
        for observation in observations:
            shape = observation.image.shape[:2]
            sample = result.render(observation.local_to_screen, shape, require_complete=False)
            inside = cv2.warpAffine(np.ones(alpha.shape, np.float32), observation.local_to_screen[:2],
                                     shape[::-1]) > 0
            selected = inside & observation.unoccluded
            residual = (sample.premultiplied.astype(float)
                        + (1-sample.alpha[..., None].astype(float))*observation.background-observation.image)/255
            residual = residual[selected]
            loss += float((residual@precision*residual).sum())
            labeled = selected & (observation.known_opaque | observation.known_transparent)
            loss += float(np.square(2*(sample.alpha[labeled]-observation.known_opaque[labeled])).sum())
        self.assertAlmostEqual(loss, result.report['solver']['equation_squared_error'], delta=2e-8)
        self.assertEqual(result.report['solver']['certificate_objective'], 'half weighted equation squared error')

    def test_chromatic_variation_helps_but_grey_variation_remains_noisy(self):
        errors = {}
        for name, direction in (('mixed', [.04, -.01, .03]), ('grey', [.04, .04, .04])):
            observations = []
            for index, t in enumerate(np.linspace(-1, 1, 37)):
                background = np.broadcast_to(255*(np.array([.35, .45, .55])+t*np.array(direction)), (2, 2, 3))
                image = 255*.6*np.array([.25, .62, .83])+.4*background+255*.002*t
                observations.append(CompositeObservation(index, 'a', index/24, image, background,
                                                          np.eye(3), np.ones((2, 2), bool)))
            baseline = fit_integer_drawing(observations, (2, 2))
            result = fit_covariance_integer_drawing(observations, (2, 2),
                noise_calibration=calibration(np.full((3, 3), 2.89)))
            errors[name] = (abs(float(baseline.alpha[0, 0])-.6), abs(float(result.alpha[0, 0])-.6))
        self.assertLess(errors['mixed'][1], errors['mixed'][0]/20)
        self.assertAlmostEqual(*errors['grey'], delta=2e-6)
        self.assertGreater(errors['grey'][1], .04)

    def test_constant_background_is_not_claimed_identified(self):
        observations, alpha, _, _ = fixture(constant=True)
        result = fit_covariance_integer_drawing(observations, alpha.shape,
            noise_calibration=calibration(np.full((3, 3), 2.89)))
        self.assertFalse(result.supported.any())
        self.assertEqual(result.report['global_observability']['status'], 'rank_deficient')
        self.assertTrue(result.report['solver']['converged'])

    def test_observations_stream_once_and_are_not_retained(self):
        released = []

        def stream():
            for index, value in enumerate((20., 80., 160., 220.)):
                background = np.full((4, 7, 3), value, np.float32)
                observation = CompositeObservation(index, 'a', index/24, 35+.5*background,
                    background, np.eye(3), np.ones((4, 7), bool))
                reference = weakref.ref(observation)
                yield observation
                del observation
                gc.collect()
                released.append(reference() is None)

        result = fit_covariance_integer_drawing(stream(), (4, 7),
            noise_calibration=calibration(np.full((3, 3), 2.89)))
        self.assertEqual(released, [True]*4)
        self.assertEqual(result.report['solver']['retained_source_images'], 0)
        np.testing.assert_allclose(result.alpha, .5, atol=1e-6)

    def test_invalid_covariance_configuration_and_geometry_are_rejected(self):
        observations, alpha, _, _ = fixture()
        for covariance in (np.diag([-1., 1., 1.]), np.full((3, 3), np.nan),
                           np.array([[1., .3, 0], [.1, 1., 0], [0, 0, 1.]])):
            with self.assertRaises(ValueError):
                fit_covariance_integer_drawing(observations, alpha.shape, noise_calibration=calibration(covariance))
        unreliable = replace(calibration(np.eye(3)), reliable=False)
        with self.assertRaises(ValueError):
            fit_covariance_integer_drawing(observations, alpha.shape, noise_calibration=unreliable)
        for value in (0, -1, np.inf, True):
            with self.assertRaises(ValueError):
                CovarianceIntegerConfig(noise_floor_sigma=value)
        matrix = observations[0].local_to_screen.copy()
        matrix[0, 2] += .5
        bad = replace(observations[0], local_to_screen=matrix)
        with self.assertRaisesRegex(ValueError, 'exact integer'):
            fit_covariance_integer_drawing([bad], alpha.shape, noise_calibration=calibration(np.eye(3)))


if __name__ == '__main__':
    unittest.main()
