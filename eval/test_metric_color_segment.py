"""Independent donor-ellipsoid containment and unchanged palette-cap controls."""
from itertools import product
import json
import unittest

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from cadence.local_color_segment import donor_uncertainty_energy, fit_local_color_segment
from cadence.metric_color_segment import box_metric_radius, fit_metric_color_segment, metric_color_radius
from eval.test_local_color_segment import edge_control


def precision_from_correlation(rho):
    covariance = (1-rho)*np.eye(3)+rho*np.ones((3, 3))
    precision = np.linalg.inv(covariance)
    return precision*3/np.trace(precision)


def independent_gap(alpha, premultiplied, backgrounds, images, precision):
    residual = premultiplied+(1-alpha)*backgrounds-images
    gp = np.sum(residual@precision, axis=0)
    ga = -float(np.einsum('ni,ij,nj->', residual, precision, backgrounds))
    vertices = [(np.zeros(3), 0.)]+[(255*np.asarray(rgb), 1.)
        for rgb in product((0., 1.), repeat=3)]
    minimum = min(float(gp@p+ga*a) for p, a in vertices)
    return max(0., float(gp@premultiplied+ga*alpha-minimum))


class MetricColorSegmentTests(unittest.TestCase):
    def test_correlated_rgb_box_loses_geometry_without_changing_donor_radius(self):
        w = precision_from_correlation(.999)
        alpha, count, vb, energy = .9, 12., 10., .01
        lower = alpha-np.sqrt(energy/vb)
        foreground = np.full((1, 3), 120.)
        radii = np.sqrt(energy*np.diag(np.linalg.inv(w))/count)[None]/lower
        metric = metric_color_radius([alpha], foreground, [count], foreground, [vb], w, [energy])[0]
        box = box_metric_radius(radii, w)[0]
        self.assertAlmostEqual(metric, np.sqrt(energy/count)/lower, places=14)
        self.assertTrue((radii <= 4).all())
        self.assertGreater(box/metric, 30)
        self.assertAlmostEqual(box, donor_uncertainty_energy(1, w, radii[0], radii[0]), places=14)

    def test_joint_ellipsoid_feasible_donors_are_inside_both_bounds(self):
        rng = np.random.default_rng(61423)
        checked = 0
        for rho in (0., .8, .999):
            w = precision_from_correlation(rho)
            inverse_cholesky = np.linalg.inv(np.linalg.cholesky(w))
            for _ in range(8):
                count, vb, energy, alpha = 12., 120., .02, .86
                foreground = rng.uniform(70, 180, 3)
                mean_b = rng.uniform(60, 190, 3)
                lower = alpha-np.sqrt(energy/vb)
                channel_radii = np.sqrt(energy*(np.diag(np.linalg.inv(w))/count
                    +(mean_b-foreground)**2/vb))/lower
                metric = metric_color_radius([alpha], foreground[None], [count], mean_b[None],
                    [vb], w, [energy])[0]
                box = box_metric_radius(channel_radii[None], w)[0]
                z = rng.normal(size=(1024, 4))
                z *= np.sqrt(energy)*rng.uniform(0, 1, (len(z), 1))/np.linalg.norm(z, axis=1)[:, None]
                u = z[:, :3]@inverse_cholesky/np.sqrt(count)
                da = z[:, 3]/np.sqrt(vb)
                a = alpha+da
                p = alpha*foreground+u+da[:, None]*mean_b
                valid = (a > 0) & (a <= 1) & (p >= 0).all(1) & (p <= 255*a[:, None]).all(1)
                difference = p[valid]/a[valid, None]-foreground
                distances = np.sqrt(np.einsum('ni,ij,nj->n', difference, w, difference))
                self.assertTrue((distances <= min(metric, box)+1e-10).all())
                self.assertTrue((np.abs(difference) <= channel_radii+1e-10).all())
                checked += int(valid.sum())
        self.assertGreater(checked, 20000)

    def test_direct_source_cost_witnesses_with_correlated_noise_are_contained(self):
        rng = np.random.default_rng(19275)
        checked = 0
        opacity_bound_centers = 0
        for rho in (0., .9, .999):
            w = precision_from_correlation(rho)
            covariance = (1-rho)*np.eye(3)+rho*np.ones((3, 3))
            for source_alpha in (.8, 1.15):
                backgrounds = rng.uniform(20, 230, (15, 3))
                # The extrapolated RGB case has a physically constrained
                # optimum at alpha=1, not an unconstrained normal-equation fit.
                images = source_alpha*np.array([80., 110., 180.])+(1-source_alpha)*backgrounds
                images += .7*rng.normal(size=images.shape)@np.linalg.cholesky(covariance).T

                def objective(z):
                    residual = 255*z[:3]+(1-z[3])*backgrounds-images
                    cost = np.einsum('ni,ij,nj->', residual, w, residual)/255**2
                    gradient = np.r_[2*255*np.sum(residual@w, axis=0),
                        -2*np.einsum('ni,ij,nj->', residual, w, backgrounds)]/255**2
                    return cost, gradient

                solved = minimize(objective, [.25, .35, .55, .8], jac=True, method='SLSQP',
                    bounds=[(0, 1)]*4, constraints=LinearConstraint(np.c_[np.eye(3), -np.ones(3)],
                        -np.inf, 0), options=dict(ftol=1e-14, maxiter=300))
                self.assertTrue(solved.success, solved.message)
                alpha, p = solved.x[3], 255*solved.x[:3]
                opacity_bound_centers += int(abs(alpha-1) < 1e-8)
                foreground, mean_b = p/alpha, backgrounds.mean(0)
                vb = float(np.einsum('ni,ij,nj->', backgrounds-mean_b, w, backgrounds-mean_b))
                gap = independent_gap(alpha, p, backgrounds, images, w)
                allowance = 2.
                energy = allowance+2*gap
                metric = metric_color_radius([alpha], foreground[None], [len(backgrounds)], mean_b[None],
                    [vb], w, [energy])[0]
                lower = alpha-np.sqrt(energy/vb)
                radii = np.sqrt(energy*(np.diag(np.linalg.inv(w))/len(backgrounds)
                    +(mean_b-foreground)**2/vb))/lower
                bound = min(metric, box_metric_radius(radii[None], w)[0])
                a = alpha+rng.uniform(-.003, .003, 4096)
                colors = p+(a-alpha)[:, None]*mean_b+rng.normal(0, .1, (len(a), 3))
                residual = colors[:, None]+(1-a[:, None, None])*backgrounds-images
                costs = np.einsum('tni,ij,tnj->t', residual, w, residual)
                physical = (a > 0) & (a <= 1) & (colors >= 0).all(1) & (colors <= 255*a[:, None]).all(1)
                valid = physical & (costs <= objective(solved.x)[0]*255**2+allowance)
                difference = colors[valid]/a[valid, None]-foreground
                distances = np.sqrt(np.einsum('ni,ij,nj->n', difference, w, difference))
                self.assertTrue((distances <= bound+1e-9).all())
                checked += int(valid.sum())
        self.assertGreater(checked, 5000)
        self.assertEqual(opacity_bound_centers, 3)

    def test_nonoptimal_feasible_center_needs_half_sse_gap_expansion(self):
        backgrounds = np.array([[90., 150., 70.], [150., 90., 170.], [110., 130., 110.], [130., 110., 130.]])
        w = precision_from_correlation(.95)
        true_alpha, true_p = .8, .8*np.array([80., 110., 180.])
        images = true_p+(1-true_alpha)*backgrounds
        mean_b = backgrounds.mean(0)
        alpha = .75
        p = true_p+(alpha-true_alpha)*mean_b
        foreground = p/alpha
        vb = np.einsum('ni,ij,nj->', backgrounds-mean_b, w, backgrounds-mean_b)
        gap = independent_gap(alpha, p, backgrounds, images, w)
        expanded = metric_color_radius([alpha], foreground[None], [len(backgrounds)], mean_b[None],
            [vb], w, [2*gap])[0]
        unexpanded = metric_color_radius([alpha], foreground[None], [len(backgrounds)], mean_b[None],
            [vb], w, [0])[0]
        difference = true_p/true_alpha-foreground
        distance = np.sqrt(difference@w@difference)
        self.assertGreater(distance, unexpanded)
        self.assertLessEqual(distance, expanded)
        self.assertTrue(np.isfinite(expanded))

    def test_convex_donor_segments_respect_recipient_norm_expansion(self):
        rng = np.random.default_rng(23)
        w = precision_from_correlation(.995)
        inverse_cholesky = np.linalg.inv(np.linalg.cholesky(w))
        radii = [2., 5.]
        bound = np.sqrt(9)*max(radii)
        errors = []
        for radius in radii:
            z = rng.normal(size=(1000, 3))
            z *= radius*rng.uniform(0, 1, (len(z), 1))/np.linalg.norm(z, axis=1)[:, None]
            errors.append(z@inverse_cholesky)
        fractions = rng.uniform(0, 1, (1000, 1))
        alpha = rng.uniform(0, 1, (1000, 1))
        error = alpha*((1-fractions)*errors[0]+fractions*errors[1])
        distance = np.sqrt(9*np.einsum('ni,ij,nj->n', error, w, error))
        self.assertTrue((distance <= bound+1e-10).all())

    def test_palette_gates_support_and_emitted_source_caps_remain_unchanged(self):
        conditioned, observations, _, _ = edge_control()
        old = fit_local_color_segment(conditioned)
        actual = fit_metric_color_segment(conditioned)
        for key in ('donor', 'donor_lower_alpha', 'donor_color_radius', 'donor_foreground',
                    'local_donor_count', 'baseline_cost', 'allowance', 'arithmetic_allowance', 'source_ceiling'):
            np.testing.assert_array_equal(actual.diagnostics[key], old.diagnostics[key])
        for key in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(actual.drawing, key), getattr(conditioned.baseline, key))
        np.testing.assert_array_equal(actual.drawing.premultiplied[2, 4], conditioned.baseline.premultiplied[2, 4])
        self.assertEqual(actual.drawing.alpha[2, 4], conditioned.baseline.alpha[2, 4])
        direct = np.zeros(actual.drawing.alpha.shape)
        for observation in observations:
            prediction = actual.drawing.premultiplied.astype(float)+(1-actual.drawing.alpha.astype(float)[..., None])*observation.background
            residual = prediction-observation.image
            direct += np.einsum('...i,ij,...j->...', residual, conditioned.stats['precision'], residual)
        np.testing.assert_allclose(direct, actual.diagnostics['emitted_source_cost'], atol=1e-7, rtol=1e-7)
        self.assertTrue((direct <= actual.diagnostics['source_ceiling']+1e-7).all())
        selected = actual.diagnostics['donor_selected_metric_radius']
        self.assertTrue((selected <= actual.diagnostics['donor_box_metric_radius']).all())
        json.dumps(actual.report, allow_nan=False)

    def test_missing_support_null_ambiguity_and_clean_bypass_are_not_promoted(self):
        for settings, expected in ((dict(hidden=True), 'unsupported'),
                                   (dict(partial=0, noise_slope=0), 'null_compatible')):
            with self.subTest(settings=settings):
                conditioned, _, _, _ = edge_control(**settings)
                actual = fit_metric_color_segment(conditioned)
                self.assertEqual(actual.diagnostics['reasons'][2, 3], actual.report['reason_codes'][expected])
                np.testing.assert_array_equal(actual.drawing.premultiplied[2, 3], conditioned.baseline.premultiplied[2, 3])
        conditioned, _, _, _ = edge_control(energy=0, noise_slope=0)
        actual = fit_metric_color_segment(conditioned)
        self.assertIs(actual.drawing, conditioned.baseline)

    def test_unsupported_or_invalid_metric_geometry_does_not_get_finite_radius(self):
        foreground = np.full((3, 3), 100.)
        radii = metric_color_radius([.8, .8, .2], foreground, [0, 5, 5], foreground,
            [10, 0, 1], np.eye(3), [.1, .1, 1])
        self.assertTrue(np.isinf(radii).all())
        for w in (np.zeros((3, 3)), np.diag([1., 1., -1.]), np.ones((2, 2))):
            with self.subTest(precision=w):
                with self.assertRaises(ValueError):
                    metric_color_radius([.8], foreground[:1], [5], foreground[:1], [10], w, [.1])
        with self.assertRaises(ValueError):
            metric_color_radius([.8], foreground[:1], [5], foreground[:1], [10], np.eye(3), [-1])


if __name__ == '__main__':
    unittest.main()
