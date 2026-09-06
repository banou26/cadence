"""Mathematical negative controls for alpha-only Huber-TV.

These tests describe a prior's ambiguity, not a defect of an optimizer. Their
observations are independent of the HD fixture, and no fitter is changed/tuned.
"""
import unittest

import numpy as np

from cadence.spatial_integer_drawing import _huber_tv


DELTA = 1 / 255


def center_tv(alpha):
    """Independent four-edge formula: two opaque and two transparent neighbors."""
    differences = np.abs(np.asarray([1., 1., 0., 0.]) - alpha)
    return float(np.where(differences <= DELTA,
                          differences ** 2 / (2 * DELTA),
                          differences - DELTA / 2).sum())


def eliminated_color_and_sse(alpha, observations, backgrounds):
    """Direct physical RGB least squares; arrays use normalized 0..1 units."""
    premultiplied = np.clip(np.mean(observations - (1 - alpha) * backgrounds, axis=0),
                            0, alpha)
    residual = premultiplied + (1 - alpha) * backgrounds - observations
    return premultiplied, float(np.square(residual).sum())


class AlphaPriorLimitsTests(unittest.TestCase):
    def test_two_opaque_two_transparent_neighbors_give_flat_center_tv(self):
        field = np.array([[0., 1., 0.], [1., .5, 0.], [0., 0., 0.]])
        observed = np.array([[False, True, False], [True, True, True], [False, True, False]])
        expected = 2 - 2 * DELTA
        for alpha in np.linspace(.1, .9, 81):
            field[1, 1] = alpha
            direct = center_tv(alpha)
            value, gradient, edges = _huber_tv(field.ravel(), observed.ravel(), field.shape, DELTA)
            self.assertAlmostEqual(direct, expected, places=14)
            self.assertAlmostEqual(value, direct, places=14)
            self.assertEqual(edges, 4)
            self.assertEqual(gradient[4], 0.)

    def test_small_zero_mean_shared_rgb_residual_favors_wrong_alpha_at_equal_tv(self):
        true_alpha, wrong_alpha = .3, .8
        foreground = np.array([35., 120., 210.]) / 255
        true_p = true_alpha * foreground
        background_mean = np.array([180., 190., 170.]) / 255
        shifts = np.array([-1.5, -.5, .5, 1.5]) / 255
        backgrounds = background_mean + shifts[:, None]
        clean = true_p + (1 - true_alpha) * backgrounds
        # A small nuisance realization aligned with the weak background change
        # is enough to select a different alpha; all BGR channels share it.
        nuisance = np.broadcast_to(-(wrong_alpha - true_alpha) * shifts[:, None], clean.shape)
        observations = clean + nuisance
        np.testing.assert_allclose(nuisance.mean(axis=0), 0, atol=1e-18)
        self.assertAlmostEqual(float(np.abs(nuisance).max() * 255), .75)
        np.testing.assert_array_equal(nuisance[:, 0], nuisance[:, 1])
        np.testing.assert_array_equal(nuisance[:, 0], nuisance[:, 2])
        self.assertTrue(((observations >= 0) & (observations <= 1)).all())

        p_true_candidate, true_sse = eliminated_color_and_sse(true_alpha, observations, backgrounds)
        p_wrong_candidate, wrong_sse = eliminated_color_and_sse(wrong_alpha, observations, backgrounds)
        np.testing.assert_allclose(p_true_candidate, true_p, atol=1e-15)
        np.testing.assert_allclose(p_wrong_candidate,
                                   true_p + (wrong_alpha - true_alpha) * background_mean,
                                   atol=1e-15)
        self.assertTrue(((p_wrong_candidate >= 0) & (p_wrong_candidate <= wrong_alpha)).all())
        self.assertAlmostEqual(true_sse * 255 ** 2, 3.75, places=11)
        self.assertLess(wrong_sse, 1e-28)
        self.assertAlmostEqual(center_tv(true_alpha), center_tv(wrong_alpha), places=14)
        _, clean_true_sse = eliminated_color_and_sse(true_alpha, clean, backgrounds)
        _, clean_wrong_sse = eliminated_color_and_sse(wrong_alpha, clean, backgrounds)
        self.assertLess(clean_true_sse, 1e-28)
        self.assertAlmostEqual(clean_wrong_sse * 255 ** 2, 3.75, places=11)
        # With equal TV, any common finite prior weight adds the same term.
        # The data term strictly prefers the wrong alpha, so an exact optimizer
        # cannot repair this example through that center-only prior preference.
        self.assertLess(wrong_sse, true_sse)


if __name__ == '__main__':
    unittest.main()
