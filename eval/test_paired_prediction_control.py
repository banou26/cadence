"""Source-pair diagnostic controls, not an estimator or native acceptance gate.

The tiny local fits below are independent analytic controls. They do not replay
the spatial native pipeline, and passing paired source prediction cannot certify
unobserved backgrounds, nuisance realizations, or interpolated artwork.
"""
import unittest

import numpy as np

from probes.audit_regression import restore_frame


def _opaque(images):
    return float(np.mean(images)), 1.


def _free(backgrounds, images):
    background = np.asarray(backgrounds, dtype=np.float64)
    image = np.asarray(images, dtype=np.float64)
    slope = np.dot(background-background.mean(), image-image.mean()) / np.sum(
        (background-background.mean())**2)
    alpha = 1-slope
    premultiplied = image.mean()-slope*background.mean()
    if not 0 < alpha <= 1 or not 0 <= premultiplied <= 255*alpha:
        raise ValueError('this analytic control requires an interior physical fit')
    return float(premultiplied), float(alpha)


def _predict(profile, background):
    premultiplied, alpha = profile
    return premultiplied+(1-alpha)*background


def _pair_residual(image_target, image_source, fit_target, fit_source,
                   mean_target=0., mean_source=0.):
    return ((image_target-mean_target)-(image_source-mean_source)
            -(fit_target-fit_source))


class PairedPredictionControlTests(unittest.TestCase):
    def test_train_fitted_donor_improves_but_source_pair_gets_worse(self):
        # Two canonical texels land at the same screen pixel at different
        # source times. Their clean source composites are both opaque 100.
        # Only separate training observations enter these local hypotheses.
        backgrounds = np.array([100., 200.])
        query_train = np.array([105., 105.])
        donor_train = np.array([100., 110.])
        query = _opaque(query_train)
        donor_old = _opaque(donor_train)
        donor_new = _free(backgrounds, donor_train)
        self.assertAlmostEqual(donor_old[0], 105.)
        np.testing.assert_allclose(donor_new, [90., .9], rtol=0, atol=1e-12)
        old_sse = np.sum((_predict(donor_old, backgrounds)-donor_train)**2)
        new_sse = np.sum((_predict(donor_new, backgrounds)-donor_train)**2)
        self.assertAlmostEqual(old_sse, 50.)
        self.assertLess(new_sse, 1e-20)

        # Evaluation source pair was not used to estimate either profile.
        target_image = held_image = 100.
        target_fit = _predict(query, 100.)
        old_donor_fit = _predict(donor_old, 100.)
        new_donor_fit = _predict(donor_new, 100.)
        self.assertLess(abs(new_donor_fit-held_image), abs(old_donor_fit-held_image))
        old_pair = _pair_residual(target_image, held_image, target_fit, old_donor_fit)
        new_pair = _pair_residual(target_image, held_image, target_fit, new_donor_fit)
        self.assertAlmostEqual(old_pair, 0.)
        self.assertAlmostEqual(new_pair, -5.)
        for donor_fit, paired in ((old_donor_fit, old_pair), (new_donor_fit, new_pair)):
            emitted = restore_frame(np.full((1, 1, 3), target_fit),
                                    np.full((1, 1, 3), donor_fit),
                                    np.full((1, 1, 3), held_image))
            np.testing.assert_allclose(emitted-target_image, -paired, rtol=0, atol=1e-6)

    def test_exact_source_anchor_cannot_validate_the_layer_fit(self):
        source = np.full((1, 1, 3), 100., np.float32)
        for wrong_fit in (0., 70., 160., 255.):
            fitted = np.full_like(source, wrong_fit)
            np.testing.assert_array_equal(restore_frame(fitted, fitted, source), source)
            self.assertEqual(_pair_residual(100., 100., wrong_fit, wrong_fit), 0.)

    def test_noise_corrected_pair_equals_negative_held_grain_output_error(self):
        rng = np.random.default_rng(180912)
        clean_source = rng.uniform(60, 180, (11, 17, 3))
        clean_target = rng.uniform(60, 180, (11, 17, 3))
        grain_source = rng.normal(0, 2, clean_source.shape)
        grain_target = rng.normal(0, 2, clean_source.shape)
        fit_source = clean_source+rng.normal(0, 4, clean_source.shape)
        fit_target = clean_target+rng.normal(0, 4, clean_source.shape)
        source, target = clean_source+grain_source, clean_target+grain_target
        # Exact means are used only to verify the identity, not assumed to be
        # available to a native source-only diagnostic.
        paired = _pair_residual(target, source, fit_target, fit_source,
                                grain_target, grain_source)
        output = restore_frame(fit_target, fit_source, source)
        self.assertTrue(np.all((output > 0) & (output < 255)))
        np.testing.assert_allclose(output-(clean_target+grain_source), -paired,
                                   atol=8e-6, rtol=0)

    def test_shared_screen_grain_cancels_but_innovation_can_reverse_preference(self):
        clean_source = clean_target = 100.
        self.assertEqual(_pair_residual(clean_target+3, clean_source+3, 100., 100.), 0.)
        observed_source, observed_target = 100., 105.
        correct = _pair_residual(observed_target, observed_source, 100., 100.)
        wrong = _pair_residual(observed_target, observed_source, 105., 100.)
        self.assertLess(wrong**2, correct**2)
        # A correctly predicted nuisance mean fixes this particular control;
        # an unpredicted innovation still favors the wrong artwork change.
        corrected_right = _pair_residual(observed_target, observed_source, 100., 100., 5., 0.)
        corrected_wrong = _pair_residual(observed_target, observed_source, 105., 100., 5., 0.)
        self.assertLess(corrected_right**2, corrected_wrong**2)

    def test_paired_noise_energy_requires_cross_time_covariance(self):
        innovations = np.array([[-2., -1., 1., 2.], [-2., -1., 1., 2.]])
        covariance = innovations@innovations.T/innovations.shape[1]
        paired_energy = (covariance[0, 0]+covariance[1, 1]
                         -covariance[0, 1]-covariance[1, 0])
        self.assertEqual(paired_energy, np.mean((innovations[0]-innovations[1])**2))
        self.assertEqual(paired_energy, 0.)
        self.assertGreater(covariance[0, 0]+covariance[1, 1], 0.)

    def test_all_pairs_are_centered_residual_energy_not_independent_trials(self):
        residual = np.array([2., -1., 4., 8., -3.])
        all_pairs = residual[:, None]-residual[None, :]
        expected = 2*len(residual)*np.sum((residual-residual.mean())**2)
        self.assertAlmostEqual(float(np.sum(all_pairs**2)), float(expected))
        shifted = residual+30.
        np.testing.assert_array_equal(shifted[:, None]-shifted[None, :], all_pairs)

    def test_repeated_context_source_pairs_cannot_identify_new_background(self):
        opaque = (100., 1.)
        fractional = (50., .5)
        for profile in (opaque, fractional):
            fitted = _predict(profile, 100.)
            self.assertEqual(_pair_residual(100., 100., fitted, fitted), 0.)
        self.assertEqual(_predict(opaque, 200.), 100.)
        self.assertEqual(_predict(fractional, 200.), 150.)

    def test_single_observation_leaveout_does_not_remove_repeated_context(self):
        background = np.array([100., 100., 100., 200., 200., 200.])
        images = np.array([100., 100., 100., 110., 110., 110.])
        train = np.arange(6) != 3
        leaked_context = _free(background[train], images[train])
        self.assertAlmostEqual(_predict(leaked_context, background[3]), images[3])
        # A whole-context exclusion reveals loss of identifiability. It does
        # not mark the remaining opaque-looking context as certified opaque.
        blocked = background != background[3]
        self.assertEqual(float(np.var(background[blocked])), 0.)


if __name__ == '__main__':
    unittest.main()
