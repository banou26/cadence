"""Independent model-limit controls for exact-background holdout diagnostics.

Synthetic artwork is known only to these assertions. The diagnostic receives
source RGB, background RGB, visibility and a fixed channel metric, never artwork
truth. Passing every context holdout is predictive evidence, not an opacity
certificate: background-correlated residual grain can remain indistinguishable
from physical fractional coverage after every split.
"""
import unittest

import numpy as np

from probes.source_context_diagnostic import analyze_source_contexts


PRECISION = np.array([[1.4, .2, .1], [.2, 1.1, .1], [.1, .1, .5]])


def _diagnose(background, corrected, *, visible=None):
    background = np.asarray(background, np.float64)
    corrected = np.asarray(corrected, np.float64)
    if visible is None:
        visible = np.ones(len(background), bool)
    report = analyze_source_contexts(
        background[None], corrected[None], np.asarray(visible, bool)[None],
        PRECISION, source_ids=list(range(len(background))))
    return report['points'][0]


def _grey_contexts(values, repeats=1):
    return np.repeat(np.asarray(values, np.float64), repeats)[:, None] * np.ones((1, 3))


def _analytic_interior(background, corrected):
    b, image, w = (np.asarray(value, np.longdouble)
                   for value in (background, corrected, PRECISION))
    mb, mi = b.mean(axis=0), image.mean(axis=0)
    cb, ci = b-mb, image-mi
    transmission = (np.einsum('ni,ij,nj->', cb, w, ci)
                    / np.einsum('ni,ij,nj->', cb, w, cb))
    alpha, p = 1-transmission, mi-transmission*mb
    if not (0 < alpha < 1 and np.all(p > 0) and np.all(p < 255*alpha)):
        raise AssertionError('independent unconstrained solution must be strictly physical')
    return float(alpha), np.asarray(p, np.float64)


class SourceContextModelLimitTests(unittest.TestCase):
    def test_multicontext_fractional_signal_predicts_every_held_context(self):
        background = _grey_contexts([32, 80, 160, 224], repeats=3)
        alpha = .625
        premultiplied = alpha * np.array([90., 150., 190.])
        corrected = premultiplied + (1 - alpha) * background
        point = _diagnose(background, corrected)

        self.assertEqual(point['exact_context_count'], 4)
        self.assertTrue(point['all_contexts_strictly_predictive'])
        self.assertAlmostEqual(point['full_alpha'], alpha, places=10)
        np.testing.assert_allclose(point['full_premultiplied_bgr'], premultiplied,
                                   atol=1e-8, rtol=0)
        for context in point['contexts']:
            self.assertFalse(context['rank_loss'])
            self.assertEqual(context['training_context_count'], 3)
            self.assertEqual(len(context['source_ids']), 3)
            self.assertAlmostEqual(context['profile_alpha'], alpha, places=10)
            self.assertLess(context['profile_held_sse'], 1e-12)
            self.assertGreater(context['opaque_held_sse'], 1.)

    def test_opaque_clean_signal_does_not_win_a_strict_fractional_rule(self):
        background = _grey_contexts([32, 80, 160, 224], repeats=3)
        corrected = np.broadcast_to([90., 150., 190.], background.shape).copy()
        point = _diagnose(background, corrected)

        self.assertFalse(point['all_contexts_strictly_predictive'])
        self.assertAlmostEqual(point['full_alpha'], 1., places=10)
        for context in point['contexts']:
            self.assertFalse(context['rank_loss'])
            self.assertFalse(context['profile_strictly_predictive'])
            self.assertLess(context['opaque_held_sse'], 1e-12)
            self.assertLess(context['profile_held_sse'], 1e-12)

    def test_repeating_two_backgrounds_does_not_remove_holdout_rank_loss(self):
        background = _grey_contexts([32, 224], repeats=25)
        alpha = .625
        corrected = alpha * np.array([90., 150., 190.]) + (1 - alpha) * background
        point = _diagnose(background, corrected)

        self.assertEqual(point['exact_context_count'], 2)
        self.assertAlmostEqual(point['full_alpha'], alpha, places=10)
        self.assertFalse(point['all_contexts_strictly_predictive'])
        for context in point['contexts']:
            self.assertEqual(len(context['source_ids']), 25)
            self.assertEqual(context['training_context_count'], 1)
            self.assertTrue(context['rank_loss'])
            self.assertIsNone(context['profile_alpha'])
            self.assertIsNone(context['profile_held_sse'])
            self.assertFalse(context['profile_strictly_predictive'])
            family = context['rank_loss_optimal_family']
            low, high = family['alpha_interval']
            self.assertLessEqual(low, alpha)
            self.assertEqual(high, 1.)
            self.assertLess(family['held_sse_range'][0], 1e-12)

            # Both the true matte and opaque endpoint attain the train minimum.
            held = np.isin(np.arange(len(background)), context['source_ids'])
            training_background = background[~held][0]
            training_prediction = corrected[~held][0]
            held_costs = []
            for candidate_alpha in (low, alpha, high):
                p = training_prediction - (1 - candidate_alpha) * training_background
                self.assertTrue(np.all(p >= -1e-10))
                self.assertTrue(np.all(p <= 255 * candidate_alpha + 1e-10))
                reconstructed = p + (1 - candidate_alpha) * background[~held]
                np.testing.assert_allclose(reconstructed, corrected[~held], atol=1e-10, rtol=0)
                residual = p + (1 - candidate_alpha) * background[held] - corrected[held]
                held_costs.append(float(np.einsum('ni,ij,nj->', residual, PRECISION, residual)))
            np.testing.assert_allclose(family['held_sse_range'],
                                       [min(held_costs), max(held_costs)], atol=1e-7, rtol=1e-12)
            self.assertAlmostEqual(held_costs[-1], context['opaque_held_sse'], places=7)

    def test_one_background_never_supplies_alpha_identification(self):
        background = _grey_contexts([128], repeats=50)
        corrected = np.broadcast_to([90., 150., 190.], background.shape).copy()
        point = _diagnose(background, corrected)

        self.assertEqual(point['exact_context_count'], 1)
        self.assertFalse(point['all_contexts_strictly_predictive'])
        self.assertEqual(len(point['contexts']), 1)
        context = point['contexts'][0]
        self.assertEqual(context['training_context_count'], 0)
        self.assertTrue(context['rank_loss'])
        self.assertIsNone(context['profile_alpha'])
        self.assertIsNone(context['profile_held_sse'])

    def test_small_persistent_grain_can_pass_every_context_on_opaque_art(self):
        background = _grey_contexts([122, 126, 130, 134], repeats=4)
        opaque_art = np.array([100., 120., 140.])
        apparent_transmission = .25
        residual_grain = apparent_transmission * (background - 128.)
        corrected = opaque_art + residual_grain
        alternate_alpha = 1 - apparent_transmission
        alternate_premultiplied = opaque_art - apparent_transmission * 128.

        # Both worlds supply identical RGB and context groups to the diagnostic.
        alternate_sources = alternate_premultiplied + apparent_transmission * background
        np.testing.assert_array_equal(corrected, alternate_sources)
        self.assertEqual(float(np.abs(residual_grain).max()), 1.5)
        np.testing.assert_array_equal(residual_grain.mean(axis=0), 0.)
        self.assertTrue(np.all(alternate_premultiplied >= 0))
        self.assertTrue(np.all(alternate_premultiplied <= 255 * alternate_alpha))
        point = _diagnose(background, corrected)

        self.assertTrue(point['all_contexts_strictly_predictive'])
        self.assertEqual(point['exact_context_count'], 4)
        self.assertAlmostEqual(point['full_alpha'], alternate_alpha, places=9)
        for context in point['contexts']:
            self.assertFalse(context['rank_loss'])
            self.assertTrue(context['profile_strictly_predictive'])
            self.assertEqual(len(context['source_ids']), 4)
            self.assertLess(context['profile_held_sse'], 1e-12)
            self.assertGreater(context['opaque_held_sse'],
                               context['arithmetic_allowance'])

        # A new dark background exposes the error in the opaque interpretation.
        novel_background = np.zeros(3)
        fitted_novel = (np.asarray(point['full_premultiplied_bgr'])
                        + (1 - point['full_alpha']) * novel_background)
        np.testing.assert_allclose(fitted_novel, alternate_premultiplied, atol=1e-8, rtol=0)
        self.assertGreater(float(np.max(np.abs(fitted_novel - opaque_art))), 31.999)

    def test_invisible_contexts_cannot_supply_rank_or_predictive_evidence(self):
        background = _grey_contexts([32, 80, 160, 224], repeats=3)
        corrected = .625 * np.array([90., 150., 190.]) + .375 * background
        visible = background[:, 0] < 100
        point = _diagnose(background, corrected, visible=visible)

        self.assertEqual(point['exact_context_count'], 2)
        self.assertFalse(point['all_contexts_strictly_predictive'])
        self.assertEqual(sorted(point['source_ids']), np.flatnonzero(visible).tolist())
        self.assertTrue(all(context['rank_loss'] for context in point['contexts']))

    def test_small_contrast_requires_numerical_resolution_not_only_exact_rank(self):
        for power in (4, 16, 24, 28, 36):
            for noise_fraction in (0., .125):
                with self.subTest(power=power, noise_fraction=noise_fraction):
                    step = 2. ** (-power)
                    background = _grey_contexts(128 + step*np.array([-3, -1, 1, 3]))
                    corrected = .625*np.array([90., 150., 190.]) + .375*background
                    corrected += step*noise_fraction*np.array([1, -1, -1, 1])[:, None]
                    point = _diagnose(background, corrected)
                    expected_alpha, expected_p = _analytic_interior(background, corrected)
                    self.assertEqual(point['exact_context_count'], 4)
                    if not point['full_numerically_resolved']:
                        self.assertIsNone(point['full_alpha'])
                        self.assertIsNone(point['full_premultiplied_bgr'])
                        self.assertFalse(point['all_contexts_informative'])
                    else:
                        allowance = (64*np.finfo(np.float64).eps
                                     * max(float(np.abs(background).max()),
                                           float(np.abs(corrected).max()))
                                     / float(np.ptp(background, axis=0).max()))
                        self.assertAlmostEqual(point['full_alpha'], expected_alpha, delta=allowance)
                        np.testing.assert_allclose(point['full_premultiplied_bgr'], expected_p,
                                                   atol=255*allowance, rtol=0)
                    if power >= 28:
                        self.assertFalse(point['full_numerically_resolved'])
                    for context in point['contexts']:
                        self.assertFalse(context['rank_loss'])
                        if not context['numerically_resolved']:
                            self.assertIsNone(context['profile_alpha'])
                            self.assertIsNone(context['profile_held_sse'])
                            self.assertFalse(context['profile_strictly_predictive'])
                        else:
                            held = np.isin(np.arange(len(background)), context['source_ids'])
                            alpha, p = _analytic_interior(background[~held], corrected[~held])
                            residual = p + (1-alpha)*background[held] - corrected[held]
                            opaque_residual = corrected[~held].mean(axis=0) - corrected[held]
                            difference = float(np.einsum('ni,ij,nj->', residual, PRECISION, residual)
                                - np.einsum('ni,ij,nj->', opaque_residual, PRECISION, opaque_residual))
                            self.assertLessEqual(abs(context['profile_minus_opaque_held_sse']-difference),
                                                 context['arithmetic_allowance'])
                            if context['profile_strictly_predictive']:
                                self.assertLess(difference, 0.)

    def test_noisy_chromatic_sources_match_independent_interior_fold_fits(self):
        background = np.array([[24, 48, 192], [64, 192, 96], [96, 24, 48],
                               [144, 208, 176], [192, 96, 32], [232, 160, 224]], float)
        noise = np.array([[1, -2, 1], [-1, 1, 0], [2, 0, -1],
                          [0, -1, 2], [-2, 2, 0], [1, -1, -2]], float)*.125
        corrected = .625*np.array([90., 150., 190.]) + .375*background + noise
        point = _diagnose(background, corrected)
        alpha, p = _analytic_interior(background, corrected)
        self.assertTrue(point['full_numerically_resolved'])
        self.assertAlmostEqual(point['full_alpha'], alpha, delta=1e-12)
        np.testing.assert_allclose(point['full_premultiplied_bgr'], p, atol=1e-10, rtol=0)
        for context in point['contexts']:
            held = np.isin(np.arange(len(background)), context['source_ids'])
            alpha, p = _analytic_interior(background[~held], corrected[~held])
            self.assertTrue(context['numerically_resolved'])
            self.assertAlmostEqual(context['profile_alpha'], alpha, delta=1e-12)
            np.testing.assert_allclose(context['profile_premultiplied_bgr'], p,
                                       atol=1e-10, rtol=0)
            residual = p + (1-alpha)*background[held] - corrected[held]
            expected_sse = float(np.einsum('ni,ij,nj->', residual, PRECISION, residual))
            self.assertAlmostEqual(context['profile_held_sse'], expected_sse, delta=1e-10)
            opaque_residual = corrected[~held].mean(axis=0) - corrected[held]
            opaque_sse = float(np.einsum('ni,ij,nj->', opaque_residual, PRECISION, opaque_residual))
            difference = expected_sse-opaque_sse
            self.assertLessEqual(abs(context['profile_minus_opaque_held_sse']-difference),
                                 context['arithmetic_allowance'])
            if context['profile_strictly_predictive']:
                self.assertLess(difference, 0.)


if __name__ == '__main__':
    unittest.main()
