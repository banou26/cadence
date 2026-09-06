"""Controlled source-only color cohorts, with singleton and ambiguity controls."""
from dataclasses import replace
import json
import unittest

import numpy as np

from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.foreground_cohort import (ForegroundCohortConfig, _profile_color,
    fit_foreground_cohort_integer_drawing)
from cadence.inverse_drawing import CompositeObservation
from cadence.noise_calibration import NoiseCalibration


def calibration(source_ids, sigma=1.):
    return NoiseCalibration(np.eye(3) * sigma ** 2, np.full(3, sigma), sigma,
        True, 'supplied_test_noise_model', {}, {}, dict(source_ids=list(source_ids)))


def source_control(*, distinct=False, ambiguous=False, all_weak=False, hidden=False):
    width = 7 if ambiguous else 5
    center = width // 2
    foreground = np.broadcast_to(np.array([70., 110., 150.]), (1, width, 3)).copy()
    alpha = np.ones((1, width))
    if distinct:
        foreground[0, center] = [15., 240., 30.]
        alpha[0, center] = .375
    if ambiguous:
        foreground[0, :center + 1] = [80., 100., 120.]
        foreground[0, center + 1:] = [110., 130., 150.]
        alpha[0, center] = .5
    observations = []
    for source_id, step in enumerate((-30., -20., -10., 0., 10., 20., 30., 0.)):
        base = np.array([140., 160., 180.]) if ambiguous else np.array([120., 130., 140.])
        background = np.broadcast_to(base, (1, width, 3)).copy()
        background += step * (.02 if all_weak else 1.)
        background[0, center] = base + step * .02
        image = foreground * alpha[..., None] + (1 - alpha[..., None]) * background
        if not distinct and not ambiguous:
            image[0, center] += step * .02 * .25
        visible = np.ones((1, width), bool)
        if hidden:
            visible[0, -1] = False
        observations.append(CompositeObservation(source_id, 'drawing', source_id / 24.,
            image, background, np.eye(3), visible))
    return tuple(observations)


class ForegroundCohortTests(unittest.TestCase):
    def fit(self, source, sigma=1., **kwargs):
        return fit_foreground_cohort_integer_drawing(iter(source), source[0].image.shape[:2],
            noise_calibration=calibration([item.source_id for item in source], sigma),
            outside_known=True, **kwargs)

    def baseline(self, source, sigma=1.):
        return fit_covariance_integer_drawing(iter(source), source[0].image.shape[:2],
            noise_calibration=calibration([item.source_id for item in source], sigma), outside_known=True)

    def test_fixed_color_profile_matches_direct_weighted_source_equations(self):
        rng = np.random.default_rng(761)
        background = rng.uniform(10, 230, (11, 3))
        image = rng.uniform(20, 220, (11, 3))
        delta = image - background
        matrix = np.array([[1.2, -.3, .1], [-.3, .9, .2], [.1, .2, .9]])
        mean_b, mean_d = background.mean(axis=0), delta.mean(axis=0)
        db, dd = background - mean_b, delta - mean_d
        vb = np.einsum('ni,ij,nj->', db, matrix, db)
        vd = np.einsum('ni,ij,nj->', dd, matrix, dd)
        cov = np.einsum('ni,ij,nj->', db, matrix, dd)
        for color in rng.uniform(0, 255, (20, 3)):
            a, loss, _ = _profile_color(color, np.array([11]), mean_b[None], mean_d[None],
                np.array([vb]), np.array([vd]), np.array([cov]), matrix)
            difference = color - background
            expected = np.clip(np.einsum('ni,ij,nj->', difference, matrix, delta)
                               / np.einsum('ni,ij,nj->', difference, matrix, difference), 0, 1)
            residual = a[0] * difference - delta
            self.assertAlmostEqual(a[0], expected, places=12)
            self.assertAlmostEqual(loss[0], np.einsum('ni,ij,nj->', residual, matrix, residual), places=8)

    def test_zero_grain_reuses_baseline_arrays_and_certificate_exactly(self):
        source = source_control()
        baseline, fitted = self.baseline(source, 0), self.fit(source, 0)
        for name in ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio'):
            self.assertEqual(getattr(baseline, name).tobytes(), getattr(fitted, name).tobytes())
        self.assertEqual(fitted.report['solver'], baseline.report['solver'])
        self.assertFalse(fitted.report['foreground_cohort_prior']['active'])

    def test_actual_noisy_training_control_report_is_json_serializable(self):
        from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise
        from eval.color_line_fixture import make_color_line_case
        case = make_color_line_case(noise='shared_bgr')
        source = tuple(CompositeObservation(**vars(observation)) for observation in case.training.observations)
        noise = calibrate_noise(source, config=NoiseCalibrationConfig(tile_size=12, coarse_sigma=1.))
        fitted = fit_foreground_cohort_integer_drawing(source, case.training.local_shape,
            noise_calibration=noise, outside_known=True)
        self.assertTrue(fitted.report['foreground_cohort_prior']['active'])
        self.assertIs(type(fitted.report['solver']['converged']), bool)
        self.assertIs(type(fitted.report['solver']['stationarity_maximum']), float)
        encoded = json.dumps(fitted.report, allow_nan=False)
        self.assertIn('foreground_cohort_prior', json.loads(encoded))

    def test_rich_background_donors_correct_weak_neighbor_with_cost_bound(self):
        source = source_control()
        baseline, fitted = self.baseline(source), self.fit(source)
        self.assertLess(float(baseline.alpha[0, 2]), .9)
        self.assertGreater(float(fitted.alpha[0, 2]), .99)
        prior = fitted.report['foreground_cohort_prior']
        self.assertGreaterEqual(prior['donor_count'], 3)
        self.assertGreater(prior['modified_pixels'], 0)
        for recipient in prior['recipients']:
            limit = recipient['allowance'] + recipient['numerical_cost_allowance']
            self.assertLessEqual(recipient['cost_increase'], limit)
            self.assertLessEqual(recipient['emitted_cost_increase'], limit)
        for name in ('supported', 'observation_count', 'information_ratio'):
            np.testing.assert_array_equal(getattr(baseline, name), getattr(fitted, name))
        self.assertEqual(fitted.report['global_observability'], baseline.report['global_observability'])
        self.assertEqual(fitted.report['covariance_metric'], baseline.report['covariance_metric'])
        json.dumps(fitted.report, allow_nan=False)

    def test_distinct_single_pixel_partial_color_keeps_singleton(self):
        source = source_control(distinct=True)
        baseline, fitted = self.baseline(source), self.fit(source)
        self.assertEqual(fitted.alpha[0, 2].tobytes(), baseline.alpha[0, 2].tobytes())
        self.assertEqual(fitted.premultiplied[0, 2].tobytes(), baseline.premultiplied[0, 2].tobytes())
        prior = fitted.report['foreground_cohort_prior']
        self.assertEqual(prior['reason_map'][0][2], prior['reason_codes']['rejected_cost'])

    def test_two_source_compatible_colors_keep_ambiguous_recipient_singleton(self):
        source = source_control(ambiguous=True)
        baseline, fitted = self.baseline(source), self.fit(source)
        prior = fitted.report['foreground_cohort_prior']
        self.assertEqual(prior['reason_map'][0][3], prior['reason_codes']['ambiguous'])
        self.assertEqual(fitted.alpha[0, 3].tobytes(), baseline.alpha[0, 3].tobytes())
        self.assertEqual(fitted.premultiplied[0, 3].tobytes(), baseline.premultiplied[0, 3].tobytes())

    def test_no_informative_donors_is_not_promoted_to_recovery(self):
        source = source_control(all_weak=True)
        baseline, fitted = self.baseline(source), self.fit(source)
        self.assertEqual(fitted.report['foreground_cohort_prior']['donor_count'], 0)
        self.assertEqual(fitted.report['solver'], baseline.report['solver'])
        np.testing.assert_array_equal(fitted.alpha, baseline.alpha)
        np.testing.assert_array_equal(fitted.premultiplied, baseline.premultiplied)

    def test_unseen_pixel_and_original_sources_remain_unchanged(self):
        source = source_control(hidden=True)
        snapshots = [(item.image.tobytes(), item.background.tobytes(), item.unoccluded.tobytes()) for item in source]
        fitted = self.fit(source)
        self.assertFalse(fitted.supported[0, -1])
        self.assertEqual(fitted.observation_count[0, -1], 0)
        self.assertEqual(snapshots, [(item.image.tobytes(), item.background.tobytes(), item.unoccluded.tobytes()) for item in source])

    def test_final_source_sse_report_matches_original_observation_replay(self):
        source = source_control()
        fitted = self.fit(source)
        squared = 0.
        for item in source:
            predicted = fitted.premultiplied + (1 - fitted.alpha[..., None]) * item.background
            squared += float(np.sum((predicted.astype(float) - item.image) ** 2))
        self.assertAlmostEqual(fitted.report['solver']['equation_squared_error'], squared / 255. ** 2, places=9)
        self.assertFalse(fitted.report['solver']['global_joint_optimum_claimed'])

    def test_opacity_seeds_foreign_sources_and_invalid_settings_are_rejected(self):
        source = source_control()
        mask = np.ones_like(source[0].unoccluded)
        with self.assertRaisesRegex(ValueError, 'opacity seeds'):
            self.fit((replace(source[0], known_opaque=mask), *source[1:]))
        with self.assertRaisesRegex(ValueError, 'calibration training'):
            fit_foreground_cohort_integer_drawing(source, (1, 5), noise_calibration=calibration([99]))
        with self.assertRaisesRegex(ValueError, 'chronological'):
            self.fit(source[::-1])
        for kwargs in (dict(radius=0), dict(minimum_donors=True), dict(allowance_factor=0),
                       dict(donor_alpha_lower_bound=1), dict(maximum_color_radius=float('nan'))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ForegroundCohortConfig(**kwargs)
        with self.assertRaisesRegex(ValueError, 'maximum_pixels'):
            self.fit(source, cohort_config=ForegroundCohortConfig(maximum_pixels=4))


if __name__ == '__main__':
    unittest.main()
