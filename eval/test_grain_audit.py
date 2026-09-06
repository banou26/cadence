"""Independent correlated-grain and weak-ink controls for analysis-only evidence."""
import json
import unittest

import cv2
import numpy as np

from cadence.grain import profile_grain, transported_band_sigma
from cadence.motion_evidence import (UNEXPLAINED, compare_grain_motion_pixels,
                                     compare_motion_pixels)


def shift(x=0, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def colored_grain(amplitude=1., shape=(192, 256), seed=802):
    rng = np.random.default_rng(seed)
    field = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), 1.2)
    field *= amplitude / field.std()
    return np.repeat(field[..., None], 3, axis=2)


class GrainEvidenceAuditTests(unittest.TestCase):
    def test_locked_colored_grain_loses_false_motion_votes(self):
        frame = 120 + colored_grain(2)
        matrices = [shift(), shift(6)]
        iid = compare_motion_pixels(frame, frame, matrices)
        result = compare_grain_motion_pixels(frame, frame, matrices)
        interior = np.s_[32:-32, 32:-32]
        self.assertGreater(float((iid.labels[interior] >= 0).mean()), .5)
        self.assertLess(float((result.labels[interior] >= 0).mean()), .001)
        self.assertTrue(all(profile.reliable for profile in result.profiles))
        self.assertGreater(result.noise_sigma, 1.5)
        self.assertLess(iid.noise_sigma, .2)

    def test_one_pixel_low_contrast_stroke_keeps_correct_motion_support(self):
        noise = colored_grain()
        clean = np.full(noise.shape, 120, np.float32)
        cv2.line(clean, (70, 70), (180, 115), (108, 108, 108), 1)
        moved = cv2.warpAffine(clean, shift(6)[:2], clean.shape[1::-1],
                               borderMode=cv2.BORDER_REFLECT_101)
        result = compare_grain_motion_pixels(clean + noise, moved + noise, [shift(), shift(6)])
        scope = np.zeros(clean.shape[:2], np.uint8)
        cv2.line(scope, (76, 70), (186, 115), 1, 3)
        scope = scope.astype(bool)
        self.assertGreater(float((result.labels[scope] == 1).mean()), .45)
        self.assertLess(float((result.labels[scope] == 0).mean()), .01)
        self.assertTrue((result.fine_z[1, scope] <= result.fine_limit).all())

    def test_six_level_mouth_redraw_vetoes_a_coarse_compatible_match(self):
        first = 120 + colored_grain()
        second = first.copy()
        second[96, 117:123] -= 6
        result = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        changed = np.s_[96, 117:123]
        self.assertTrue((result.residuals[0][changed] < result.fit_tolerance).all())
        self.assertTrue((result.fine_z[0][changed] > result.fine_limit).all())
        self.assertFalse(result.compatible[0][changed].any())
        self.assertTrue((result.labels[changed] == UNEXPLAINED).all())
        np.testing.assert_array_equal(result.fine_z[0, 40:70, 40:70], 0)

    def test_opponent_color_change_is_not_hidden_by_correlated_rgb_noise(self):
        first = 120 + colored_grain(2)
        second = first.copy()
        second[96, 117:123, 0] += 6
        result = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        self.assertTrue((result.fine_z[0, 96, 117:123] > result.fine_limit).all())
        self.assertFalse(result.compatible[0, 96, 117:123].any())

    def test_calibration_does_not_depend_on_winning_candidate_or_order(self):
        first = 120 + colored_grain(2)
        second = 120 + colored_grain(2, seed=991)
        original = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        changed = compare_grain_motion_pixels(first, second, [shift(-11), shift(6), shift()])
        for before, after in zip(original.profiles, changed.profiles):
            self.assertEqual(before.selected_tiles, after.selected_tiles)
            self.assertEqual(before.reliable, after.reliable)
            np.testing.assert_array_equal(before.calibration, after.calibration)
            np.testing.assert_array_equal(before.band_sigma, after.band_sigma)
            np.testing.assert_array_equal(before.residual, after.residual)
            self.assertEqual(before.filtered_sigma, after.filtered_sigma)
        np.testing.assert_array_equal(original.source_band_sigma, changed.source_band_sigma[[2, 1]])

    def test_no_calibration_support_cannot_become_measured_geometry(self):
        frame = 120 + colored_grain(shape=(64, 64))
        result = compare_grain_motion_pixels(frame, frame, [shift(), shift(6)])
        self.assertFalse(any(profile.reliable for profile in result.profiles))
        self.assertFalse((result.labels >= 0).any())
        full = profile_grain(120 + colored_grain())
        sigma, reliable = transported_band_sigma(full, shift(1000))
        self.assertFalse(reliable)
        self.assertTrue(np.isinf(sigma).all())

    def test_unavailable_profile_is_json_null_not_zero_agreement(self):
        frame = np.full((48, 64, 3), 120, np.float32)
        result = compare_grain_motion_pixels(frame, frame, [shift()])
        report = result.summary()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['calibrated_candidates'], [False])
        self.assertEqual(report['fine_disagreement_pixels'], [None])
        for key in ('noise_sigma', 'fit_tolerance', 'separation_margin', 'structure_floor'):
            self.assertIsNone(report[key])
        self.assertIsNone(report['profiles'][0]['filtered_sigma'])
        self.assertIsNone(report['profiles'][0]['band_sigma'][0][0])
        self.assertTrue(np.isinf(result.fine_z).all())
        self.assertFalse(result.compatible.any())
        self.assertFalse((result.labels >= 0).any())

    def test_failed_transport_calibration_keeps_visible_fine_evidence_unknown(self):
        frame = 120 + colored_grain()
        small = np.array([[.1, 0, 90], [0, .1, 70], [0, 0, 1]], np.float64)
        result = compare_grain_motion_pixels(frame, frame, [shift(), small])
        self.assertTrue(all(profile.reliable for profile in result.profiles))
        np.testing.assert_array_equal(result.calibrated, [True, False])
        self.assertTrue(result.valid[1].any())
        self.assertTrue(np.isinf(result.fine_z[1, result.valid[1]]).all())
        self.assertFalse(result.compatible[1].any())
        self.assertFalse((result.labels >= 0).any())
        report = result.summary()
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report['fine_disagreement_pixels'][1])
        self.assertTrue(all(value is None for band in report['source_band_sigma'][1]
                            for value in band))

    def test_original_rgb_and_returned_diagnostics_are_immutable(self):
        first = 120 + colored_grain(2)
        second = 120 + colored_grain(2, seed=991)
        saved = first.copy(), second.copy()
        result = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        np.testing.assert_array_equal(first, saved[0])
        np.testing.assert_array_equal(second, saved[1])
        for array in (result.fine_z, result.source_band_sigma, result.calibrated, result.residuals,
                      result.labels, result.compatible, result.valid):
            self.assertFalse(array.flags.writeable)
        for profile in result.profiles:
            self.assertFalse(profile.residual.flags.writeable)
            self.assertFalse(profile.calibration.flags.writeable)
            self.assertFalse(profile.band_sigma.flags.writeable)


if __name__ == '__main__':
    unittest.main()
