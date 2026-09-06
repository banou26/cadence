import unittest

import cv2
import numpy as np

from cadence.motion_evidence import (AMBIGUOUS, UNEXPLAINED, UNOBSERVED,
                                     compare_motion_pixels)


def shift(x, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def texture(seed=9):
    rng = np.random.default_rng(seed)
    image = rng.uniform(30, 220, (96, 160, 3)).astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), 1.3)


class MotionEvidenceTests(unittest.TestCase):
    def test_distinct_motions_explain_separate_textured_regions(self):
        first = texture()
        second = np.zeros_like(first)
        second[:, 4:80] = first[:, :76]
        second[:, 80:156] = first[:, 84:]
        evidence = compare_motion_pixels(first, second, [shift(4), shift(-4), shift(0)])
        self.assertTrue((evidence.labels[12:-12, 16:64] == 0).all())
        self.assertTrue((evidence.labels[12:-12, 96:144] == 1).all())

    def test_flat_color_agreement_is_not_a_motion_measurement(self):
        first = np.full((64, 96, 3), 71, np.float32)
        for matrices in ([shift(0)], [shift(0), shift(3)]):
            evidence = compare_motion_pixels(first, first, matrices)
            self.assertTrue((evidence.labels[12:-12, 12:-12] == AMBIGUOUS).all())
            self.assertFalse((evidence.labels >= 0).any())

    def test_changed_art_is_unexplained_not_assigned_a_winning_wrong_motion(self):
        first, second = texture(), texture(17)
        second[20:76, 40:120] = 240
        result = compare_motion_pixels(first, second, [shift(0), shift(6)])
        self.assertTrue((result.labels[30:66, 50:110] == UNEXPLAINED).all())

    def test_independent_noise_uses_diagnostics_without_modifying_input(self):
        rng = np.random.default_rng(45)
        original = texture()
        first = np.clip(original + rng.normal(0, 2, original.shape), 0, 255).astype(np.float32)
        second = cv2.warpAffine(original, shift(4)[:2], (160, 96))
        second = np.clip(second + rng.normal(0, 2, second.shape), 0, 255).astype(np.float32)
        before = first.copy(), second.copy()
        result = compare_motion_pixels(first, second, [shift(4), shift(0)])
        self.assertGreater((result.labels[12:-12, 16:-12] == 0).mean(), .95)
        self.assertGreater(result.noise_sigma, 1.)
        np.testing.assert_array_equal(first, before[0])
        np.testing.assert_array_equal(second, before[1])

    def test_missing_competitor_footprint_cannot_prove_uniqueness(self):
        first = texture()
        result = compare_motion_pixels(first, first, [shift(0), shift(50)])
        self.assertTrue((result.labels[12:-12, 12:40] == AMBIGUOUS).all())

    def test_periodic_texture_keeps_indistinguishable_motions_ambiguous(self):
        first = texture()[:, :16]
        first = np.tile(first, (1, 10, 1))
        result = compare_motion_pixels(first, first, [shift(0), shift(16)])
        self.assertTrue((result.labels[12:-12, 32:-12] == AMBIGUOUS).all())

    def test_empty_models_do_not_invent_identity(self):
        result = compare_motion_pixels(texture(), texture(), [])
        self.assertTrue((result.labels == UNOBSERVED).all())
        self.assertEqual(result.compatible.shape, (0, 96, 160))

    def test_unfitted_identity_can_veto_but_not_become_a_measured_label(self):
        first = texture()
        result = compare_motion_pixels(first, first, [shift(4), shift(0)], measured=[True, False])
        self.assertTrue((result.labels[12:-12, 16:-12] == AMBIGUOUS).all())
        self.assertFalse((result.labels >= 0).any())
        self.assertTrue(result.compatible[1, 12:-12, 16:-12].all())

    def test_null_can_withhold_a_measured_match_when_pixels_cannot_distinguish_it(self):
        first = np.tile(texture()[:, :16], (1, 10, 1))
        result = compare_motion_pixels(first, first, [shift(16), shift(0)], measured=[True, False])
        self.assertTrue((result.labels[12:-12, 32:-12] == AMBIGUOUS).all())

    def test_filters_follow_scale_warp_and_require_complete_footprint(self):
        first = texture()
        matrix = np.array([[1.1, 0, -8], [0, 1.1, -5], [0, 0, 1]])
        second = cv2.warpAffine(first, matrix[:2], (160, 96), flags=cv2.INTER_LINEAR)
        result = compare_motion_pixels(first, second, [matrix])
        self.assertEqual(float(result.residuals[result.valid].max()), 0.)
        self.assertTrue((result.labels[:6] == UNOBSERVED).all())

    def test_rejects_nonfinite_or_non_similarity_input(self):
        first = texture()
        with self.assertRaises(ValueError):
            compare_motion_pixels(first * np.nan, first, [shift(0)])
        with self.assertRaises(ValueError):
            compare_motion_pixels(first, first, [np.diag([1, 2, 1])])
        with self.assertRaises(ValueError):
            compare_motion_pixels(first, first, [shift(0)], minimum_margin=0)


if __name__ == '__main__':
    unittest.main()
