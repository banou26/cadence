from dataclasses import replace
import json
import unittest

import cv2
import numpy as np

from cadence.center_evidence import restrict_motion_centers, restrict_reciprocal_centers
from cadence.grain import transported_band_sigma
from cadence.motion_evidence import AMBIGUOUS, compare_grain_motion_pixels


def shift(x=0):
    matrix = np.eye(3)
    matrix[0, 2] = x
    return matrix


class CenterEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.first = np.full((160, 224, 3), 120, np.float32)
        cv2.rectangle(self.first, (72, 52), (134, 113), (35, 55, 75), 2)
        self.second = cv2.warpAffine(self.first, shift(5)[:2], (224, 160))
        self.base = compare_grain_motion_pixels(self.first, self.second, [shift(5), shift()])

    def test_neighborhood_failure_cannot_exclude_a_plausible_center_alternative(self):
        labels = self.base.labels.copy()
        labels[80, 40] = 0
        compatible = self.base.compatible.copy()
        compatible[:, 80, 40] = [True, False]
        fine = self.base.fine_z.copy()
        fine[1, 80, 40] = 100
        base = replace(self.base, labels=labels, compatible=compatible, fine_z=fine)
        result = restrict_motion_centers(self.first, self.second, base)
        self.assertTrue(result.center_compatible[:, 80, 40].all())
        self.assertEqual(result.labels[80, 40], AMBIGUOUS)

    def test_restriction_never_adds_or_switches_a_label(self):
        result = restrict_motion_centers(self.first, self.second, self.base)
        unique = result.labels >= 0
        np.testing.assert_array_equal(result.labels[unique], self.base.labels[unique])
        np.testing.assert_array_equal(result.labels[self.base.labels < 0], self.base.labels[self.base.labels < 0])
        self.assertTrue(unique.any())

    def test_one_pixel_diagonal_is_not_removed_by_an_interior_erosion(self):
        first = np.full((160, 224, 3), 120, np.float32)
        cv2.line(first, (70, 50), (120, 100), (30, 50, 70), 1)
        second = cv2.warpAffine(first, shift(5)[:2], (224, 160))
        base = compare_grain_motion_pixels(first, second, [shift(5), shift()])
        result = restrict_motion_centers(first, second, base)
        yy = np.arange(56, 95)
        xx = yy + 25
        self.assertGreater((result.labels[yy, xx] == 0).mean(), .95)

    def test_unavailable_competitor_withholds_instead_of_certifying_uniqueness(self):
        base = replace(self.base, calibrated=np.array([True, False]))
        result = restrict_motion_centers(self.first, self.second, base)
        self.assertFalse((result.labels >= 0).any())
        self.assertTrue(np.isinf(result.center_z[1]).all())
        self.assertFalse(result.center_valid[1].any())

    def test_no_candidates_and_strict_json(self):
        base = compare_grain_motion_pixels(self.first, self.second, [])
        result = restrict_motion_centers(self.first, self.second, base)
        self.assertEqual(result.center_z.shape, (0, 160, 224))
        np.testing.assert_array_equal(result.labels, base.labels)
        json.dumps(result.summary(), allow_nan=False)

    def test_source_pixels_calibration_and_original_evidence_are_unchanged(self):
        originals = self.first.copy(), self.second.copy(), self.base.labels.copy()
        result = restrict_motion_centers(self.first, self.second, self.base)
        for actual, expected in zip((self.first, self.second, self.base.labels), originals):
            np.testing.assert_array_equal(actual, expected)
        self.assertIs(result.profiles, self.base.profiles)
        self.assertIs(result.fine_z, self.base.fine_z)
        for value in (result.labels, result.center_z, result.center_valid, result.center_compatible):
            self.assertFalse(value.flags.writeable)

    def test_candidate_order_and_unmeasured_null_are_respected(self):
        a = restrict_motion_centers(self.first, self.second, self.base)
        other = compare_grain_motion_pixels(self.first, self.second, [shift(), shift(5)],
                                            measured=np.array([False, True]))
        b = restrict_motion_centers(self.first, self.second, other)
        np.testing.assert_array_equal(a.center_z[0], b.center_z[1])
        self.assertFalse((b.labels == 0).any())

    def test_invalid_limit_shape_and_repeat_application_are_rejected(self):
        for limit in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                restrict_motion_centers(self.first, self.second, self.base, limit=limit)
        with self.assertRaises(ValueError):
            restrict_motion_centers(self.first[:80], self.second[:80], self.base)
        result = restrict_motion_centers(self.first, self.second, self.base)
        with self.assertRaises(ValueError):
            restrict_motion_centers(self.first, self.second, result)

    def test_raw_only_transport_is_identical_to_original_first_band(self):
        full, reliable = transported_band_sigma(self.base.profiles[0], shift(5))
        raw, raw_reliable = transported_band_sigma(self.base.profiles[0], shift(5), raw_only=True)
        self.assertEqual(reliable, raw_reliable)
        np.testing.assert_array_equal(raw[0], full[0])

    def test_reciprocal_check_retains_exact_thin_ink_but_never_adds_labels(self):
        first = np.full((160, 224, 3), 120, np.float32)
        cv2.line(first, (70, 50), (120, 100), (30, 50, 70), 1)
        second = cv2.warpAffine(first, shift(5)[:2], (224, 160))
        base = compare_grain_motion_pixels(first, second, [shift(5), shift()])
        center = restrict_motion_centers(first, second, base)
        result = restrict_reciprocal_centers(first, second, center)
        unique = result.labels >= 0
        np.testing.assert_array_equal(result.labels[unique], center.labels[unique])
        yy = np.arange(56, 95)
        self.assertGreater((result.labels[yy, yy + 25] == 0).mean(), .95)
        self.assertTrue((result.reciprocal_counts[:, center.labels < 0] == -1).all())
        json.dumps(result.summary(), allow_nan=False)

    def test_reciprocal_veto_rejects_a_revealed_background_alias(self):
        first = np.full((160, 224, 3), 120, np.float32)
        second = first.copy()
        first[64:105, 95:120] = 30
        second[64:105, 100:125] = 30
        base = compare_grain_motion_pixels(first, second, [shift(5), shift()])
        labels = base.labels.copy()
        labels[80, 97] = 0
        base = replace(base, labels=labels)
        center = restrict_motion_centers(first, second, base)
        self.assertEqual(center.labels[80, 97], 0)
        result = restrict_reciprocal_centers(first, second, center)
        self.assertTrue(result.reciprocal_known[0, 80, 97])
        self.assertEqual(result.reciprocal_counts[0, 80, 97], 2)
        self.assertEqual(result.labels[80, 97], AMBIGUOUS)

    def test_reciprocal_empty_and_invalid_inputs(self):
        base = compare_grain_motion_pixels(self.first, self.second, [])
        center = restrict_motion_centers(self.first, self.second, base)
        result = restrict_reciprocal_centers(self.first, self.second, center)
        self.assertEqual(result.reciprocal_counts.shape, (0, 160, 224))
        for limit in (0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                restrict_reciprocal_centers(self.first, self.second, center, limit=limit)
        with self.assertRaises(ValueError):
            restrict_reciprocal_centers(self.first, self.second, result)


if __name__ == '__main__':
    unittest.main()
