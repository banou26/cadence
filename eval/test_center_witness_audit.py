"""Independent controls for a raw-center veto without boundary erosion."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.motion_evidence import AMBIGUOUS, compare_grain_motion_pixels
from cadence.center_evidence import restrict_motion_centers, restrict_reciprocal_centers
from eval.test_grain_audit import colored_grain, shift
from probes.probe_center_witness import center_witness


def reciprocal_fixture(first, second, matrices, selected):
    original = compare_grain_motion_pixels(first, second, matrices)
    centers = restrict_motion_centers(first, second, original)
    labels = np.full(first.shape[:2], AMBIGUOUS, np.int16)
    labels[selected] = 0
    # Isolate the reciprocal sampling math from the upstream acceptance tests.
    return replace(centers, labels=labels,
                   source_band_sigma=np.full(centers.source_band_sigma.shape, .25, np.float32))


def remap_reciprocal_counts(first, second, evidence, target_sigma=.25):
    """Independent direct coordinates, never the canonical composed warp matrix."""
    h, w = first.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float64)
    points = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    expected = np.full((len(evidence.matrices), h, w), -1, np.int16)
    known = np.zeros(expected.shape, bool)
    for index, matrix in enumerate(evidence.matrices):
        selected = evidence.labels == index
        q = points @ np.linalg.inv(matrix).T
        source = cv2.remap(first, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        complete = evidence.center_valid[index].copy()
        counts = np.zeros((h, w), np.int16)
        for competitor in evidence.matrices:
            target_point = q @ competitor.T
            map_x = target_point[..., 0].astype(np.float32)
            map_y = target_point[..., 1].astype(np.float32)
            target = cv2.remap(second, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            footprint = cv2.remap(np.ones((h, w), np.float32), map_x, map_y,
                                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) == 1
            complete &= footprint
            b, g, r = np.moveaxis(source - target, -1, 0)
            residual = np.stack((b, g, r, (b - r) / 2, g - (b + r) / 2), axis=-1)
            scale = np.maximum(evidence.source_band_sigma[index, 0] + target_sigma, .5)
            counts += footprint & ((np.abs(residual) / scale).max(axis=2) <= evidence.center_limit)
        known[index, selected] = complete[selected]
        expected[index, selected & complete] = counts[selected & complete]
    return expected, known


class CenterWitnessAuditTests(unittest.TestCase):
    def test_alternative_center_fit_vetoes_even_with_failed_patch(self):
        frame = np.full((192, 256, 3), 120, np.float32)
        evidence = compare_grain_motion_pixels(frame, frame, [shift(), shift(6)])
        labels = evidence.labels.copy()
        labels[96, 128] = 1
        compatible = evidence.compatible.copy()
        compatible[0, 96, 128] = False
        fine = evidence.fine_z.copy()
        fine[0, 96, 128] = 100
        evidence = replace(evidence, labels=labels, compatible=compatible, fine_z=fine)
        result = center_witness(frame, frame, evidence)
        self.assertTrue(result.compatible[:, 96, 128].all())
        self.assertEqual(result.labels[96, 128], AMBIGUOUS)

    def test_clean_one_pixel_ink_is_not_eroded(self):
        first = np.full((192, 256, 3), 120, np.float32)
        cv2.line(first, (70, 70), (180, 115), (108, 108, 108), 1)
        second = cv2.warpAffine(first, shift(6)[:2], first.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
        evidence = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        result = center_witness(first, second, evidence)
        ink = second[..., 0] < 120
        self.assertGreater(int((evidence.labels[ink] == 1).sum()), 100)
        np.testing.assert_array_equal(result.labels[ink], evidence.labels[ink])

    def test_colored_grain_does_not_remove_existing_faint_ink_centers(self):
        clean = np.full((192, 256, 3), 120, np.float32)
        cv2.line(clean, (70, 70), (180, 115), (108, 108, 108), 1)
        moved = cv2.warpAffine(clean, shift(6)[:2], clean.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
        noise = colored_grain()
        first, second = clean + noise, moved + noise
        evidence = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        result = center_witness(first, second, evidence)
        ink = moved[..., 0] < 120
        self.assertGreater(int((evidence.labels[ink] == 1).sum()), 90)
        np.testing.assert_array_equal(result.labels[ink], evidence.labels[ink])

    def test_unknown_alternative_calibration_cannot_certify_center(self):
        frame = 120 + colored_grain()
        evidence = compare_grain_motion_pixels(frame, frame, [shift(), shift(6)])
        calibrated = evidence.calibrated.copy()
        calibrated[1] = False
        labels = evidence.labels.copy()
        labels[96, 128] = 0
        result = center_witness(frame, frame, replace(evidence, labels=labels, calibrated=calibrated))
        self.assertFalse(result.valid[1].any())
        self.assertTrue(np.isinf(result.raw_z[1]).all())
        self.assertEqual(result.labels[96, 128], AMBIGUOUS)

    def test_raw_center_footprint_is_bilinear_without_erosion(self):
        frame = np.full((192, 256, 3), 120, np.float32)
        evidence = compare_grain_motion_pixels(frame, frame, [shift(.5)])
        result = center_witness(frame, frame, evidence)
        self.assertFalse(result.valid[0, 0, 0])
        self.assertTrue(result.valid[0, 0, 1])
        self.assertTrue(result.valid[0, -1, -1])
        self.assertFalse(evidence.valid[0, 0, 1])

    def test_null_candidate_is_a_center_counterexample(self):
        frame = np.full((192, 256, 3), 120, np.float32)
        evidence = compare_grain_motion_pixels(frame, frame, [shift(), shift(6)],
                                               measured=np.array([False, True]))
        labels = evidence.labels.copy()
        labels[96, 128] = 1
        result = center_witness(frame, frame, replace(evidence, labels=labels))
        self.assertTrue(result.compatible[0, 96, 128])
        self.assertEqual(result.labels[96, 128], AMBIGUOUS)

    def test_never_adds_labels_or_changes_source_rgb(self):
        first = 120 + colored_grain()
        second = first.copy()
        second[96, 117:123] -= 6
        copies = first.copy(), second.copy()
        evidence = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        result = center_witness(first, second, evidence)
        np.testing.assert_array_equal(first, copies[0])
        np.testing.assert_array_equal(second, copies[1])
        self.assertTrue(((result.labels < 0) | (result.labels == evidence.labels)).all())
        for value in (result.labels, result.raw_z, result.valid, result.compatible, result.retained):
            self.assertFalse(value.flags.writeable)


class ReciprocalCenterAuditTests(unittest.TestCase):
    def test_noncommuting_similarity_matches_direct_coordinate_remap(self):
        rng = np.random.default_rng(1931)
        first = rng.integers(40, 210, (192, 256, 3)).astype(np.float32)
        second = rng.integers(40, 210, first.shape).astype(np.float32)
        matrices = [shift(6, 4), np.array([[0, -1, 225], [1, 0, -35], [0, 0, 1]], np.float64)]
        color = first[92, 122].copy()
        second[96, 128] = color
        second[87, 133] = color
        second[89, 123] = 255 - color
        selected = np.zeros(first.shape[:2], bool)
        selected[96, 128] = True
        centers = reciprocal_fixture(first, second, matrices, selected)
        expected, known = remap_reciprocal_counts(first, second, centers)
        self.assertEqual(expected[0, 96, 128], 2)
        self.assertGreater(float(np.abs(second[89, 123] - color).max()), 4)
        with patch('cadence.center_evidence.transported_band_sigma',
                   return_value=(np.full((1, 5), .25, np.float32), True)):
            result = restrict_reciprocal_centers(first, second, centers)
        np.testing.assert_array_equal(result.reciprocal_counts, expected)
        np.testing.assert_array_equal(result.reciprocal_known, known)
        self.assertEqual(result.labels[96, 128], AMBIGUOUS)

    def test_scaled_sampling_matches_direct_coordinate_remap(self):
        rng = np.random.default_rng(3138)
        first = rng.integers(40, 210, (192, 256, 3)).astype(np.float32)
        matrices = [np.array([[2, 0, -64], [0, 2, -32], [0, 0, 1]], np.float64),
                    np.array([[0, -1, 225], [1, 0, -35], [0, 0, 1]], np.float64)]
        second = cv2.warpAffine(first, matrices[0][:2], first.shape[1::-1], flags=cv2.INTER_LINEAR)
        selected = np.zeros(first.shape[:2], bool)
        selected[50:145, 65:190] = True
        centers = reciprocal_fixture(first, second, matrices, selected)
        expected, known = remap_reciprocal_counts(first, second, centers)
        self.assertGreater(int(known.sum()), 1000)
        with patch('cadence.center_evidence.transported_band_sigma',
                   return_value=(np.full((1, 5), .25, np.float32), True)):
            result = restrict_reciprocal_centers(first, second, centers)
        np.testing.assert_array_equal(result.reciprocal_counts, expected)
        np.testing.assert_array_equal(result.reciprocal_known, known)

    def test_unobserved_target_alternative_withholds_instead_of_disagreeing(self):
        frame = np.full((192, 256, 3), 120, np.float32)
        selected = np.zeros(frame.shape[:2], bool)
        selected[96, 128] = True
        centers = reciprocal_fixture(frame, frame, [shift(), shift(1000)], selected)
        with patch('cadence.center_evidence.transported_band_sigma',
                   return_value=(np.full((1, 5), .25, np.float32), True)):
            result = restrict_reciprocal_centers(frame, frame, centers)
        self.assertFalse(result.reciprocal_known[0, 96, 128])
        self.assertEqual(result.reciprocal_counts[0, 96, 128], -1)
        self.assertEqual(result.labels[96, 128], AMBIGUOUS)

    def test_unavailable_target_calibration_does_not_become_zero_matches(self):
        frame = np.full((192, 256, 3), 120, np.float32)
        selected = np.zeros(frame.shape[:2], bool)
        selected[96, 128] = True
        centers = reciprocal_fixture(frame, frame, [shift(), shift(6)], selected)

        def calibration(profile, matrix, *, raw_only=False):
            self.assertTrue(raw_only)
            if np.array_equal(matrix, np.eye(3)):
                return np.full((1, 5), .25, np.float32), True
            return np.full((1, 5), np.inf, np.float32), False

        with patch('cadence.center_evidence.transported_band_sigma', side_effect=calibration):
            result = restrict_reciprocal_centers(frame, frame, centers)
        self.assertFalse(result.reciprocal_known[0, 96, 128])
        self.assertEqual(result.reciprocal_counts[0, 96, 128], -1)
        self.assertEqual(result.summary()['reciprocal_known_pixels'], 0)
        self.assertEqual(result.labels[96, 128], AMBIGUOUS)

    def test_real_clean_thin_ink_and_source_rgb_are_preserved(self):
        first = np.full((192, 256, 3), 120, np.float32)
        cv2.line(first, (70, 70), (180, 115), (108, 108, 108), 1)
        second = cv2.warpAffine(first, shift(6)[:2], first.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
        copies = first.copy(), second.copy()
        original = compare_grain_motion_pixels(first, second, [shift(), shift(6)])
        centers = restrict_motion_centers(first, second, original)
        result = restrict_reciprocal_centers(first, second, centers)
        ink = second[..., 0] < 120
        self.assertEqual(int((result.labels[ink] == 1).sum()), 111)
        np.testing.assert_array_equal(result.labels[ink], centers.labels[ink])
        np.testing.assert_array_equal(first, copies[0])
        np.testing.assert_array_equal(second, copies[1])
        self.assertTrue(((result.labels < 0) | (result.labels == centers.labels)).all())
        np.testing.assert_array_equal(result.labels[centers.labels < 0], centers.labels[centers.labels < 0])
        self.assertTrue((result.reciprocal_counts[:, centers.labels < 0] == -1).all())
        for array in (result.labels, result.reciprocal_counts, result.reciprocal_known):
            self.assertFalse(array.flags.writeable)


if __name__ == '__main__':
    unittest.main()
