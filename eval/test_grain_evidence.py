import json
import unittest

import cv2
import numpy as np

from cadence.grain import profile_grain
from cadence.motion_evidence import (AMBIGUOUS, UNEXPLAINED, compare_grain_motion_pixels,
                                     compare_motion_pixels)


def translation(x=0, y=0):
    matrix = np.eye(3)
    matrix[:2, 2] = [x, y]
    return matrix


def grain(seed=416, sigma=2., radius=1.2, shape=(160, 256)):
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.normal(size=shape).astype(np.float32), (0, 0), radius)
    image *= sigma / image.std()
    return np.repeat(image[..., None], 3, axis=2)


class GrainEvidenceTests(unittest.TestCase):
    def test_correlated_locked_grain_is_not_structural_identity(self):
        first = 120 + grain()
        matrices = [translation(), translation(6)]
        old = compare_motion_pixels(first, first, matrices)
        new = compare_grain_motion_pixels(first, first, matrices)
        self.assertGreater((old.labels[32:-32, 32:-32] >= 0).mean(), .4)
        self.assertLess((new.labels[32:-32, 32:-32] >= 0).mean(), .001)
        self.assertGreater(new.noise_sigma, 1.5)
        self.assertLess(old.noise_sigma, .2)

    def test_independent_correlated_grain_is_mostly_compatible_and_ambiguous(self):
        first, second = 120 + grain(), 120 + grain(seed=981)
        result = compare_grain_motion_pixels(first, second, [translation(), translation(6)])
        interior = result.labels[32:-32, 32:-32]
        self.assertGreater((interior == AMBIGUOUS).mean(), .97)
        self.assertLess((interior >= 0).mean(), .001)

    def test_six_level_ink_change_survives_correlated_grain_tolerance(self):
        first = 120 + grain(radius=1.7)
        second = first.copy()
        second[80, 55:145] += 6
        result = compare_grain_motion_pixels(first, second, [translation()])
        self.assertGreater(result.fit_tolerance, 3.)
        self.assertTrue((result.fine_z[0, 80, 64:136] > result.fine_limit).all())
        self.assertTrue((result.labels[80, 64:136] == UNEXPLAINED).all())

    def test_strong_real_outline_keeps_motion_evidence_with_grain(self):
        first = np.full((192, 256, 3), 120, np.float32)
        cv2.rectangle(first, (72, 54), (170, 145), (55, 55, 55), 2)
        second = cv2.warpAffine(first, translation(6)[:2], (256, 192), borderMode=cv2.BORDER_REFLECT_101)
        first += grain(shape=(192, 256))
        second += grain(seed=510, shape=(192, 256))
        result = compare_grain_motion_pixels(first, second, [translation(6), translation()])
        vertical = np.concatenate((result.labels[62:138, 77:80], result.labels[62:138, 175:178]))
        self.assertGreater((vertical == 0).mean(), .98)
        # Straight horizontal ink cannot establish displacement along itself.
        horizontal = np.concatenate((result.labels[53:56, 90:160], result.labels[144:147, 90:160]))
        self.assertTrue((horizontal == AMBIGUOUS).all())

    def test_calibration_cannot_see_candidate_transforms_or_input_mutation(self):
        first = 120 + grain()
        second = first.copy()
        originals = first.copy(), second.copy()
        a = compare_grain_motion_pixels(first, second, [translation(), translation(6)])
        b = compare_grain_motion_pixels(first, second, [translation(6), translation()])
        np.testing.assert_array_equal(a.profiles[0].calibration, b.profiles[0].calibration)
        np.testing.assert_array_equal(a.profiles[0].band_sigma, b.profiles[0].band_sigma)
        np.testing.assert_array_equal(a.fine_z[0], b.fine_z[1])
        np.testing.assert_array_equal(first, originals[0])
        np.testing.assert_array_equal(second, originals[1])

    def test_finite_json_and_no_certification_when_calibration_is_too_small(self):
        first = np.full((48, 64, 3), 120, np.float32)
        result = compare_grain_motion_pixels(first, first, [translation()])
        self.assertFalse(result.profiles[0].reliable)
        self.assertFalse(result.calibrated.any())
        self.assertFalse((result.labels >= 0).any())
        json.dumps(result.summary(), allow_nan=False)

    def test_profile_uses_finite_complete_source_tiles_and_readonly_arrays(self):
        profile = profile_grain(120 + grain())
        self.assertTrue(profile.reliable)
        self.assertFalse(profile.calibration[:32].any())
        self.assertFalse(profile.calibration[-32:].any())
        for value in (profile.calibration, profile.residual, profile.band_sigma):
            self.assertFalse(value.flags.writeable)


if __name__ == '__main__':
    unittest.main()
