"""Actual-frame tracking controls, including abstention and no-pass semantics."""
import unittest

import cv2
import numpy as np

from probes.audit_video_motion import measure_patch, summarize_trace


def witness(x, y=0):
    return dict(status='measured', displacement_xy=[x, y])


class VideoMotionAuditTests(unittest.TestCase):
    def test_reset_is_flagged_without_calling_any_trace_quality_accepted(self):
        result = summarize_trace([witness(0), witness(0)],
                                 [witness(x) for x in [-2.3, -6.9, -11.5, -4.6, -9.1]])
        self.assertEqual(result['status'], 'held_art_reversal')
        self.assertFalse(result['quality_accepted'])
        self.assertAlmostEqual(result['reversals'][0]['displacement'], 6.9)

    def test_monotonic_and_frozen_sequences_are_not_misrepresented_as_success(self):
        for values in ([0, 1, 2, 3], [0, 0, 0, 0]):
            result = summarize_trace([witness(0), witness(0)], [witness(x) for x in values])
            self.assertEqual(result['status'], 'no_sampled_reversal')
            self.assertFalse(result['quality_accepted'])

    def test_weak_redrawn_and_insufficient_source_observations_abstain(self):
        cases = [([witness(0)], [witness(0)] * 3),
                 ([witness(0), witness(5)], [witness(0)] * 3),
                 ([witness(0)] * 2, [witness(0), dict(status='unobserved'), witness(2)])]
        for source, video in cases:
            self.assertEqual(summarize_trace(source, video)['status'], 'unobserved')

    def test_subpixel_tracking_noise_does_not_become_a_reset(self):
        result = summarize_trace([witness(0), witness(.02)],
                                 [witness(x) for x in [0, .02, -.01, .03, 0]])
        self.assertEqual(result['status'], 'no_sampled_reversal')

    def test_two_dimensional_and_paused_reset_is_found(self):
        result = summarize_trace([witness(0)] * 2,
                                 [witness(0, y) for y in [0, 3, 3, 1]])
        self.assertEqual(result['status'], 'held_art_reversal')
        self.assertEqual(result['reversals'][0]['axis'], 'y')

    def test_actual_shifted_pixels_recover_translation(self):
        rng = np.random.default_rng(81)
        image = cv2.GaussianBlur(rng.uniform(0, 255, (128, 160, 3)).astype(np.float32), (3, 3), .6)
        translated = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, -2]]), (160, 128))
        result = measure_patch(image, translated, (48, 40, 40, 40), (16, 16))
        self.assertEqual(result['status'], 'measured')
        np.testing.assert_allclose(result['displacement_xy'], [4, -2], atol=.05)

    def test_flat_pixels_and_changed_texture_abstain(self):
        flat = np.full((80, 100, 3), 120, np.float32)
        self.assertEqual(measure_patch(flat, flat, (20, 20, 32, 32))['status'], 'unobserved')
        rng = np.random.default_rng(20)
        first, second = [rng.uniform(0, 255, (80, 100, 3)).astype(np.float32) for _ in range(2)]
        self.assertEqual(measure_patch(first, second, (20, 20, 32, 32))['status'], 'unobserved')

    def test_identical_art_at_half_pixel_is_checked_after_subpixel_rasterization(self):
        image = np.random.default_rng(91).uniform(0, 255, (128, 160, 3)).astype(np.float32)
        target = cv2.warpAffine(image, np.float32([[1, 0, 4.5], [0, 1, 0]]), (160, 128))
        result = measure_patch(image, target, (48, 40, 40, 40), (16, 16))
        self.assertLess(result['correlation'], .98)
        self.assertEqual(result['status'], 'measured')
        self.assertGreater(result['aligned_correlation'], .98)
        np.testing.assert_allclose(result['displacement_xy'], [4.5, 0], atol=.1)

    def test_invalid_window_and_threshold_rejected(self):
        image = np.zeros((80, 100, 3), np.float32)
        with self.assertRaises(ValueError):
            measure_patch(image, image, (99, 20, 32, 32))
        with self.assertRaises(ValueError):
            summarize_trace([], [], threshold=0)


if __name__ == '__main__':
    unittest.main()
