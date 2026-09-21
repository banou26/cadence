import unittest

import cv2
import numpy as np

from source_phase_audit import box_mask, phase_core_samples, texture_summary


class PhaseCoreAuditTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_constant_field_has_no_texture(self):
        rgb = np.full((48, 48, 3), 30000, np.uint16)
        samples = phase_core_samples(rgb, np.ones((48, 48), bool))
        self.assertEqual(int(samples['core'].sum()), 42 * 42)
        self.assertFalse(samples['texture'].any())
        self.assertIsNone(texture_summary(samples, samples['train'])['eigenvalue_ratio'])

    def test_rank_one_gradient_stays_unobservable_in_other_axis(self):
        x = np.arange(64, dtype=np.float32)[None, :] * 3.
        rgb = np.repeat(np.broadcast_to(x, (64, 64))[..., None], 3, axis=2)
        samples = phase_core_samples(np.rint(rgb * 257).astype(np.uint16), np.ones((64, 64), bool))
        self.assertGreater(samples['train'].sum(), 64)
        self.assertLess(texture_summary(samples, samples['train'])['eigenvalue_ratio'], 1e-8)

    def test_training_and_holdout_are_separated(self):
        yy, xx = np.indices((80, 80))
        value = ((xx * 8 + yy * 3) % 256).astype(np.uint16) * 257
        rgb = np.repeat(value[..., None], 3, axis=2)
        samples = phase_core_samples(rgb, np.ones((80, 80), bool))
        self.assertTrue(samples['train'].any() and samples['holdout'].any())
        near = cv2.dilate(samples['train'].astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        self.assertFalse((near & samples['holdout']).any())

    def test_holes_and_crop_border_cannot_enter_core(self):
        alpha = np.ones((40, 40), bool); alpha[20, 20] = False
        samples = phase_core_samples(np.zeros((40, 40, 3), np.uint16), alpha)
        self.assertFalse(samples['core'][:3].any())
        self.assertFalse(samples['core'][-3:].any())
        self.assertFalse(samples['core'][17:24, 17:24].any())

    def test_sample_cap_is_deterministic_subset(self):
        yy, xx = np.indices((512, 512))
        value = ((xx * 8 + yy * 3) % 256).astype(np.uint16) * 257
        samples = phase_core_samples(np.repeat(value[..., None], 3, axis=2), np.ones((512, 512), bool))
        for name in ('train', 'holdout'):
            self.assertEqual(int(samples[name].sum()), 4096)
            self.assertFalse((samples[name] & ~samples[name + '_available']).any())

    def test_reviewed_boxes_are_half_open_and_bounded(self):
        mask = box_mask((10, 10), [('witness', (2, 3, 5, 7))])
        self.assertEqual(int(mask.sum()), 12)
        self.assertTrue(mask[3, 2]); self.assertFalse(mask[7, 5])
        with self.assertRaises(ValueError):
            box_mask((10, 10), [('outside', (2, 3, 11, 7))])


if __name__ == '__main__':
    unittest.main()
