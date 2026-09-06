"""Independent controls for observed local transmission and holdout isolation."""
import unittest

import cv2
import numpy as np

from probes.fit_observed_transmission import local_transmission, spatial_folds
from probes.probe_additive_plate import smooth_fit_inputs


class ObservedTransmissionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(40)
        self.db = rng.normal(0, 12, (96, 96, 3)).astype(np.float32)
        self.prior = np.full_like(self.db, .5)
        self.training = np.ones((96, 96), bool)

    def test_identifiable_channel_transmission_recovered(self):
        truth = np.array([0, .25, .85], np.float32)
        fit = local_transmission(self.db * truth, self.db, self.prior, self.training)
        self.assertLess(np.max(np.abs(fit['q'][20:76, 20:76] - truth)), .006)
        self.assertTrue(fit['identified'][20:76, 20:76].all())

    def test_flat_background_does_not_identify_q(self):
        flat = np.zeros_like(self.db)
        fit = local_transmission(flat, flat, self.prior, self.training)
        self.assertFalse(fit['identified'].any())

    def test_heldout_values_cannot_change_fitted_field(self):
        training, testing = spatial_folds(self.training)[0]
        di = self.db * .3
        before = local_transmission(di, self.db, self.prior, training)
        poisoned_i, poisoned_b, poisoned_prior = di.copy(), self.db.copy(), self.prior.copy()
        poisoned_i[~training] = np.nan
        poisoned_b[~training] = np.inf
        poisoned_prior[~training] = np.nan
        after = local_transmission(poisoned_i, poisoned_b, poisoned_prior, training)
        self.assertTrue(np.array_equal(before['q'], after['q']))
        self.assertTrue(np.array_equal(before['identified'], after['identified']))
        self.assertTrue(testing.any())

    def test_raw_image_holdout_filter_footprints_are_disjoint(self):
        training, testing = spatial_folds(self.training)[0]
        touched = cv2.dilate(training.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        test_touched = cv2.dilate(testing.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        self.assertFalse((touched & test_touched).any())

    def test_unknown_plate_values_do_not_enter_fit(self):
        images = np.stack((self.db + 100, self.db * 1.3 + 100))
        backgrounds = np.stack((self.db + 100, self.db * 2 + 100))
        valid = np.ones(images.shape[:3], bool)
        valid[:, 25:40, 25:40] = False
        si, sb, common = smooth_fit_inputs(images, backgrounds, valid, self.training)
        before = local_transmission(si[1] - si[0], sb[1] - sb[0], self.prior, common)
        poisoned = backgrounds.copy()
        poisoned[~valid] = 1e6
        pi, pb, scope = smooth_fit_inputs(images, poisoned, valid, self.training)
        after = local_transmission(pi[1] - pi[0], pb[1] - pb[0], self.prior, scope)
        self.assertTrue(np.array_equal(before['q'], after['q']))

    def test_free_intercept_is_separate_from_transmission(self):
        truth = np.array([.2, .5, .9], np.float32)
        offset = np.array([2, -1, 3], np.float32)
        fit = local_transmission(self.db * truth + offset, self.db, self.prior,
                                 self.training, intercept=True)
        self.assertLess(np.max(np.abs(fit['q'][20:76, 20:76] - truth)), .006)
        self.assertLess(np.max(np.abs(fit['offset'][20:76, 20:76] - offset)), .02)


if __name__ == '__main__':
    unittest.main()
