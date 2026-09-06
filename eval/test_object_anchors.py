"""Control feature-derived geometry separately from changing mask shape."""
import unittest

import numpy as np

from cadence.layers import warp_image
from probes.probe_object_anchors import coverage, fit_anchor, native_features, photometric_fit, project


class ObjectAnchorTests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[30:230:20, 30:230:20]
        self.points = np.stack((xx.ravel(), yy.ravel()), axis=1).astype(np.float32)
        self.mask = np.ones((256, 256), bool)

    def test_distributed_translation_survives_outliers(self):
        target = self.points + [13.25, -4.5]
        target[::9] += [40, 25]
        row, _ = fit_anchor(self.points, target, self.mask, self.mask)
        self.assertEqual(row['status'], 'distributed_feature_anchor')
        self.assertTrue(np.allclose(row['translation_xy'], [13.25, -4.5], atol=.01))
        self.assertLess(row['residual_median'], .01)

    def test_held_identity_is_a_measured_anchor(self):
        row, _ = fit_anchor(self.points, self.points, self.mask, self.mask)
        self.assertEqual(row['status'], 'distributed_feature_anchor')
        self.assertTrue(np.allclose(row['matrix'], np.eye(3)))

    def test_similarity_is_not_reduced_to_box_translation(self):
        angle = .03
        matrix = np.array([[np.cos(angle), -np.sin(angle), 11],
                           [np.sin(angle), np.cos(angle), -2], [0, 0, 1]])
        target = project(self.points, matrix)
        row, _ = fit_anchor(self.points, target, self.mask, self.mask)
        self.assertEqual(row['status'], 'distributed_feature_anchor')
        self.assertTrue(np.allclose(row['matrix'], matrix, atol=1e-5))

    def test_local_detail_is_not_a_whole_object_anchor(self):
        local = self.points / 12 + [90, 100]
        row, _ = fit_anchor(local, local + [60, -2], self.mask, self.mask)
        self.assertEqual(row['status'], 'local_or_unstable_feature_fit')
        self.assertTrue(np.allclose(row['translation_xy'], [60, -2], atol=.001))

    def test_changed_silhouette_does_not_supply_displacement(self):
        target_mask = self.mask.copy()
        target_mask[:, :80] = False
        row, _ = fit_anchor(self.points, self.points, self.mask, target_mask)
        self.assertTrue(np.allclose(row['matrix'], np.eye(3)))
        self.assertTrue(np.allclose(row['translation_xy'], [0, 0]))

    def test_no_features_is_explicitly_insufficient(self):
        features = native_features(np.full((256,256,3), 100, np.float32), self.mask[None])
        self.assertEqual(len(features[0]['points']), 0)
        row, _ = fit_anchor(np.empty((0,2)), np.empty((0,2)), self.mask, self.mask)
        self.assertEqual(row['status'], 'insufficient_correspondences')
        self.assertIsNone(row['matrix'])

    def test_hull_coverage_cannot_exceed_observed_mask_area(self):
        mask = self.mask.copy()
        mask[50:200,50:200] = False
        self.assertLessEqual(coverage(self.points, mask)['convex_hull_area_fraction'], 1)

    def test_photometry_filters_scaled_source_in_target_space(self):
        first = np.random.default_rng(34).uniform(20, 230, (256,256,3)).astype(np.float32)
        matrix = np.array([[1.4, 0, -35], [0, 1.4, -30], [0, 0, 1]])
        second = warp_image(first, matrix)
        measured = photometric_fit(first, second, self.mask, self.mask, matrix)
        self.assertGreater(measured['pixels'], 10000)
        self.assertEqual(measured['mae'], 0)
        self.assertEqual(measured['p90'], 0)

    def test_photometry_unknown_edges_cannot_change_supported_residual(self):
        first = np.random.default_rng(35).uniform(20, 230, (256,256,3)).astype(np.float32)
        matrix = np.array([[.7, .08, 35], [-.08, .7, 40], [0, 0, 1]])
        second = warp_image(first, matrix) + .25
        source_mask = np.zeros((256,256), bool)
        source_mask[20:230, 30:220] = True
        source_mask[100:125, 120:140] = False
        target_mask = np.ones((256,256), bool)
        target_mask[75:95, 60:90] = False
        before = photometric_fit(first, second, source_mask, target_mask, matrix)
        first[~source_mask] = 1e6
        second[~target_mask] = -1e6
        after = photometric_fit(first, second, source_mask, target_mask, matrix)
        self.assertGreater(before['pixels'], 5000)
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
