from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import cv2

from cadence.dense_motion_ownership import OwnershipConfig, candidate_families, dense_evidence, ownership_from_evidence, propose_dense_ownership


def candidates(dx=7):
    matrix = np.eye(3)
    matrix[0, 2] = dx
    return [dict(matrix=np.eye(3).tolist()), dict(matrix=matrix.tolist())]


class DenseOwnershipTests(unittest.TestCase):
    def test_uniform_and_aperture_without_discrimination_remain_unknown(self):
        for image in (np.full((80, 100, 3), 120, np.float32),
                      np.broadcast_to(60+np.arange(80, dtype=np.float32)[:, None, None], (80, 100, 3)).copy()):
            result = propose_dense_ownership(image, image.copy(), candidates())
            self.assertFalse((result['labels'] >= 0).any())
            self.assertEqual(result['report']['measured_seed_pixels'], 0)

    def test_prior_fills_only_bounded_seed_neighborhood_and_keeps_seed(self):
        shape = (9, 17, 2)
        cost = np.zeros((3, *shape), np.float32)
        contrast = np.zeros((3, *shape[:2]), np.float32)
        cost[:, 4, 4, 1] = 20
        contrast[1, 4, 4] = 3
        config = replace(OwnershipConfig(), prior_radius=3)
        result = ownership_from_evidence(cost, contrast, np.ones(shape, bool), config)
        self.assertEqual(result['measured_seed_labels'][4, 4], 0)
        self.assertTrue(result['prior_filled'][4, 5])
        self.assertTrue(result['unknown'][4, 10])
        self.assertFalse(result['prior_filled'][4, 4])

    def test_unblurred_colored_one_pixel_motion_seeds_survive_prior(self):
        source = np.full((96, 128, 3), 120, np.float32)
        source[40:55, 60] = [30, 195, 110]
        target = np.roll(source, 7, axis=1)
        result = propose_dense_ownership(source, target, candidates())
        self.assertEqual(result['measured_seed_labels'][46, 60], 1)
        self.assertEqual(result['labels'][46, 60], 1)
        self.assertFalse(result['prior_filled'][46, 60])

    def test_stationary_colored_foreground_not_forced_to_moving_candidate(self):
        source = np.full((96, 128, 3), 120, np.float32)
        source[36:58, 58:64] = [30, 195, 110]
        result = propose_dense_ownership(source, source.copy(), candidates())
        self.assertEqual(result['measured_seed_labels'][46, 60], 0)
        self.assertEqual(result['labels'][46, 60], 0)

    def test_common_channel_screen_grain_alone_cannot_seed_stationarity(self):
        rng = np.random.default_rng(821)
        grain = cv2.GaussianBlur(rng.normal(0, 1.7, (96, 128)).astype(np.float32), (3, 3), .65)
        source = np.repeat((120+grain)[..., None], 3, axis=2)
        result = propose_dense_ownership(source, source.copy(), candidates())
        self.assertEqual(result['report']['measured_seed_pixels'], 0)
        self.assertTrue(result['unknown'].all())

    def test_invalid_candidate_regions_never_propagated(self):
        shape = (9, 17, 2)
        cost = np.zeros((3, *shape), np.float32)
        contrast = np.zeros((3, *shape[:2]), np.float32)
        cost[:, 4, 4, 1] = 20
        contrast[1, 4, 4] = 3
        valid = np.ones(shape, bool)
        valid[:, 6:] = False
        result = ownership_from_evidence(cost, contrast, valid)
        self.assertTrue(result['unknown'][:, 6:].all())

    def test_conflicting_chroma_structure_seeds_remain_unknown(self):
        shape = (5, 5, 2)
        cost = np.zeros((3, *shape), np.float32)
        contrast = np.ones((3, *shape[:2]), np.float32)*3
        cost[1, ..., 1] = 5
        cost[2, ..., 0] = 5
        result = ownership_from_evidence(cost, contrast, np.ones(shape, bool))
        self.assertTrue(result['unknown'].all())

    def test_family_grouping_is_geometry_only_and_validation_rejects_invalid(self):
        proposals = candidates()
        extra = np.eye(3)
        extra[0, 2] = .2
        proposals.append(dict(matrix=extra.tolist()))
        groups = candidate_families(proposals, (100, 100), 1.)
        self.assertEqual([row['members'] for row in groups], [[0, 2], [1]])
        with self.assertRaises(ValueError):
            candidate_families([dict(matrix=np.zeros((3, 3)))], (100, 100), 1.)

    def test_absolute_cost_box_roundoff_is_nonnegative(self):
        from cadence.dense_motion_ownership import _box
        source = np.full((64, 64, 3), 120, np.float32)
        families = candidate_families(candidates(), source.shape[:2], 1.)
        def roundoff_box(value, radius):
            result = _box(value, radius)
            if value.ndim == 2:
                result = np.minimum(result, 0)-np.float32(2e-15)
            return result
        with patch('cadence.dense_motion_ownership._box', side_effect=roundoff_box):
            costs, _, _ = dense_evidence(source, source.copy(), families, OwnershipConfig())
        self.assertTrue((costs >= 0).all())


if __name__ == '__main__':
    unittest.main()
