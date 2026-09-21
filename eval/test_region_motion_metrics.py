"""Controls for evaluation-only geometry, including misleading perfect fits."""
import unittest

import numpy as np

from eval.region_motion_metrics import (
    AMBIGUOUS, OUTSIDE, mask_support_hull, native_motion_matrix,
    sample_center_owners, score_center_correspondences, score_motion_proposals,
    transform_points,
)


def translation(x=0, y=0):
    result = np.eye(3)
    result[:2, 2] = x, y
    return result


class RegionMotionMetricsTests(unittest.TestCase):
    def test_resize_conjugation_uses_pixel_centers_and_both_endpoints(self):
        source_resize = np.array([[3., 0, 1.], [0, 2., .5], [0, 0, 1.]])
        target_resize = np.array([[2., 0, .5], [0, 4., 1.5], [0, 0, 1.]])
        proposal = np.array([[1., -.2, 4.], [.2, 1., -3.], [0, 0, 1.]])
        points = np.array([[0., 0.], [10., 14.], [33.25, 18.75]])
        native = native_motion_matrix(proposal, source_resize, target_resize)
        np.testing.assert_allclose(transform_points(transform_points(points, source_resize), native),
            transform_points(transform_points(points, proposal), target_resize), atol=1e-12)
        self.assertFalse(native.flags.writeable)

    def test_equal_threefold_resize_multiplies_translation_not_identity_offset(self):
        resize = np.array([[3., 0, 1.], [0, 3., 1.], [0, 0, 1.]])
        np.testing.assert_array_equal(native_motion_matrix(translation(2, -1), resize, resize),
                                      translation(6, -3))

    def test_center_sampling_keeps_categorical_boundaries_ambiguous(self):
        owners = np.array([[0, 0, 1], [0, -1, 1], [2, 2, 1]], np.int16)
        points = np.array([[0, 0], [0.5, 0], [1.5, 0], [1, 1], [2, 2], [0, 1.5], [-.01, 1], [2.01, 2]])
        np.testing.assert_array_equal(sample_center_owners(points, owners),
            [0, 0, AMBIGUOUS, AMBIGUOUS, 1, AMBIGUOUS, OUTSIDE, OUTSIDE])
        np.testing.assert_array_equal(owners, [[0, 0, 1], [0, -1, 1], [2, 2, 1]])

    def test_center_exact_boundary_pixel_does_not_require_unused_neighbor(self):
        owners = np.array([[1, 2], [3, 4]], np.int16)
        np.testing.assert_array_equal(sample_center_owners([[1, 1], [0, 0]], owners), [4, 1])

    def test_perfect_correspondences_can_fit_two_different_slots(self):
        owners = np.zeros((10, 10), np.int16)
        owners[4:7, 4:7] = 1
        result = score_center_correspondences([[2, 2], [4, 4]], [[3, 2], [5, 4]],
            owners, owners, {0: translation(1), 1: translation(1)}, {0: False, 1: False})
        self.assertEqual(result['multiple_compatible_motions'], 2)
        self.assertEqual(result['one_compatible_motion'], 0)
        self.assertFalse(result['descriptor_layer_ownership_inferred'])
        np.testing.assert_array_equal(result['per_slot_displacement_errors'], np.zeros((2, 2)))

    def test_shape_center_background_label_does_not_override_character_motion(self):
        owners = np.zeros((12, 12), np.int16)
        result = score_center_correspondences([[2, 2]], [[5, 2]], owners, owners,
            {0: translation(), 1: translation(3)}, {0: False, 1: False})
        self.assertEqual(result['source_center_displacement_error'], [3.])
        self.assertEqual(result['slots']['1']['all_match_geometry']['maximum'], 0.)
        self.assertEqual(result['slots']['1']['source_center_matches'], 0)
        self.assertEqual(result['one_compatible_motion'], 1)
        self.assertFalse(result['descriptor_layer_ownership_inferred'])

    def test_redraw_retains_nonzero_expected_placement(self):
        owners = np.ones((12, 12), np.int16)
        result = score_center_correspondences([[2, 2], [3, 3]], [[5, 3], [6, 4]],
            owners, owners, {1: translation(3, 1)}, {1: True})
        self.assertEqual(result['category_counts'], {'same_center_slot_redraw': 2})
        self.assertEqual(result['source_center_displacement_error'], [0., 0.])
        self.assertTrue(result['slots']['1']['endpoint_artwork_changed'])

    def test_all_matches_retained_not_only_geometric_inliers(self):
        owners = np.zeros((20, 20), np.int16)
        result = score_center_correspondences([[1, 1], [2, 2], [3, 3]],
            [[2, 1], [3, 2], [13, 3]], owners, owners, {0: translation(1)}, {0: False})
        self.assertEqual(result['correspondence_count'], 3)
        self.assertEqual(result['no_compatible_motion'], 1)
        self.assertEqual(result['slots']['0']['source_center_labelled_geometry']['maximum'], 9.)
        self.assertEqual(result['slots']['0']['source_center_labelled_geometry']['above_threshold'], 1)

    def test_outside_mixed_and_center_disagreements_stay_counted(self):
        a = np.zeros((8, 8), np.int16)
        b = a.copy()
        a[2, 2] = -1
        b[3, 3] = 1
        b[4, 4] = -1
        points = np.array([[-1, 0], [2, 2], [3, 3], [4, 4], [5, 5]])
        target = points.copy()
        target[-1] = [9, 5]
        result = score_center_correspondences(points, target, a, b,
            {0: translation(), 1: translation(2)}, {0: False, 1: False})
        self.assertEqual(sum(result['category_counts'].values()), 5)
        self.assertEqual(result['known_center_label_disagreements'], 1)
        self.assertEqual(result['category_counts']['source_center_outside'], 1)
        self.assertEqual(result['category_counts']['source_center_ambiguous'], 1)
        self.assertEqual(result['category_counts']['target_center_ambiguous'], 1)
        self.assertEqual(result['category_counts']['target_center_outside'], 1)
        self.assertEqual(result['source_center_displacement_error'][:2], [None, None])
        self.assertEqual(result['per_slot_displacement_errors'].shape, (5, 2))

    def test_expected_occlusion_and_offscreen_are_separate_from_observed_match(self):
        source = np.ones((8, 8), np.int16)
        target = source.copy()
        target[:, 5] = 2
        result = score_center_correspondences([[2, 2], [6, 2]], [[2, 2], [6, 2]], source, target,
            {1: translation(3), 2: translation()}, {1: False, 2: False})
        slot = result['slots']['1']
        self.assertEqual(slot['expected_center_other_slot'], 1)
        self.assertEqual(slot['expected_center_outside'], 1)
        self.assertEqual(slot['source_center_labelled_geometry']['maximum'], 3.)

    def test_empty_correspondences_do_not_hide_visible_slot_without_matches(self):
        owners = np.zeros((8, 8), np.int16)
        owners[1, 1] = 1
        empty = np.empty((0, 2))
        result = score_center_correspondences(empty, empty, owners, owners,
            {0: translation(), 1: translation(3)}, {0: False, 1: False})
        self.assertEqual(result['per_slot_displacement_errors'].shape, (0, 2))
        self.assertEqual(result['slots']['1']['source_uniquely_owned_pixels'], 1)
        self.assertEqual(result['slots']['1']['all_match_geometry']['count'], 0)
        self.assertIsNone(result['slots']['1']['all_match_geometry']['maximum'])

    def test_mask_hull_keeps_tiny_disconnected_islands(self):
        mask = np.zeros((16, 16), bool)
        mask[2:5, 2:5] = True
        mask[14, 14] = True
        hull = mask_support_hull(mask)
        self.assertTrue(np.any(np.all(hull == [14, 14], axis=1)))
        self.assertFalse(hull.flags.writeable)

    def test_affine_hull_maximum_equals_all_pixel_maximum(self):
        rng = np.random.default_rng(3021)
        mask = rng.random((31, 45)) > .7
        yy, xx = np.nonzero(mask)
        all_points = np.column_stack((xx, yy))
        hull = mask_support_hull(mask)
        expected = np.array([[1.1, .1, 5], [-.2, .9, -3], [0, 0, 1.]])
        for _ in range(12):
            matrix = np.eye(3)
            matrix[:2] += rng.normal(0, .04, size=(2, 3))
            result = score_motion_proposals([dict(matrix=matrix, spatial_geometry_check_passed=True)],
                {0: hull}, {0: expected})
            full_error = np.linalg.norm(transform_points(all_points, matrix)
                - transform_points(all_points, expected), axis=1).max()
            self.assertAlmostEqual(result['proposals'][0]['slots']['0']['maximum_displacement_error'], full_error, places=11)

    def test_background_only_proposal_exposes_missed_small_slot(self):
        hulls = {0: np.array([[0, 0], [20, 0], [20, 20], [0, 20]]), 1: np.array([[8, 8]])}
        result = score_motion_proposals([dict(matrix=translation(), spatial_geometry_check_passed=True)],
            hulls, {0: translation(), 1: translation(4)})
        self.assertEqual(result['nonempty_slots_without_compatible_proposal'], [1])
        self.assertEqual(result['slots']['1']['support_hull_vertices'], 1)
        self.assertFalse(result['layer_identity_certified'])

    def test_common_large_translation_does_not_hide_small_model_error(self):
        expected = translation(2**54)
        matrix = expected.copy()
        matrix[0, 0] = 2.
        result = score_motion_proposals([dict(matrix=matrix, spatial_geometry_check_passed=True)],
            {0: np.array([[1., 1.]])}, {0: expected}, threshold=.5)
        self.assertEqual(result['proposals'][0]['slots']['0']['maximum_displacement_error'], 1.)
        self.assertEqual(result['nonempty_slots_without_compatible_proposal'], [0])

    def test_large_match_translation_and_small_errors_do_not_round_to_zero(self):
        owners = np.zeros((4, 4), np.int16)
        result = score_center_correspondences([[1., 1.]], [[float(2**54), 1.]], owners, owners,
            {0: translation(2**54)}, {0: False}, threshold=.5)
        self.assertEqual(result['source_center_displacement_error'], [1.])
        result = score_motion_proposals([dict(matrix=translation(1e-200), spatial_geometry_check_passed=True)],
            {0: np.array([[1., 1.]])}, {0: translation()}, threshold=1e-201)
        self.assertEqual(result['proposals'][0]['slots']['0']['maximum_displacement_error'], 1e-200)
        self.assertEqual(result['nonempty_slots_without_compatible_proposal'], [0])

    def test_linear_and_offset_cancellation_keeps_small_target_residual(self):
        owners = np.zeros((4, 4), np.int16)
        matrix = translation(-1e16)
        matrix[0, 0] = 1e16
        result = score_center_correspondences([[1., 1.]], [[1., 1.]], owners, owners,
            {0: matrix}, {0: False}, threshold=.5)
        self.assertEqual(result['source_center_displacement_error'], [1.])
        self.assertEqual(result['no_compatible_motion'], 1)

    def test_local_agreement_does_not_excuse_rotation_error_across_object(self):
        matrix = np.array([[1., -.1, 0], [.1, 1., 0], [0, 0, 1.]])
        result = score_motion_proposals([dict(matrix=matrix, spatial_geometry_check_passed=True)],
            {0: np.array([[0, 0], [100, 0], [100, 100], [0, 100]])}, {0: translation()})
        self.assertGreater(result['proposals'][0]['slots']['0']['maximum_displacement_error'], 14.)
        self.assertEqual(result['nonempty_slots_without_checked_compatible_proposal'], [0])

    def test_unchecked_compatible_proposal_is_not_silently_promoted(self):
        result = score_motion_proposals([dict(matrix=translation(2), spatial_geometry_check_passed=False)],
            {0: np.array([[2, 2]])}, {0: translation(2)})
        self.assertEqual(result['slots']['0']['compatible_proposal_indices'], [0])
        self.assertEqual(result['slots']['0']['spatially_checked_compatible_proposal_indices'], [])
        self.assertFalse(result['proposals'][0]['layer_identity_certified'])

    def test_no_proposals_and_empty_support_still_report_every_slot(self):
        result = score_motion_proposals([], {0: np.array([[1, 1]]), 1: np.empty((0, 2))},
            {0: translation(), 1: translation(3)})
        self.assertEqual(result['nonempty_slots_without_compatible_proposal'], [0])
        self.assertTrue(result['slots']['1']['empty_support_geometry'])
        self.assertEqual(result['slots']['1']['compatible_proposal_indices'], [])

    def test_single_pixel_collinear_and_empty_hulls(self):
        mask = np.zeros((8, 8), bool)
        self.assertEqual(mask_support_hull(mask).shape, (0, 2))
        mask[3, 4] = True
        np.testing.assert_array_equal(mask_support_hull(mask), [[4, 3]])
        mask[3, 1:7] = True
        self.assertEqual(set(map(tuple, mask_support_hull(mask))), {(1., 3.), (6., 3.)})

    def test_invalid_contracts_raise_instead_of_turning_into_zero_errors(self):
        points, owners = np.array([[1., 1.]]), np.zeros((4, 4), np.int16)
        for invalid in (np.zeros((3, 3)), np.full((3, 3), np.nan), [[1, 0, 0], [0, 1, 0], [.1, 0, 1]]):
            with self.subTest(matrix=invalid), self.assertRaises(ValueError):
                transform_points(points, invalid)
        for invalid in (True, 0, -1, float('nan')):
            with self.subTest(threshold=invalid), self.assertRaises(ValueError):
                score_center_correspondences(points, points, owners, owners, {0: translation()}, {0: False}, threshold=invalid)
        with self.assertRaises(ValueError):
            score_center_correspondences(points, points, owners, owners, {0: translation()}, {0: 0})
        with self.assertRaises(ValueError):
            score_center_correspondences(points, np.empty((0, 2)), owners, owners, {0: translation()}, {0: False})
        with self.assertRaises(ValueError):
            score_center_correspondences(points, points, owners + 1, owners, {0: translation()}, {0: False})
        with self.assertRaises(ValueError):
            score_motion_proposals([dict(matrix=translation())], {0: points}, {0: translation()})
        with self.assertRaises(ValueError):
            score_motion_proposals([], {}, {0: translation()})
        with self.assertRaises(ValueError):
            mask_support_hull(owners)


if __name__ == '__main__':
    unittest.main()
