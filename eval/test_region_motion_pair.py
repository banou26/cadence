"""Tiny pair integration; source pack authentication is deliberately separate."""
from copy import deepcopy
import unittest

import numpy as np

from eval.region_motion_pair import evaluate_frozen_pair
from eval.region_motion_truth import fixture_pair_truth
from eval.test_region_motion_metrics import translation
from eval.test_region_motion_truth import ControlledCase


def source_record(index, shape=(32, 32), factor=1):
    h, w = shape
    sy, sx = h//factor/h, w//factor/w
    return dict(source_id=index, analysis_pixel_sha256=str(index)*64,
        resize=dict(original_shape=[h, w, 3], analysis_shape=[h//factor, w//factor, 3],
            coordinate_convention='pixel_centers',
            analysis_to_original=[[1/sx, 0, (1/sx-1)/2], [0, 1/sy, (1/sy-1)/2], [0, 0, 1.]],
            original_to_analysis=[[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]]))


def pair(points, targets, matrix, *, checked=True, style='region'):
    n = len(points)
    support = list(range(n))
    motion = dict(matrix=matrix, spatial_geometry_check_passed=checked,
        independently_validated=False, layer_identity=None, status='proposal_only')
    if style == 'region':
        motion['spatial_geometry_diagnostics'] = dict(support_indices=support)
    else:
        motion['support_indices'] = support
    return dict(correspondence=dict(source_points=np.asarray(points, float).reshape(-1, 2),
        target_points=np.asarray(targets, float).reshape(-1, 2),
        source_pixel_sha256='0'*64, target_pixel_sha256='1'*64), motions=[motion],
        unassigned_correspondence_indices=np.arange(0 if checked else n, dtype=np.int64),
        independently_validated=False, layer_instances_inferred=False, drawing_ids_inferred=False)


class RegionMotionPairTests(unittest.TestCase):
    def truth(self, alpha=1.):
        return fixture_pair_truth(ControlledCase(np.full((32, 32), alpha, np.float32),
            np.zeros((32, 32), np.float32)), 0, 1)

    def test_region_and_rgb_share_native_geometry_without_rewriting_input(self):
        for style in ('region', 'rgb'):
            with self.subTest(style=style):
                proposal = pair([[4, 4]], [[5, 3.5]], translation(1, -.5), style=style)
                before = deepcopy(proposal)
                result = evaluate_frozen_pair(proposal, source_record(0, factor=2),
                    source_record(1, factor=2), self.truth())
                np.testing.assert_array_equal(result['native_source_points'], [[8.5, 8.5]])
                np.testing.assert_array_equal(result['native_target_points'], [[10.5, 7.5]])
                self.assertEqual(result['motion_geometry']['slots']['1']['compatible_proposal_indices'], [0])
                np.testing.assert_array_equal(proposal['motions'][0]['matrix'], before['motions'][0]['matrix'])
                self.assertFalse(result['layer_identity_certified'])

    def test_entirely_translucent_slot_has_full_motion_domain(self):
        result = evaluate_frozen_pair(pair([[4, 4]], [[6, 3]], translation(2, -1)),
            source_record(0), source_record(1), self.truth(.4))
        self.assertEqual(result['source_counts']['1']['uniquely_owned_visible_pixels'], 0)
        self.assertEqual(result['source_counts']['1']['contributing_positive_pixels'], 32*32)
        self.assertGreater(len(result['slot_geometry_vertices']['1']), 0)
        self.assertEqual(result['centers']['category_counts'], {'source_center_ambiguous': 1})
        self.assertEqual(result['motion_geometry']['slots']['1']['compatible_proposal_indices'], [0])

    def test_entering_slot_uses_target_hull_backprojected_outside_source(self):
        case = ControlledCase(np.zeros((32, 32), np.float32), np.zeros((32, 32), np.float32))
        previous = case.truth.layers_at

        def entering(time):
            context = previous(time)
            context.target_alpha = np.zeros((32, 32), np.float32)
            if time > 0:
                context.target_alpha[8:12, :2] = 1.
            return context

        case.truth.layers_at = entering
        truth = fixture_pair_truth(case, 0, 1)
        result = evaluate_frozen_pair(pair([], [], translation(), checked=False), source_record(0), source_record(1), truth)
        self.assertEqual(result['source_counts']['1']['contributing_positive_pixels'], 0)
        self.assertEqual(result['target_counts']['1']['contributing_positive_pixels'], 8)
        self.assertTrue((result['slot_geometry_vertices']['1'][:, 0] < 0).all())
        self.assertIn(1, result['motion_geometry']['nonempty_slots_without_compatible_proposal'])

    def test_unassigned_matches_and_unchecked_hypotheses_are_retained(self):
        result = evaluate_frozen_pair(pair([[4, 4]], [[6, 3]], translation(2, -1), checked=False),
            source_record(0), source_record(1), self.truth())
        np.testing.assert_array_equal(result['unassigned_correspondence_indices'], [0])
        self.assertEqual(result['proposal_count'], 1)
        self.assertEqual(result['motion_geometry']['slots']['1']['compatible_proposal_indices'], [0])
        self.assertEqual(result['motion_geometry']['slots']['1']['spatially_checked_compatible_proposal_indices'], [])

    def test_incomplete_unassigned_population_refused(self):
        proposal = pair([[4, 4]], [[6, 3]], translation(2, -1), checked=False)
        proposal['unassigned_correspondence_indices'] = []
        with self.assertRaisesRegex(ValueError, 'unassigned population'):
            evaluate_frozen_pair(proposal, source_record(0), source_record(1), self.truth())

    def test_mismatched_endpoint_hash_id_and_resize_refused(self):
        for field in ('hash', 'id', 'resize', 'coordinates', 'identity', 'support'):
            with self.subTest(field=field):
                proposal = pair([[4, 4]], [[6, 3]], translation(2, -1))
                source, target = source_record(0), source_record(1)
                if field == 'hash':
                    source['analysis_pixel_sha256'] = 'f'*64
                elif field == 'id':
                    source['source_id'] = 2
                elif field == 'resize':
                    source['resize']['analysis_to_original'][0][2] = 1.
                elif field == 'coordinates':
                    proposal['correspondence']['source_points'][0, 0] = -1
                elif field == 'identity':
                    proposal['motions'][0]['layer_identity'] = 'target'
                else:
                    proposal['motions'][0]['spatial_geometry_diagnostics']['support_indices'] = [1]
                with self.assertRaises(ValueError):
                    evaluate_frozen_pair(proposal, source, target, self.truth())


if __name__ == '__main__':
    unittest.main()
