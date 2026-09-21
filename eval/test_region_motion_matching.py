"""Bounded proposal-only correspondence controls, without native video inputs."""
from dataclasses import replace
import json
import unittest

import cv2
import numpy as np

from cadence.region_motion_features import (
    RegionFeatureConfig, RegionFeatures, extract_region_features)
from cadence.region_motion_matching import (
    RegionMatchConfig, match_region_features, propose_region_motions)


ARRAY_DTYPES = dict(source_points=np.float64, target_points=np.float64,
    source_feature_indices=np.int64, target_feature_indices=np.int64,
    source_region_ids=np.int64, target_region_ids=np.int64,
    descriptor_distances=np.float64)


def features(points, descriptors, *, regions=None, colors=None, records=None,
             shape=(384, 512)):
    points = np.asarray(points, np.float32).reshape(-1, 2)
    values = np.asarray(descriptors, np.float32)
    if values.ndim == 1:
        expanded = np.zeros((len(values), 128), np.float32)
        expanded[:, 0] = values
        values = expanded
    values = values.reshape(-1, 128)
    regions = np.ones(len(points), np.int64) if regions is None else np.asarray(regions, np.int64)
    colors = (np.full((len(points), 3), 100, np.float32) if colors is None
        else np.asarray(colors, np.float32))
    records = tuple(dict(region_id=int(i)) for i in np.unique(regions)) if records is None else records
    return RegionFeatures(points=points, descriptors=values, region_ids=regions,
        colors=colors, region_records=records, image_shape=shape,
        source_pixel_sha256='0'*64, source_dtype='float32')


def matched_indices(result):
    return list(zip(result['source_feature_indices'].tolist(),
        result['target_feature_indices'].tolist()))


class RegionMotionMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.previous_threads)

    def assert_empty(self, result):
        for name, dtype in ARRAY_DTYPES.items():
            value = result[name]
            self.assertEqual(value.dtype, dtype, name)
            self.assertEqual(value.shape, (0, 2) if name.endswith('_points') else (0,), name)

    def test_color_feasibility_precedes_both_directional_ratio_searches(self):
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[11, 10], [21, 10], [12, 10], [22, 10]], [10, 90, 9, 91],
            regions=[8, 8, 9, 9], colors=[[100]*3, [100]*3, [220]*3, [220]*3])
        forward = match_region_features(a, b)
        reverse = match_region_features(b, a)
        self.assertEqual(matched_indices(forward), [(0, 0), (1, 1)])
        self.assertEqual(matched_indices(reverse), [(0, 0), (1, 1)])
        np.testing.assert_array_equal(forward['descriptor_distances'], [10., 10.])

    def test_displacement_feasibility_precedes_both_directional_ratios(self):
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[11, 10], [21, 10], [300, 10], [310, 10]], [10, 90, 9, 91])
        config = RegionMatchConfig(max_displacement=40)
        self.assertEqual(matched_indices(match_region_features(a, b, config=config)), [(0, 0), (1, 1)])
        self.assertEqual(matched_indices(match_region_features(b, a, config=config)), [(0, 0), (1, 1)])

    def test_exact_duplicate_regions_remain_ambiguous_without_arbitrary_tie_break(self):
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[11, 10], [21, 10], [51, 10], [61, 10]], [0, 100, 0, 100],
            regions=[2, 2, 3, 3])
        self.assert_empty(match_region_features(a, b))
        self.assert_empty(match_region_features(b, a))

    def test_singleton_never_supplies_ratio_evidence(self):
        singleton = features([[10, 10]], [0])
        two = features([[11, 10], [21, 10]], [0, 100])
        config = RegionMatchConfig(min_region_pair_matches=1)
        for a, b in ((singleton, singleton), (singleton, two), (two, singleton)):
            with self.subTest(source=len(a.points), target=len(b.points)):
                self.assert_empty(match_region_features(a, b, config=config))

    def test_reverse_ratio_failure_rejects_forward_only_matches(self):
        a = features([[10, 10], [20, 10]], [0, 2])
        b = features([[11, 10], [21, 10]], [1, 100])
        self.assert_empty(match_region_features(a, b,
            config=RegionMatchConfig(min_region_pair_matches=1)))

    def test_mutual_matching_is_one_to_one(self):
        a = features([[10, 10], [20, 10]], [0, 2])
        b = features([[11, 10], [21, 10]], [0, 100])
        result = match_region_features(a, b, config=RegionMatchConfig(min_region_pair_matches=1))
        self.assertEqual(matched_indices(result), [(0, 0)])
        self.assertEqual(len(np.unique(result['target_feature_indices'])), len(result['target_points']))

    def test_absolute_descriptor_limit_does_not_remove_ratio_competitor(self):
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[11, 10], [21, 10]], [10, 90])
        config = RegionMatchConfig(max_descriptor_distance=10)
        result = match_region_features(a, b, config=config)
        self.assertEqual(matched_indices(result), [(0, 0), (1, 1)])
        self.assert_empty(match_region_features(a, b,
            config=replace(config, max_descriptor_distance=9.99)))

    def test_ratio_is_strict_at_the_boundary(self):
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[11, 10], [21, 10]], [3, 4])
        result = match_region_features(a, b, config=RegionMatchConfig(min_region_pair_matches=1))
        self.assert_empty(result)

    def test_region_pair_minimum_keeps_diagnostics_without_fabricated_matches(self):
        a = features([[10, 10], [20, 10]], [0, 100], regions=[1, 2])
        b = features([[11, 10], [21, 10]], [0, 100], regions=[3, 4])
        result = match_region_features(a, b)
        self.assert_empty(result)
        self.assertTrue(result['candidate_records'])
        permissive = match_region_features(a, b, config=RegionMatchConfig(min_region_pair_matches=1))
        self.assertEqual(matched_indices(permissive), [(0, 0), (1, 1)])

    def test_occlusion_changed_bbox_or_centroid_does_not_generate_motion(self):
        points = np.array([[80, 60], [95, 70], [102, 83]], np.float32)
        old = (dict(region_id=1, area=400, bbox=[65, 40, 70, 60], centroid=[100, 70]),)
        occluded = (dict(region_id=9, area=80, bbox=[78, 58, 32, 27], centroid=[89, 73]),)
        a = features(points, [0, 80, 200], records=old)
        b = features(points+[4, -3], [0, 80, 200], regions=[9]*3, records=occluded)
        result = match_region_features(a, b)
        self.assertEqual(len(result['source_points']), 3)
        np.testing.assert_array_equal(result['target_points']-result['source_points'], [[4., -3.]]*3)
        unchanged = features(points, [0, 80, 200], regions=[9]*3, records=occluded)
        zero = match_region_features(a, unchanged)
        np.testing.assert_array_equal(zero['source_points'], zero['target_points'])

    def test_different_region_motion_groups_remain_separate_correspondences(self):
        points = np.array([[30, 30], [40, 40], [200, 100], [215, 115]], np.float32)
        shifts = np.array([[8, -2], [8, -2], [-11, 4], [-11, 4]], np.float32)
        a = features(points, [0, 80, 180, 300], regions=[1, 1, 2, 2])
        b = features(points+shifts, [0, 80, 180, 300], regions=[5, 5, 6, 6])
        result = match_region_features(a, b)
        self.assertEqual(matched_indices(result), [(0, 0), (1, 1), (2, 2), (3, 3)])
        np.testing.assert_array_equal(result['target_points']-result['source_points'], shifts)
        np.testing.assert_array_equal(result['source_region_ids'], [1, 1, 2, 2])
        np.testing.assert_array_equal(result['target_region_ids'], [5, 5, 6, 6])

    def test_dtypes_detached_immutable_arrays_and_exact_feature_association(self):
        points = np.array([[10, 10], [20, 10]], np.float32)
        a, b = features(points, [0, 100]), features(points+[1, 0], [10, 90])
        result = match_region_features(a, b)
        for name, dtype in ARRAY_DTYPES.items():
            value = result[name]
            self.assertEqual(value.dtype, dtype, name)
            self.assertEqual(value.shape, (2, 2) if name.endswith('_points') else (2,), name)
            self.assertFalse(value.flags.writeable, name)
            with self.assertRaises(ValueError, msg=name):
                value.setflags(write=True)
        for side, table in (('source', a), ('target', b)):
            np.testing.assert_array_equal(result[side+'_points'], table.points[result[side+'_feature_indices']])
            self.assertFalse(np.shares_memory(result[side+'_points'], table.points))
        points[:] = 300
        np.testing.assert_array_equal(result['source_points'], [[10., 10.], [20., 10.]])
        for name in ('source_decisions', 'target_decisions', 'candidate_records'):
            with self.assertRaises(TypeError):
                result[name][0]['status'] = 'certified'

    def test_query_block_size_changes_no_array_or_diagnostic_results(self):
        points = np.column_stack((np.arange(8)*8+10, np.full(8, 40))).astype(np.float32)
        a = features(points, np.arange(8)*40)
        b = features(points+[2, 3], np.arange(8)*40+1)
        expected = match_region_features(a, b, config=RegionMatchConfig(query_block_size=1))
        for size in (2, 3, 64):
            result = match_region_features(a, b, config=RegionMatchConfig(query_block_size=size))
            for name in ARRAY_DTYPES:
                self.assertEqual(result[name].tobytes(), expected[name].tobytes(), name)
            self.assertEqual(result['candidate_records'], expected['candidate_records'])
            self.assertEqual(result['source_decisions'], expected['source_decisions'])
            self.assertEqual(result['target_decisions'], expected['target_decisions'])

    def test_empty_and_incompatible_inputs_never_invent_identity_motion(self):
        empty = features([], [])
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[11, 10], [21, 10]], [0, 100], colors=[[240]*3]*2)
        for first, second in ((empty, empty), (empty, a), (a, empty), (a, b)):
            with self.subTest(source=len(first.points), target=len(second.points)):
                result = propose_region_motions(first, second)
                self.assert_empty(result['correspondence'])
                self.assertEqual(result['motions'], [])
                self.assertIs(result['layer_instances_inferred'], False)
                self.assertIs(result['drawing_ids_inferred'], False)

    def test_invalid_config_rejects_booleans_nonfinite_and_invalid_budgets(self):
        faults = [('ratio', 0), ('ratio', 1), ('ratio', np.nan), ('ratio', True),
            ('max_color_distance', -1), ('max_color_distance', np.inf), ('max_color_distance', True),
            ('max_descriptor_distance', -1), ('max_descriptor_distance', np.nan),
            ('max_descriptor_distance', False), ('max_displacement', -1),
            ('max_displacement', np.inf), ('max_displacement', True),
            ('min_region_pair_matches', 0), ('min_region_pair_matches', 1.5),
            ('min_region_pair_matches', True), ('query_block_size', 0),
            ('query_block_size', 1.5), ('query_block_size', True)]
        for name, value in faults:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                RegionMatchConfig(**{name: value})

    def test_nonfeature_tables_and_mismatched_images_refuse(self):
        a = features([[10, 10], [20, 10]], [0, 100])
        b = features([[10, 10], [20, 10]], [0, 100], shape=(400, 512))
        for first, second in (({}, a), (a, {}), (a, b)):
            with self.assertRaises(ValueError):
                match_region_features(first, second)

    def test_one_large_region_spatial_geometry_never_becomes_independent_layer_evidence(self):
        x, y = np.meshgrid(np.arange(40, 601, 35), np.arange(40, 431, 35))
        points = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        descriptors = np.random.default_rng(137).uniform(0, 200, (len(points), 128)).astype(np.float32)
        first = features(points, descriptors, shape=(480, 640))
        second = features(points+[7, -4], descriptors, shape=(480, 640))
        result = propose_region_motions(first, second,
            motion_options=dict(min_inliers=8, validation_block_size=16))
        self.assertEqual(len(result['correspondence']['source_points']), len(points))
        self.assertTrue(any(row['spatial_geometry_check_passed'] for row in result['motions']))
        for row in result['motions']:
            self.assertEqual(row['status'], 'proposal_only')
            self.assertIs(row['independently_validated'], False)
            self.assertIsNone(row['layer_identity'])
        self.assertIs(result['layer_instances_inferred'], False)
        self.assertIs(result['drawing_ids_inferred'], False)

    def test_actual_tiny_irregular_shape_translation_preserves_input_and_feature_motion(self):
        """The initial all-exact check failed on this whole correspondence set.

        Before the padded-crop footprint exclusion, there were 34 matches with
        10/68 nonexact coordinate components and max component error
        1.2456817626953125 pixels. Do not reinterpret foreground-only exactness
        as exactness of all binary-region shape proposals.
        """
        background = (20, 35, 50)
        first = np.full((320, 320, 3), background, np.uint8)
        polygon = np.array([[100, 100], [155, 100], [155, 115], [198, 115],
            [206, 143], [184, 155], [210, 185], [167, 202], [155, 244],
            [119, 240], [124, 215], [92, 193], [102, 170], [82, 150], [98, 141]], np.int32)
        cv2.fillPoly(first, [polygon], (70, 180, 220))
        shift = np.array([7., -5.])
        second = cv2.warpAffine(first, np.array([[1, 0, 7], [0, 1, -5]], np.float64),
            (320, 320), flags=cv2.INTER_NEAREST, borderValue=background)
        before = (first.tobytes(), second.tobytes())
        config = RegionFeatureConfig(scale=120, sigma=0, min_size=24,
            max_regions=16, max_features_per_region=32)
        a, b = (extract_region_features(image, config=config) for image in (first, second))
        result = match_region_features(a, b)
        self.assertGreaterEqual(len(result['source_points']), 2)
        displacement = result['target_points']-result['source_points']
        # The viewport-shaped background mask does not translate as a whole.
        foreground = np.all(a.colors[result['source_feature_indices']] == [70, 180, 220], axis=1)
        self.assertGreaterEqual(int(foreground.sum()), 2)
        errors = displacement-shift
        metrics = dict(source_features=len(a.points), target_features=len(b.points),
            all_matches=len(displacement), foreground_matches=int(foreground.sum()),
            nonexact_match_count=int(np.count_nonzero(np.any(np.abs(errors) > 2e-5, axis=1))),
            nonexact_coordinate_components=int(np.count_nonzero(np.abs(errors) > 2e-5)),
            maximum_coordinate_error=float(np.abs(errors).max()),
            maximum_euclidean_error=float(np.linalg.norm(errors, axis=1).max()),
            full_population_exact=bool(np.all(np.abs(errors) <= 2e-5)))
        print('tiny region matching diagnostic: '+json.dumps(metrics, sort_keys=True), flush=True)
        np.testing.assert_allclose(displacement[foreground],
            np.broadcast_to(shift, displacement[foreground].shape), rtol=0, atol=2e-5)
        np.testing.assert_allclose(np.median(displacement, axis=0), shift, rtol=0, atol=2e-5)
        self.assertEqual((first.tobytes(), second.tobytes()), before)
        self.assertIs(result['independently_validated'], False)
        self.assertIs(result['layer_instances_inferred'], False)
        self.assertIs(result['drawing_ids_inferred'], False)


if __name__ == '__main__':
    unittest.main()
