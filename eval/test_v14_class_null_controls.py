"""Shared controls do not merge member equations or loosen covariance coverage."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
import unittest

import numpy as np

from probes.probe_v13_trajectory_classes import trajectory_key
from probes.probe_v14_class_null_controls import capture_member_source, profile_eligibility, verify_member_keys


class ClassNullControlTests(unittest.TestCase):
    def fixture(self):
        points = np.array([[0, 0], [0, 1]], np.int64)
        record = dict(identity='a', source_ids=[0, 1], donor_source_ids=[[2], [2]],
            availability=[True, True], normalized_integer_path=[[0, 0], [1, 0]])
        key = trajectory_key('a', record['source_ids'], np.array(record['normalized_integer_path']),
            record['donor_source_ids'], record['availability'])
        record['key_sha256'] = hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()
        sources = {sid: dict(identity='a' if sid < 2 else 'b', translation=np.array([sid+1, 1]),
            visible=np.ones((6, 8), bool)) for sid in range(3)}
        temporal = SimpleNamespace(report=dict(source_ids=[0, 1, 2], patterns=[dict(pattern_id=0, known_source_ids=[2]),
            dict(pattern_id=1, known_source_ids=[1, 2])]), pattern_ids=np.zeros((6, 8), np.int32),
            available_by_pattern=np.ones((2, 3), bool))
        return record, points, sources, SimpleNamespace(temporal=temporal), np.full((6, 8), 4, np.uint64), {0:4, 1:6}

    def test_all_members_reproduce_key_but_keep_different_absolute_queries(self):
        args = self.fixture()
        points, pids = verify_member_keys(*args)
        np.testing.assert_array_equal(points, [[[1, 1], [2, 1]], [[1, 2], [2, 2]]])
        np.testing.assert_array_equal(pids, 0)

    def test_every_member_visibility_donor_availability_and_path_are_checked(self):
        for kind in ('visibility', 'donor_geometry', 'full_donors', 'availability', 'path'):
            args = self.fixture()
            record, points, sources, inputs, bits, lookup = args
            if kind == 'visibility': sources[0]['visible'][2, 1] = False
            elif kind == 'donor_geometry': bits[2, 1] = 6
            elif kind == 'full_donors':
                inputs.temporal.pattern_ids[2, 1] = 1
                bits[2, 1] = 6
            elif kind == 'availability': inputs.temporal.available_by_pattern[0, 0] = False
            else: sources[1]['translation'][0] = 3
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify_member_keys(*args)

    def test_profile_coverage_is_not_covariance_coverage_and_requires_both_groups(self):
        result = profile_eligibility(np.arange(256) % 2)
        self.assertEqual(result['group_counts'], [128, 128])
        self.assertTrue(result['profile_eligible'])
        self.assertFalse(result['covariance_eligible_under_frozen_256_per_group'])
        self.assertTrue(profile_eligibility(np.arange(512) % 2)['covariance_eligible_under_frozen_256_per_group'])
        for groups in (np.zeros(256, np.int32), np.arange(255) % 2, np.empty(0, np.int64)):
            self.assertFalse(profile_eligibility(groups)['profile_eligible'])
        with self.assertRaises(ValueError):
            profile_eligibility(np.array([0., 1.]))

    def test_original_member_colors_remain_separate_and_correction_is_actual_prediction(self):
        record, points, _, inputs, _, _ = self.fixture()
        shape = (2, 2, 3)
        item = dict(record=record, member_canonical_xy=points, member_source_seen=np.zeros((2, 2), bool),
            member_screen_xy=np.zeros((2, 2, 2), np.int64),
            **{name: np.zeros(shape) for name in ('member_original_images', 'member_backgrounds',
                'member_corrected_images', 'member_nuisance_predictions')})
        image = np.arange(6*8*3, dtype=np.float32).reshape(6, 8, 3)
        observation = SimpleNamespace(source_id=0, drawing_id='a', local_to_screen=np.array([[1., 0, 1], [0, 1, 1], [0, 0, 1]]),
            image=image, background=image+2, unoccluded=np.ones((6, 8), bool))
        before = image.copy()
        inputs.temporal.sources = {0:(0, 'bound source in native caller')}
        inputs.temporal.predictions = np.full((1, 6, 8, 3), 1.25, np.float32)
        capture_member_source(observation, item, inputs.temporal)
        np.testing.assert_array_equal(item['member_original_images'][:, 0], image[[1, 2], [1, 1]])
        np.testing.assert_array_equal(item['member_backgrounds'][:, 0], image[[1, 2], [1, 1]]+2)
        np.testing.assert_array_equal(item['member_corrected_images'][:, 0], image[[1, 2], [1, 1]]-1.25)
        np.testing.assert_array_equal(image, before)
        self.assertFalse(np.array_equal(item['member_backgrounds'][0, 0], item['member_backgrounds'][1, 0]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            capture_member_source(observation, item, inputs.temporal)

    def test_unobserved_member_cannot_be_substituted_from_other_frame_or_drawing(self):
        record, points, _, inputs, _, _ = self.fixture()
        item = dict(record=record, member_canonical_xy=points)
        image = np.zeros((6, 8, 3), np.float32)
        observation = SimpleNamespace(source_id=0, drawing_id='b')
        capture_member_source(observation, item, inputs.temporal)
        self.assertEqual(set(item), {'record', 'member_canonical_xy'})
        observation = SimpleNamespace(source_id=0, drawing_id='a', local_to_screen=np.array([[1., 0, 1], [0, 1, 1], [0, 0, 1]]),
            image=image, background=image, unoccluded=np.ones((6, 8), bool))
        observation.unoccluded[2, 1] = False
        with self.assertRaisesRegex(ValueError, 'not observed'):
            capture_member_source(observation, item, inputs.temporal)


if __name__ == '__main__':
    unittest.main()
