"""Tiny evaluator-only fixture truth controls, never a source proposal run."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from eval.regression_fixture import SCENE_IDS, make_regression_case
from eval.region_motion_truth import fixture_pair_truth


class ControlledCase:
    source_ids = tuple(range(49))
    source_fps = 24
    drawing_ids = ('a', 'b')
    scene_id = 'platform'

    def __init__(self, target_alpha, front_alpha):
        self.screen_shape = target_alpha.shape
        self.target_alpha, self.front_alpha = target_alpha, front_alpha
        self.truth = SimpleNamespace(layers_at=self.layers_at)

    def source_local_to_screen(self, source_id):
        matrix = np.eye(3)
        matrix[:2, 2] = [2*source_id, -source_id]
        return matrix

    def drawing_id_at_source(self, source_id):
        return self.drawing_ids[(source_id//3) % 2]

    def layers_at(self, time):
        source_id = round(time*24)
        return SimpleNamespace(target_alpha=self.target_alpha, occluder_alpha=self.front_alpha,
            local_to_screen=self.source_local_to_screen(source_id),
            drawing_id=self.drawing_id_at_source(source_id))


class RegionMotionTruthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def test_all_six_background_signs_static_front_and_actual_target_poses(self):
        expected = {'entry': [-3, 0], 'platform': [-9, 0], 'desk': [-3, -6],
                    'coast': [-6, 0], 'forest-scout': [6, 0], 'courtyard-lift': [0, -6]}
        for scene_id in SCENE_IDS:
            with self.subTest(scene_id=scene_id):
                case = make_regression_case(scene_id, screen_shape=(64, 96), noise_sigma=0.)
                result = fixture_pair_truth(case, 2, 5)
                np.testing.assert_array_equal(result['transforms'][0][:2, 2], expected[scene_id])
                np.testing.assert_array_equal(result['transforms'][2], np.eye(3))
                expected_target = case.source_local_to_screen(5) @ np.linalg.inv(case.source_local_to_screen(2))
                np.testing.assert_array_equal(result['transforms'][1], expected_target)
                for matrix in result['transforms'].values():
                    np.testing.assert_array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))
                for side in ('source', 'target'):
                    owners = result[side+'_owners']
                    self.assertEqual(owners.dtype, np.int16)
                    self.assertEqual(owners.shape, (64, 96))
                    self.assertEqual(set(result[side+'_counts']), {0, 1, 2})
                    total = sum(row['uniquely_owned_visible_pixels'] for row in result[side+'_counts'].values())
                    self.assertEqual(total + result['metadata'][side+'_ambiguous_pixels'], owners.size)

    def test_grain_does_not_change_any_scene_ownership_or_geometry(self):
        for scene_id in SCENE_IDS:
            with self.subTest(scene_id=scene_id):
                clean = fixture_pair_truth(make_regression_case(scene_id, screen_shape=(64, 96), noise_sigma=0), 4, 9)
                grain = fixture_pair_truth(make_regression_case(scene_id, screen_shape=(64, 96), noise_sigma=1.7), 4, 9)
                for side in ('source', 'target'):
                    np.testing.assert_array_equal(clean[side+'_owners'], grain[side+'_owners'])
                    self.assertEqual(clean[side+'_counts'], grain[side+'_counts'])
                for layer in (0, 1, 2):
                    np.testing.assert_array_equal(clean['transforms'][layer], grain['transforms'][layer])

    def test_exact_alpha_mixtures_front_dominance_and_contribution_counts(self):
        target = np.array([[0., 1., .5, .5, 1., 0., np.nextafter(np.float32(1), np.float32(0))]], np.float32)
        front = np.array([[0., 0., 0., 1., .5, .5, 0.]], np.float32)
        result = fixture_pair_truth(ControlledCase(target, front), 0, 1)
        np.testing.assert_array_equal(result['source_owners'], [[0, 1, -1, 2, -1, -1, -1]])
        counts = result['source_counts']
        self.assertEqual(counts[0], dict(intrinsic_positive_pixels=7,
            contributing_positive_pixels=4, uniquely_owned_visible_pixels=1))
        self.assertEqual(counts[1], dict(intrinsic_positive_pixels=5,
            contributing_positive_pixels=4, uniquely_owned_visible_pixels=1))
        self.assertEqual(counts[2], dict(intrinsic_positive_pixels=3,
            contributing_positive_pixels=3, uniquely_owned_visible_pixels=1))
        self.assertEqual(result['metadata']['source_ambiguous_pixels'], 4)

    def test_missing_and_entirely_translucent_slots_remain_counted(self):
        shape = (2, 3)
        for alpha, visible in ((0., 0), (.25, 6)):
            with self.subTest(alpha=alpha):
                result = fixture_pair_truth(ControlledCase(np.full(shape, alpha, np.float32),
                    np.zeros(shape, np.float32)), 0, 1)
                self.assertEqual(result['source_counts'][1]['contributing_positive_pixels'], visible)
                self.assertEqual(result['source_counts'][1]['uniquely_owned_visible_pixels'], 0)
                self.assertEqual(result['source_counts'][2]['contributing_positive_pixels'], 0)
                self.assertEqual(set(result['transforms']), {0, 1, 2})
                self.assertEqual(set(result['source_contributing_hulls']), {0, 1, 2})
                hull = result['source_contributing_hulls'][1]
                self.assertEqual(hull.dtype, np.float64)
                self.assertEqual(hull.shape, (0, 2) if alpha == 0 else (4, 2))
                self.assertEqual(result['source_contributing_hulls'][2].shape, (0, 2))

    def test_actual_entry_offscreen_target_is_not_dropped(self):
        case = make_regression_case('entry', screen_shape=(64, 96), noise_sigma=0)
        result = fixture_pair_truth(case, 0, 2)
        self.assertEqual(result['source_counts'][1]['intrinsic_positive_pixels'], 0)
        self.assertEqual(result['source_counts'][1]['contributing_positive_pixels'], 0)
        self.assertIn(1, result['transforms'])
        self.assertNotEqual(result['transforms'][1][0, 2], 0)

    def test_new_entry_target_hull_is_retained_when_source_hull_is_empty(self):
        case = make_regression_case('entry', screen_shape=(64, 96), noise_sigma=0)
        result = fixture_pair_truth(case, 0, 24)
        self.assertEqual(result['source_contributing_hulls'][1].shape, (0, 2))
        self.assertGreater(result['target_counts'][1]['contributing_positive_pixels'], 0)
        self.assertGreater(len(result['target_contributing_hulls'][1]), 0)
        self.assertNotEqual(result['transforms'][1][0, 2], 0)

    def test_redraw_keeps_nonzero_placement_and_endpoint_flags_are_separate(self):
        case = ControlledCase(np.ones((2, 2), np.float32), np.zeros((2, 2), np.float32))
        changed = fixture_pair_truth(case, 2, 3)
        self.assertEqual(dict(changed['artwork_changed']), {0: False, 1: True, 2: False})
        np.testing.assert_array_equal(changed['transforms'][1][:2, 2], [2, -1])
        self.assertTrue(changed['metadata']['target_exposure_changed_within_interval'])
        recurring = fixture_pair_truth(case, 0, 6)
        self.assertFalse(recurring['artwork_changed'][1])
        self.assertTrue(recurring['metadata']['target_exposure_changed_within_interval'])
        np.testing.assert_array_equal(recurring['transforms'][1][:2, 2], [12, -6])

    def test_reverse_pairs_invert_transforms(self):
        case = ControlledCase(np.ones((2, 2), np.float32), np.zeros((2, 2), np.float32))
        forward, reverse = fixture_pair_truth(case, 2, 7), fixture_pair_truth(case, 7, 2)
        for layer in (0, 1, 2):
            np.testing.assert_array_equal(reverse['transforms'][layer], np.linalg.inv(forward['transforms'][layer]))

    def test_outputs_detached_immutable_and_inputs_preserved(self):
        target = np.array([[0., 1.], [.5, 1.]], np.float32)
        front = np.zeros((2, 2), np.float32)
        original = target.copy()
        result = fixture_pair_truth(ControlledCase(target, front), 0, 1)
        np.testing.assert_array_equal(target, original)
        for array in (result['source_owners'], result['target_owners'], *result['transforms'].values(),
                *result['source_contributing_hulls'].values(), *result['target_contributing_hulls'].values()):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(TypeError):
            result['artwork_changed'][1] = True
        with self.assertRaises(TypeError):
            result['source_counts'][1]['contributing_positive_pixels'] = 999
        target[:] = 0
        front[:] = 1
        np.testing.assert_array_equal(result['source_owners'], [[0, 1], [-1, 1]])

    def test_entry_brightness_caveat_does_not_claim_background_redraw(self):
        case = make_regression_case('entry', screen_shape=(64, 96), noise_sigma=0)
        result = fixture_pair_truth(case, 0, 24)
        self.assertTrue(result['metadata']['background_brightness_changes'])
        self.assertEqual(result['metadata']['source_background_brightness_offset'], 0)
        self.assertEqual(result['metadata']['target_background_brightness_offset'], 4)
        self.assertFalse(result['artwork_changed'][0])
        self.assertFalse(result['metadata']['source_pack_authentication_performed_here'])
        self.assertFalse(result['metadata']['descriptor_generating_layer_identified'])

    def test_invalid_ids_alpha_and_rendered_placement_refuse(self):
        case = ControlledCase(np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32))
        for source, target in ((0, 0), (-1, 1), (0, 49), (True, 1), (0., 1)):
            with self.subTest(source=source, target=target), self.assertRaises(ValueError):
                fixture_pair_truth(case, source, target)
        for alpha in (np.nan, -.01, 1.01):
            case.target_alpha[0, 0] = alpha
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                fixture_pair_truth(case, 0, 1)
        case.target_alpha[:] = 0
        old = case.truth.layers_at

        def shifted(time):
            context = old(time)
            context.local_to_screen[0, 2] += .5
            return context

        case.truth.layers_at = shifted
        with self.assertRaisesRegex(ValueError, 'integer translation'):
            fixture_pair_truth(case, 0, 1)


if __name__ == '__main__':
    unittest.main()
