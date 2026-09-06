"""Controls for read-only cycle identity and native-patch diagnostics."""
import unittest

import cv2
import numpy as np

from probes.audit_registration_cycles import (
    common_support, continuity_alternative, cycle_audit, native_patch_scores,
    resize_to_native, transformed,
)


def translation(x):
    return [[1., 0., x], [0., 1., 0.], [0., 0., 1.]]


def pair(source, target, source_groups, target_groups, translations, selected=0):
    p, q = np.concatenate(source_groups), np.concatenate(target_groups)
    hypotheses, start = [], 0
    for group, shift in zip(source_groups, translations):
        hypotheses.append(dict(validated=True, matrix=translation(shift),
                               support_indices=list(range(start, start + len(group)))))
        start += len(group)
    return dict(source=source, target=target, selected=selected, matrix=hypotheses[selected]['matrix'],
                discovery=dict(source_points=p.tolist(), target_points=q.tolist(), hypotheses=hypotheses))


class RegistrationCycleAuditTests(unittest.TestCase):
    def test_observed_identity_continuity_selects_alternative_without_closure_objective(self):
        fixed = np.array([[50., 80.], [60., 90.], [70., 80.]])
        moving = np.array([[30., 30.], [40., 40.], [50., 30.]])
        pairs = [pair(0, 1, [fixed, moving], [fixed, moving + [10, 0]], [0, 10]),
                 pair(1, 2, [moving + [10, 0]], [moving + [20, 0]], [10]),
                 pair(0, 2, [moving], [moving + [20, 0]], [20])]
        graph = dict(pairs=pairs, frame_indices=[0, 1, 2])
        cycle = dict(edge_index=2, path_edge_indices=[0, 1], status='inconsistent_cycle')
        original = cycle_audit(graph, cycle)
        alternative = continuity_alternative(graph, cycle)
        self.assertAlmostEqual(original['p90_error'], 10.)
        self.assertEqual(original['minimum_shared_features'], 0)
        self.assertEqual(alternative['changed_edges'], [0])
        self.assertAlmostEqual(alternative['p90_error'], 0.)
        self.assertEqual(alternative['minimum_shared_features'], 3)
        self.assertEqual(graph['pairs'][0]['selected'], 0)

    def test_reverse_tree_step_has_correct_direction(self):
        points = np.array([[30., 30.], [40., 40.], [50., 30.]])
        graph = dict(frame_indices=[3, 5, 7], pairs=[
            pair(0, 1, [points], [points + [10, 0]], [10]),
            pair(0, 2, [points], [points + [20, 0]], [20]),
            pair(1, 2, [points + [10, 0]], [points + [20, 0]], [10])])
        cycle = dict(edge_index=2, path_edge_indices=[0, 1], status='consistent_cycle')
        result = cycle_audit(graph, cycle)
        self.assertAlmostEqual(result['p90_error'], 0.)
        self.assertEqual(result['selected_path'][0]['source'], 1)
        self.assertEqual(result['selected_path'][0]['target'], 0)

    def test_resizing_maps_pixel_centers_not_just_coordinates(self):
        matrix = resize_to_native((1080, 1920), (360, 640))
        np.testing.assert_allclose(transformed(np.array([[0., 0.], [1., 1.]]), matrix),
                                   [[1., 1.], [4., 4.]])

    def test_native_patches_discriminate_measured_shift_and_missing_support(self):
        rng = np.random.default_rng(33)
        image = cv2.GaussianBlur(rng.uniform(0, 255, (96, 128, 3)).astype(np.float32), (5, 5), .8)
        target = cv2.warpAffine(image, np.array(translation(8.))[:2], (128, 96))
        points = np.array([[40., 40.], [75., 60.], [120., 90.]])
        correct = native_patch_scores(image, target, points, np.array(translation(8.)))
        wrong = native_patch_scores(image, target, points, np.eye(3))
        self.assertEqual(correct['summary']['attempted_patches'], 3)
        self.assertEqual(correct['summary']['observed_patches'], 2)
        self.assertLess(correct['summary']['raw_rgb_mae']['p90'], 1e-5)
        self.assertGreater(wrong['summary']['structure_rgb_mae']['p50'], 2.)

    def test_shared_feature_identity_is_not_hull_overlap(self):
        first = np.array([[0., 0.], [100., 100.]])
        second = np.array([[0., 100.], [100., 0.]])
        self.assertEqual(common_support(first, second)['shared_features'], 0)
        self.assertEqual(common_support(first, first)['overlap_smaller'], 1.)


if __name__ == '__main__':
    unittest.main()
