"""Flattened-input recovery fixtures detect incorrect geometry without leaking truth."""
from dataclasses import fields
import unittest

import cv2
import numpy as np

from eval.recovery_fixture import ObservationPair, ObservationSequence, make_recovery_suite


class RecoveryFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_recovery_suite()
        cls.by_name = {case.name: case for case in cls.cases}

    def test_observation_objects_contain_only_images_and_times(self):
        self.assertEqual([f.name for f in fields(ObservationPair)], ['source', 'target', 'source_time', 'target_time'])
        self.assertEqual([f.name for f in fields(ObservationSequence)], ['frames', 'times', 'source_fps'])
        pair = self.cases[0].observations.pair(0)
        self.assertEqual(pair.source.dtype, np.float32)
        self.assertFalse(pair.source.flags.writeable)
        self.assertFalse(hasattr(pair, 'truth'))
        self.assertFalse(hasattr(self.cases[0].observations, 'transforms'))

    def test_all_cases_are_deterministic_and_bounded(self):
        rerun = make_recovery_suite()
        self.assertEqual(sum(len(case.observations.frames) - 1 for case in self.cases), 30)
        for first, second in zip(self.cases, rerun):
            np.testing.assert_array_equal(first.observations.frames, second.observations.frames)
            self.assertIn(first.observations.frames.shape[2], (384, 512))

    def test_exact_ambiguity_has_identical_inputs_but_different_fractional_truth(self):
        smooth = self.by_name['ambiguous_continuous']
        stepped = self.by_name['ambiguous_stepped']
        np.testing.assert_array_equal(smooth.observations.frames, stepped.observations.frames)
        self.assertEqual(smooth.ambiguity_group, stepped.ambiguity_group)
        self.assertFalse(smooth.truth.pair(0).unique_fractional_truth)
        self.assertFalse(stepped.truth.pair(0).unique_fractional_truth)
        error = np.abs(smooth.truth.render(.6) - stepped.truth.render(.6))
        self.assertGreater((error.max(axis=2) > 10).sum(), 100)

    def test_each_case_has_per_layer_denominators_and_correct_coordinate_shapes(self):
        for case in self.cases:
            for index in range(len(case.observations.frames) - 1):
                pair = case.truth.pair(index)
                self.assertEqual(set(pair.transforms), set(case.truth.layer_names))
                for name in pair.transforms:
                    self.assertEqual(pair.feature_masks[name].shape, case.observations.frames.shape[1:3])
                    self.assertFalse((pair.feature_masks[name] & ~pair.visible_masks[name]).any())
                    self.assertFalse((pair.target_masks[name] & ~pair.target_visible_masks[name]).any())
                    expected = case.truth.layer_transform(name, index + 1) @ np.linalg.inv(
                        case.truth.layer_transform(name, index))
                    np.testing.assert_allclose(pair.transforms[name], expected, atol=1e-10)

    def test_redraw_nuisance_does_not_shrink_full_visible_denominator(self):
        case = self.by_name['independent_redraw_noise']
        same, redraw = case.truth.pair(0), case.truth.pair(1)
        self.assertTrue(same.drawing_same['rear'])
        self.assertFalse(redraw.drawing_same['rear'])
        self.assertGreater(redraw.feature_masks['rear'].sum(), 50)
        self.assertGreater((redraw.visible_masks['rear'] & ~redraw.feature_masks['rear']).sum(), 100)
        self.assertGreater(redraw.visible_masks['rear'].sum(), redraw.feature_masks['rear'].sum())

    def test_camera_only_geometry_is_wrong_for_each_independently_moving_character(self):
        pair = self.by_name['independent_redraw_noise'].truth.pair(0)
        for name in ('rear', 'front'):
            y, x = np.nonzero(pair.feature_masks[name])
            self.assertGreater(len(x), 100)
            points = np.stack([x, y, np.ones_like(x)], axis=1)
            expected = points @ pair.transforms[name].T
            wrong = points @ pair.transforms['background'].T
            self.assertGreater(np.linalg.norm(expected[:, :2] - wrong[:, :2], axis=1).mean(), 2)

    def test_held_placement_is_wrong_inside_an_exact_repeated_drawing(self):
        truth = self.by_name['independent_redraw_noise'].truth
        self.assertTrue(all(truth.drawing_index(name, 0) == truth.drawing_index(name, 1)
                            for name in ('rear', 'front')))
        error = np.abs(truth.render(.8) - truth.control(.8, 'held-placement')).max(axis=2)
        for name, mask in truth.detail_masks(.8).items():
            self.assertGreater(mask.sum(), 50)
            self.assertGreater((error[mask] > 10).sum(), 50, name)

    def test_morph_control_corrupts_redrawing_artwork_at_correct_geometry(self):
        truth = self.by_name['independent_redraw_noise'].truth
        error = np.abs(truth.render(1.8) - truth.control(1.8, 'drawing-blend'))
        self.assertGreater(error[truth.visible_masks(1.8)['rear']].mean(), 3)
        np.testing.assert_array_equal(truth.render(1), truth.control(1, 'drawing-blend'))

    def test_crossing_occlusion_changes_visibility_and_penalizes_wrong_depth(self):
        truth = self.by_name['crossing_occlusion'].truth
        early = truth.visible_masks(0)['rear'].sum()
        late = [(t, truth.visible_masks(t)['rear'].sum()) for t in range(1, 8)]
        time, count = min(late, key=lambda item: item[1])
        self.assertLess(count, early * .8)
        self.assertGreater(np.abs(truth.render(time) - truth.control(time, 'reversed-depth')).max(), 20)
        pair = truth.pair(max(time - 1, 0), time)
        transform = pair.transforms['rear']
        predicted = cv2.warpAffine(pair.feature_masks['rear'].astype(np.float32), transform[:2],
                                   (truth.width, truth.height), flags=cv2.INTER_NEAREST) > .5
        self.assertLess((predicted & ~pair.target_visible_masks['rear']).sum(), 10)

    def test_noise_affects_observations_only_and_preserves_clean_truth(self):
        case = self.by_name['independent_redraw_noise']
        clean = case.truth.render(0)
        error = np.abs(case.observations.frames[0] - clean)
        self.assertGreater(error.mean(), .5)
        np.testing.assert_array_equal(clean, case.truth.render(0))

    def test_similarity_case_contains_genuine_independent_rotation_and_scale(self):
        pair = self.by_name['similarity_redraw'].truth.pair(0)
        for name in ('rear', 'front'):
            linear = pair.transforms[name][:2, :2]
            self.assertGreater(abs(linear[1, 0]), .005)
            self.assertGreater(abs(np.linalg.det(linear) - 1), .005)


if __name__ == '__main__':
    unittest.main()
