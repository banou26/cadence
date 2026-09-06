"""Input isolation and independent forward-truth tests, not solver acceptance."""
from dataclasses import fields, replace
import unittest

import cv2
import numpy as np

from eval.inverse_drawing_fixture import (CONTEXT_PROVENANCE, HOLDOUT_RULE,
                                         InverseDrawingInput, InverseObservation,
                                         make_inverse_drawing_suite)


class InverseDrawingFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case.name: case for case in make_inverse_drawing_suite()}

    def test_training_input_contains_no_truth_or_holdout(self):
        self.assertEqual([field.name for field in fields(InverseDrawingInput)],
                         ['observations', 'local_shape', 'context_provenance'])
        self.assertEqual([field.name for field in fields(InverseObservation)],
                         ['source_id', 'drawing_id', 'time', 'image', 'background',
                          'local_to_screen', 'unoccluded', 'known_opaque', 'known_transparent'])
        for case in self.cases.values():
            training = case.recovery_input
            self.assertEqual(training.context_provenance, CONTEXT_PROVENANCE)
            self.assertFalse(hasattr(training, 'truth'))
            self.assertFalse(hasattr(training, 'heldout'))
            for observation in training.observations:
                self.assertFalse(hasattr(observation, 'alpha'))
                self.assertFalse(hasattr(observation, 'art'))
                self.assertFalse(hasattr(observation, 'premultiplied'))
                self.assertEqual(observation.image.dtype, np.float32)
                self.assertEqual(observation.background.dtype, np.float32)
                self.assertIsNone(observation.known_opaque)
                self.assertIsNone(observation.known_transparent)

    def test_predeclared_train_holdout_ids_and_times_are_disjoint(self):
        expected_heldout = set(range(1, 49, 4))
        for case in self.cases.values():
            training, heldout = case.recovery_input, case.heldout
            self.assertEqual(case.holdout_rule, HOLDOUT_RULE)
            self.assertEqual(set(heldout.source_ids), expected_heldout)
            self.assertFalse(set(training.source_ids) & set(heldout.source_ids))
            self.assertEqual(set(training.source_ids) | set(heldout.source_ids), set(range(49)))
            self.assertEqual(len(training.observations), 37)
            self.assertEqual(len(heldout.observations), 12)
            self.assertEqual(len(training.for_drawing('a').observations), 17)
            self.assertEqual(len(training.for_drawing('b').observations), 20)
            for partition in (training, heldout):
                times = [observation.time for observation in partition.observations]
                self.assertTrue(np.all(np.diff(times) > 0))
                for observation in partition.observations:
                    self.assertEqual(observation.time, observation.source_id / 24)
                    self.assertEqual(observation.drawing_id, case.truth.drawing_id_at(observation.time))
            self.assertEqual(training.observations[0].time, 0.)
            self.assertEqual(training.observations[-1].time, 2.)

    def test_input_arrays_cannot_alias_holdout_or_clean_oracle(self):
        case = self.cases['integer_exact']
        train, held = case.recovery_input.observations[0], case.heldout.observations[0]
        self.assertFalse(np.shares_memory(train.image, held.image))
        self.assertFalse(np.shares_memory(train.background, held.background))
        for observation in (train, held):
            for value in (observation.image, observation.background,
                          observation.local_to_screen, observation.unoccluded):
                self.assertFalse(value.flags.writeable)
        original = train.image.copy()
        changed_held = replace(held, image=np.zeros_like(held.image),
                               background=np.full_like(held.background, 222),
                               unoccluded=np.zeros_like(held.unoccluded))
        new_heldout = replace(case.heldout, observations=(changed_held,) + case.heldout.observations[1:])
        changed_case = replace(case, heldout=new_heldout)
        self.assertIs(changed_case.recovery_input, case.recovery_input)
        np.testing.assert_array_equal(train.image, original)

    def test_known_background_joint_equation_holds_on_all_unoccluded_samples(self):
        for name in ('integer_exact', 'subpixel_rotation', 'constant_background_ambiguity'):
            case = self.cases[name]
            for partition in (case.recovery_input, case.heldout):
                for observation in partition.observations:
                    identity = observation.drawing_id
                    matrix = observation.local_to_screen[:2]
                    p = cv2.warpAffine(case.truth.premultiplied[identity], matrix, (176, 128),
                                       flags=cv2.INTER_LINEAR)
                    alpha = cv2.warpAffine(case.truth.alpha[identity], matrix, (176, 128),
                                           flags=cv2.INTER_LINEAR)
                    predicted = p + (1 - alpha[..., None]) * observation.background
                    np.testing.assert_array_equal(predicted[observation.unoccluded],
                                                  observation.image[observation.unoccluded])

    def test_unoccluded_support_keeps_fractional_target_edges_and_excludes_front_alpha(self):
        case = self.cases['subpixel_rotation']
        partial_count = excluded_count = 0
        for observation in case.recovery_input.observations:
            layers = case.truth.layers_at(observation.time)
            np.testing.assert_array_equal(observation.unoccluded, layers.occluder_alpha == 0)
            partial = (layers.target_alpha > 0) & (layers.target_alpha < 1) & observation.unoccluded
            partial_count += partial.sum()
            excluded_count += (layers.occluder_alpha > 0).sum()
        self.assertGreater(partial_count, 1000)
        self.assertGreater(excluded_count, 1000)

    def test_optional_source_alpha_priors_do_not_remove_unlabelled_fractional_samples(self):
        cases = {case.name: case for case in make_inverse_drawing_suite(include_known_supports=True)}
        partial_count = 0
        for observation in cases['subpixel_rotation'].recovery_input.observations:
            layers = cases['subpixel_rotation'].truth.layers_at(observation.time)
            np.testing.assert_array_equal(observation.known_opaque,
                                          observation.unoccluded & (layers.target_alpha == 1))
            np.testing.assert_array_equal(observation.known_transparent,
                                          observation.unoccluded & (layers.target_alpha == 0))
            unlabelled = observation.unoccluded & ~(observation.known_opaque | observation.known_transparent)
            partial_count += unlabelled.sum()
            self.assertFalse(observation.known_opaque.flags.writeable)
        self.assertGreater(partial_count, 1000)
        for observation in cases['constant_background_ambiguity'].recovery_input.observations:
            self.assertIsNone(observation.known_opaque)
            self.assertIsNone(observation.known_transparent)

    def test_never_observed_foreground_has_no_unoccluded_forward_footprint(self):
        for case in self.cases.values():
            for partition in (case.recovery_input, case.heldout):
                for observation in partition.observations:
                    never = case.truth.never_observed_foreground[observation.drawing_id]
                    projected = cv2.warpAffine(never.astype(np.float32), observation.local_to_screen[:2],
                                               (176, 128), flags=cv2.INTER_LINEAR)
                    self.assertFalse(((projected > 0) & observation.unoccluded).any())
                    self.assertEqual(never.sum(), 30)

    def test_main_controls_have_genuine_background_variation_in_training_only(self):
        for name in ('integer_exact', 'subpixel_rotation', 'correlated_noise', 'subpixel_rotation_noise'):
            case = self.cases[name]
            for identity in ('a', 'b'):
                partition = case.recovery_input.for_drawing(identity)
                center_values = []
                for observation in partition.observations:
                    point = observation.local_to_screen @ np.array([40., 20., 1.])
                    x, y = np.rint(point[:2]).astype(int)
                    if 0 <= x < 176 and 0 <= y < 128:
                        center_values.append(observation.background[y, x])
                self.assertGreater(np.ptp(center_values, axis=0).min(), 40)

    def test_fixed_background_has_two_bounded_latent_opacity_solutions(self):
        truth = self.cases['constant_background_ambiguity'].truth
        for identity in ('a', 'b'):
            original, alternative = truth.alpha[identity], truth.alternative_alpha[identity]
            self.assertGreater(np.abs(original - alternative).max(), .09)
            p = truth.alternative_premultiplied[identity]
            self.assertTrue((p >= 0).all())
            self.assertTrue((p <= 255 * alternative[..., None] + 1e-5).all())
        for time in (*truth.times, .137, .913, 1.719):
            np.testing.assert_allclose(truth.render(time), truth.render(time, alternative=True),
                                       atol=6.2e-5, rtol=0)
        varied = self.cases['integer_exact'].truth
        self.assertGreater(np.abs(varied.render(.137) - varied.render(.137, alternative=True)).max(), 5)

    def test_actual_translucent_canonical_patch_is_not_just_a_resampling_edge(self):
        truth = self.cases['integer_exact'].truth
        for identity, expected in (('a', .35), ('b', .65)):
            patch = truth.translucent[identity]
            self.assertGreater(patch.sum(), 50)
            np.testing.assert_allclose(truth.alpha[identity][patch], expected, atol=1e-7, rtol=0)

    def test_noise_is_measurement_only_not_added_to_supplied_background(self):
        clean, noisy = self.cases['integer_exact'], self.cases['correlated_noise']
        clean_obs = sorted(clean.recovery_input.observations + clean.heldout.observations,
                           key=lambda observation: observation.source_id)
        noisy_obs = sorted(noisy.recovery_input.observations + noisy.heldout.observations,
                           key=lambda observation: observation.source_id)
        residual = []
        for first, second in zip(clean_obs, noisy_obs):
            np.testing.assert_array_equal(first.background, second.background)
            np.testing.assert_array_equal(first.unoccluded, second.unoccluded)
            np.testing.assert_array_equal(clean.truth.render(first.time), noisy.truth.render(second.time))
            residual.append(second.image - first.image)
        residual = np.stack(residual)
        self.assertGreater(residual.std(), 1.)
        temporal = np.corrcoef(residual[:-1, :, :, 0].ravel(), residual[1:, :, :, 0].ravel())[0, 1]
        spatial = np.corrcoef(residual[:, :, :-1, 0].ravel(), residual[:, :, 1:, 0].ravel())[0, 1]
        self.assertGreater(temporal, .65)
        self.assertGreater(spatial, .4)

    def test_arbitrary_time_oracle_and_repeated_generation_are_deterministic(self):
        repeated = {case.name: case for case in make_inverse_drawing_suite()}
        for name, case in self.cases.items():
            other = repeated[name]
            for first, second in zip(case.recovery_input.observations, other.recovery_input.observations):
                np.testing.assert_array_equal(first.image, second.image)
                np.testing.assert_array_equal(first.background, second.background)
            layers = case.truth.layers_at(.137)
            direct = layers.target_premultiplied + (1 - layers.target_alpha[..., None]) * layers.background
            direct = layers.occluder_premultiplied + (1 - layers.occluder_alpha[..., None]) * direct
            np.testing.assert_array_equal(case.truth.render(.137), direct)

    def test_invalid_partition_context_or_support_is_rejected(self):
        case = self.cases['integer_exact']
        observation = case.recovery_input.observations[0]
        for changes in ({'image': np.full_like(observation.image, np.nan)},
                        {'background': np.full_like(observation.background, -1)},
                        {'unoccluded': observation.unoccluded.astype(np.uint8)},
                        {'known_opaque': np.ones_like(observation.unoccluded)},
                        {'time': np.nan}, {'source_id': -1}):
            with self.subTest(changes=tuple(changes)):
                with self.assertRaises(ValueError):
                    replace(observation, **changes)
        with self.assertRaises(ValueError):
            replace(case.recovery_input, observations=(observation, observation))
        with self.assertRaises(ValueError):
            replace(case.recovery_input, context_provenance='inferred hidden background')
        with self.assertRaises(ValueError):
            replace(case, heldout=case.recovery_input)
        with self.assertRaises(ValueError):
            case.recovery_input.for_drawing('absent')
        with self.assertRaises(ValueError):
            make_inverse_drawing_suite(include_known_supports=1)


if __name__ == '__main__':
    unittest.main()
