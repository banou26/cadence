"""Whole-pixel timing, training boundaries and explicit non-target context."""
from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation, InverseConfig
from probes.probe_hd_drawing import composite_drawing, fit_case, sample_track


class HDTrackTests(unittest.TestCase):
    def setUp(self):
        self.matrices = np.repeat(np.eye(3)[None], 49, axis=0)
        self.matrices[:, 0, 2] = 101 + np.arange(49) * 7
        self.matrices[:, 1, 2] = 30 - np.arange(49) * 3
        self.identities = tuple('a' if (i // 6) % 2 == 0 else 'b' for i in range(49))

    def test_all_output_positions_are_integer_and_drawings_are_held(self):
        for index in range(121):
            sample = sample_track(self.matrices, self.identities, index)
            position = Fraction(index * 2, 5)
            expected_source = position.numerator // position.denominator
            self.assertEqual(sample.source_index, expected_source)
            self.assertEqual(sample.drawing_id, self.identities[expected_source])
            np.testing.assert_array_equal(sample.matrix[:2, 2], np.rint(sample.matrix[:2, 2]))
            self.assertLessEqual(float(np.abs(sample.rounding_error).max()), .5)

    def test_common_source_anchors_are_exact_without_previous_frame_slip(self):
        for index in range(0, 121, 5):
            sample = sample_track(self.matrices, self.identities, index)
            source = index * 2 // 5
            np.testing.assert_array_equal(sample.matrix, self.matrices[source])
            self.assertEqual(sample.drawing_id, self.identities[source])

    def test_only_query_position_is_rounded_not_source_measurements(self):
        matrices = self.matrices.copy()
        matrices[3, 0, 2] += 1e-10
        with self.assertRaises(ValueError):
            sample_track(matrices, self.identities, 5)
        matrices = self.matrices.copy()
        matrices[3, 0, 0] = 1.001
        with self.assertRaises(ValueError):
            sample_track(matrices, self.identities, 5)

    def test_endpoint_and_invalid_times_are_explicit(self):
        self.assertEqual(sample_track(self.matrices, self.identities, 120).source_index, 48)
        for index in (-1, 121, 1.2, True):
            with self.assertRaises(ValueError):
                sample_track(self.matrices, self.identities, index)
        for rate in (0, -24):
            with self.assertRaises(ValueError):
                sample_track(self.matrices, self.identities, 0, source_rate=rate)


class HDProbeBoundaryTests(unittest.TestCase):
    def _observation(self, source_id, drawing_id='a'):
        return CompositeObservation(source_id, drawing_id, source_id / 24,
                                    np.full((2, 3, 3), 100, np.float32),
                                    np.full((2, 3, 3), 40, np.float32),
                                    np.eye(3), np.ones((2, 3), bool))

    def test_only_training_observations_reach_fit(self):
        consumed = []
        observations = [self._observation(index) for index in (0, 2)]
        case = SimpleNamespace(training_source_ids=(0, 2), heldout_source_ids=(1,),
                               drawing_ids=('a',), local_shape=(2, 3),
                               input_observations=lambda identity: iter(observations))

        def fit(values, shape, **kwargs):
            consumed.extend(value.source_id for value in values)
            return 'fitted'

        with patch('probes.probe_hd_drawing.fit_integer_drawing', side_effect=fit):
            drawings, hashes = fit_case(case, InverseConfig())
        self.assertEqual(consumed, [0, 2])
        self.assertEqual(drawings, {'a': 'fitted'})
        self.assertEqual(set(hashes), {0, 2})
        self.assertTrue(all(len(value) == 64 for value in hashes.values()))

    def test_bad_partition_is_rejected_before_heldout_observation_is_yielded(self):
        consumed = []
        case = SimpleNamespace(training_source_ids=(0, 2), heldout_source_ids=(1,),
                               drawing_ids=('a',), local_shape=(2, 3),
                               input_observations=lambda identity: iter([self._observation(1)]))

        def fit(values, shape, **kwargs):
            consumed.extend(value.source_id for value in values)

        with patch('probes.probe_hd_drawing.fit_integer_drawing', side_effect=fit):
            with self.assertRaises(ValueError):
                fit_case(case, InverseConfig())
        self.assertEqual(consumed, [])

    def test_composition_uses_recovered_art_and_explicit_non_target_context(self):
        sample = SimpleNamespace(premultiplied=np.full((2, 3, 3), 100, np.float32),
                                 alpha=np.full((2, 3), .5, np.float32),
                                 supported=np.zeros((2, 3), bool))
        called = []

        def render(matrix, shape, *, require_complete):
            called.append((matrix, shape, require_complete))
            return sample

        matrix = np.eye(3)
        background = np.full((2, 3, 3), 80, np.float32)
        front = np.full((2, 3, 3), 12, np.float32)
        front_alpha = np.full((2, 3), .25, np.float32)
        front_alpha[0, 0] = 1
        prediction, supported = composite_drawing(SimpleNamespace(render=render), matrix,
                                                   background, front, front_alpha)
        np.testing.assert_array_equal(prediction[1], 117)
        np.testing.assert_array_equal(prediction[0, 0], 12)
        self.assertEqual(int(supported.sum()), 1)
        self.assertTrue(supported[0, 0])
        self.assertEqual(called[0][1:], ((2, 3), False))
        np.testing.assert_array_equal(called[0][0], matrix)


if __name__ == '__main__':
    unittest.main()
