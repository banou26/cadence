"""Source-only sample boundaries and exact matching-control class separation."""
from copy import deepcopy
import unittest

import numpy as np

from probes.probe_v13_trajectory_classes import selected_samples, trajectory_key


class TrajectoryClassTests(unittest.TestCase):
    def sample(self):
        current = dict(alpha=np.full((1, 8), .5), supported=np.ones((1, 8), bool),
            observation_count=np.full((1, 8), 12, np.int32))
        current['alpha'][0, 0] = 0
        current['supported'][0, 1] = False
        current['observation_count'][0, 2] = 11
        gain = np.array([[.1, .1, .1, 2., 2.00001, .9, 1.01, 1.011]])
        diagnostic = dict(raw_endpoint_excess=np.stack((gain, gain), axis=-1),
            effective_endpoint_allowance=np.ones((1, 8, 2)), noise_energy_sum=np.ones((1, 8)),
            arithmetic_allowance=np.full((1, 8), .01))
        return current, diagnostic

    def test_sample_is_exact_explicit_gain_bound_with_original_support_and_views(self):
        current, diagnostic = self.sample()
        before = deepcopy((current, diagnostic))
        result = selected_samples(current, diagnostic)
        np.testing.assert_array_equal(result['mask'], [[False, False, False, True, False, True, True, True]])
        for actual, expected in zip((current, diagnostic), before):
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_actual_archived_cap_and_arithmetic_are_separate_not_replaced_by_energy_factor(self):
        current, diagnostic = self.sample()
        result = selected_samples(current, diagnostic)
        np.testing.assert_array_equal(result['admitted'], [[True, True, True, False, False, True, True, False]])
        np.testing.assert_allclose(result['raw_margin'], diagnostic['raw_endpoint_excess'][..., 0]-1)
        np.testing.assert_allclose(result['policy_margin'], result['raw_margin']-.01)
        self.assertTrue(result['admitted'][0, 5])  # Gain .9 exceeds the older occupancy-only .25 E.

    def test_invalid_archived_sample_data_rejected(self):
        for field, value in [('alpha', np.nan), ('alpha', 1.01), ('observation_count', -1)]:
            current, diagnostic = self.sample()
            current[field][0, 0] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                selected_samples(current, diagnostic)
        current, diagnostic = self.sample()
        diagnostic['noise_energy_sum'][0, 0] = np.inf
        with self.assertRaises(ValueError):
            selected_samples(current, diagnostic)

    def key_arguments(self):
        return ['b', [2, 4, 7], np.array([[100, -20], [103, -20], [109, -19]]),
            [(0, 1), (0, 1, 2), (0, 1, 2, 4)], [True, False, True]]

    def test_constant_spatial_translation_is_only_path_equivalence(self):
        arguments = self.key_arguments()
        expected = trajectory_key(*arguments)
        arguments[2] += [500, -900]
        self.assertEqual(trajectory_key(*arguments), expected)
        arguments[2][1, 0] += 1
        self.assertNotEqual(trajectory_key(*arguments), expected)

    def test_identity_visibility_full_donors_and_availability_never_pool(self):
        original = self.key_arguments()
        expected = trajectory_key(*original)
        for kind in ('identity', 'source', 'visibility', 'donor', 'availability'):
            arguments = deepcopy(original)
            if kind == 'identity': arguments[0] = 'a'
            elif kind == 'source': arguments[1][2] = 8
            elif kind == 'visibility':
                arguments[1] = arguments[1][1:]
                arguments[2] = arguments[2][1:]
                arguments[3] = arguments[3][1:]
                arguments[4] = arguments[4][1:]
            elif kind == 'donor': arguments[3][1] = (0, 2)  # Retain full masks even for an unavailable query.
            else: arguments[4][1] = True
            with self.subTest(kind=kind):
                self.assertNotEqual(trajectory_key(*arguments), expected)

    def test_inexact_geometry_nonchronological_or_invalid_patterns_rejected(self):
        for kind in ('float', 'duplicate', 'unordered', 'query_as_donor', 'nonboolean'):
            arguments = self.key_arguments()
            if kind == 'float': arguments[2] = arguments[2].astype(float)
            elif kind == 'duplicate': arguments[1][1] = 2
            elif kind == 'unordered': arguments[3][1] = (2, 0)
            elif kind == 'query_as_donor': arguments[3][1] = (0, 4)
            else: arguments[4][0] = 1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                trajectory_key(*arguments)


if __name__ == '__main__':
    unittest.main()
