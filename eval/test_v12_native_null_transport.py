"""Geometry, full-path disjointness and temporal energy control for native audit."""
import unittest

import numpy as np

from probes.probe_v12_native_null_transport import choose_disjoint_paths, null_valid, sequence_summary


class NativeNullTransportTests(unittest.TestCase):
    def test_all_time_spatial_footprints_are_disjoint_not_only_anchor_points(self):
        paths = np.array([[[2, 5], [10, 5]], [[10, 5], [18, 5]],
                          [[5, 5], [13, 5]], [[2, 12], [10, 12]]])
        selected = choose_disjoint_paths(paths, np.ones(4, bool), (24, 24), radius=1, maximum=10)
        np.testing.assert_array_equal(selected, [0, 2, 3])
        footprints = []
        for index in selected:
            points = {(x+dx, y+dy) for x, y in paths[index] for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
            self.assertFalse(any(points & previous for previous in footprints))
            footprints.append(points)

    def test_null_valid_uses_own_source_geometry_and_visibility(self):
        visible = np.ones((8, 10), bool)
        visible[1, 1] = False
        source = dict(translation=np.array([3, 3]), visible=visible)
        points = np.array([[1, 1], [3, 3], [6, 3], [-1, 0], [9, 7]])
        np.testing.assert_array_equal(null_valid(points, source, (3, 3)), [False, False, True, False, True])

    def test_full_covariance_retains_cross_time_gain_beyond_diagonal_energy(self):
        backgrounds = np.full((4, 3), 100.)
        shared = np.repeat(np.array([-1., 1.])[:, None, None], 4, axis=1)*np.ones((1, 1, 3))
        alternating = shared*np.array([1, -1, 1, -1])[None, :, None]
        first, second = (sequence_summary(values, np.eye(3), backgrounds) for values in (shared, alternating))
        self.assertEqual(first['summed_marginal_energy'], second['summed_marginal_energy'])
        self.assertEqual(first['full_path_fitted_mean_gain']['mean'], 12)
        self.assertEqual(second['full_path_fitted_mean_gain']['mean'], 0)
        self.assertEqual(first['zero_cross_time_second_moment_surrogate_gain'], 3)
        self.assertEqual(first['gray_covariance'][0][1], 1)
        self.assertEqual(second['gray_covariance'][0][1], -1)
        self.assertFalse(first['gaussian_or_probability_bound'])

    def test_empty_group_is_unobserved_not_nan_or_success(self):
        report = sequence_summary(np.empty((0, 3, 3)), np.eye(3), np.full((3, 3), 100.))
        self.assertEqual(report, dict(paths=0, status='unobserved'))


if __name__ == '__main__':
    unittest.main()
