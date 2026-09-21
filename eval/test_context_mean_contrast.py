import unittest

import numpy as np

from probes.context_mean_contrast import (MeanContrastStencil, contrast_moments,
    mean_contrast_stencil, sample_contrasts, score_contrasts)


class MeanContrastTests(unittest.TestCase):
    def setUp(self):
        self.translations = np.array([[0, 0], [2, 0], [4, 1]], np.int64)
        self.anchors = np.array([[5, 5], [8, 7]], np.int64)
        self.bits = np.full((15, 20), 7, np.uint64)

    def stencil(self, query=(0, 1), held=(1, 2), qpos=(1, 0), hpos=(0, 0)):
        return mean_contrast_stencil(self.translations, np.array(qpos), np.array(hpos),
            np.array(query, np.int64), np.array(held, np.int64))

    def test_actual_two_paths_not_only_temporal_lag(self):
        stencil = self.stencil()
        self.assertEqual(stencil.source_ids.tolist(), [0, 1, 1, 2])
        self.assertEqual(stencil.offsets.tolist(), [[-1, 0], [1, 0], [2, 0], [4, 1]])
        np.testing.assert_array_equal(stencil.weights, [.5, .5, -.5, -.5])
        values = np.empty((3, 15, 20, 3), np.float32)
        y, x = np.indices(self.bits.shape)
        for time in range(3):
            values[time] = (100*time+x*x+3*y)[..., None]
        actual = sample_contrasts(values, self.bits, self.anchors, stencil)
        direct = []
        for x, y in self.anchors:
            direct.append((values[0, y, x-1]+values[1, y, x+1])/2
                -(values[1, y, x+2]+values[2, y+1, x+4])/2)
        np.testing.assert_array_equal(actual, direct)
        wrong = sample_contrasts(values, self.bits, self.anchors,
            self.stencil(qpos=(0, 0)))
        self.assertFalse(np.array_equal(actual, wrong))

    def test_coincident_identical_means_cancel_without_reading_values(self):
        stencil = self.stencil(query=(0, 1, 2), held=(0, 1, 2), qpos=(0, 0))
        self.assertEqual(len(stencil.weights), 0)
        np.testing.assert_array_equal(sample_contrasts(np.full((3, 15, 20, 3), np.nan),
            np.zeros_like(self.bits), self.anchors, stencil), np.zeros((2, 3)))

    def test_partially_shared_samples_combine_exactly(self):
        stencil = self.stencil(query=(0, 1, 2), held=(0, 1), qpos=(0, 0))
        self.assertEqual(stencil.source_ids.tolist(), [0, 1, 2])
        np.testing.assert_array_equal(stencil.weights, [-1/6, -1/6, 1/3])

    def test_known_exact_background_side_has_no_noise_terms(self):
        stencil = self.stencil(held=())
        self.assertEqual(stencil.source_ids.tolist(), [0, 1])
        result = sample_contrasts(np.full((3, 15, 20, 3), 3, np.float32),
            self.bits, self.anchors, stencil)
        np.testing.assert_array_equal(result, np.full((2, 3), 3))

    def test_uncertified_sample_fails_before_invalid_values_are_read(self):
        bits = self.bits.copy()
        bits[5, 4] &= np.uint64(6)
        with self.assertRaisesRegex(ValueError, 'uncertified'):
            sample_contrasts(np.full((3, 15, 20, 3), np.nan), bits,
                self.anchors, self.stencil())

    def test_only_selected_null_samples_are_inspected(self):
        values = np.full((3, 15, 20, 3), np.nan)
        stencil = self.stencil()
        for anchor in self.anchors:
            for source_id, offset in zip(stencil.source_ids, stencil.offsets):
                x, y = anchor+offset
                values[source_id, y, x] = 2
        np.testing.assert_array_equal(sample_contrasts(values, self.bits,
            self.anchors, stencil), np.zeros((2, 3)))

    def test_no_border_clamp_or_int64_wrap(self):
        with self.assertRaisesRegex(ValueError, 'outside screen'):
            sample_contrasts(np.zeros((3, 15, 20, 3)), self.bits,
                np.array([[0, 0]], np.int64), self.stencil())
        stencil = MeanContrastStencil(np.array([0]),
            np.array([[np.iinfo(np.int64).max, 0]]), np.array([1.]))
        with self.assertRaisesRegex(ValueError, 'outside screen'):
            sample_contrasts(np.zeros((3, 15, 20, 3)), self.bits, self.anchors, stencil)

    def test_invalid_sources_shapes_and_duplicates_refused(self):
        for kwargs in (dict(query=(0, 0)), dict(held=(3,)), dict(query=(-1,)),
                       dict(qpos=(.5, 0))):
            with self.assertRaises(ValueError):
                self.stencil(**kwargs)
        with self.assertRaises(ValueError):
            MeanContrastStencil(np.array([0, 0]), np.zeros((2, 2), np.int64), np.array([1., -1.]))
        with self.assertRaises(ValueError):
            MeanContrastStencil(np.array([0]), np.zeros((1, 2), np.int64), np.array([0.]))

    def test_stencil_owns_immutable_arrays(self):
        ids, offsets, weights = np.array([0]), np.zeros((1, 2), np.int64), np.array([1.])
        stencil = MeanContrastStencil(ids, offsets, weights)
        ids[0], offsets[0, 0], weights[0] = 2, 4, 7
        self.assertEqual(stencil.source_ids.tolist(), [0])
        self.assertEqual(stencil.offsets.tolist(), [[0, 0]])
        self.assertEqual(stencil.weights.tolist(), [1.])
        with self.assertRaises(ValueError):
            stencil.weights[0] = 2
        for value in (stencil.weights, stencil.offsets, stencil.source_ids):
            with self.assertRaises(ValueError):
                value.setflags(write=True)


class ContrastMomentTests(unittest.TestCase):
    def test_population_covariance_and_bias_are_both_retained(self):
        training = np.array([[1., 2., 3.], [3., 6., 9.]])
        model = contrast_moments(training)
        np.testing.assert_array_equal(model['mean'], [2, 4, 6])
        np.testing.assert_array_equal(model['covariance'], np.outer([1, 2, 3], [1, 2, 3]))
        report = score_contrasts(model, training)
        np.testing.assert_allclose(report['predicted_rmse'], report['validation_rmse'])
        self.assertEqual(report['bad_over_four'], 1)
        self.assertEqual(report['maximum_absolute_error'], 9)
        self.assertFalse(report['artifact_bound_claimed'])

    def test_validation_failure_does_not_refit_training(self):
        model = contrast_moments(np.zeros((4, 3)))
        report = score_contrasts(model, np.full((5, 3), 8.))
        self.assertEqual(report['bad_over_four'], 5)
        self.assertEqual(report['predicted_rmse'], [0, 0, 0])
        np.testing.assert_array_equal(model['mean'], np.zeros(3))

    def test_shared_noise_cancellation_is_not_endpoint_variance_sum(self):
        common = np.arange(12.).reshape(4, 3)
        independent_assumption = np.var(common, axis=0)*2
        paired = contrast_moments(common-common)
        np.testing.assert_array_equal(paired['covariance'], np.zeros((3, 3)))
        self.assertTrue(np.all(independent_assumption > 0))

    def test_invalid_moments_refused(self):
        for values in (np.zeros((1, 3)), np.zeros((2, 2)), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                contrast_moments(values)
        model = contrast_moments(np.zeros((2, 3)))
        model['covariance'][0, 0] = -1
        with self.assertRaises(ValueError):
            score_contrasts(model, np.zeros((2, 3)))

    def test_invalid_training_counts_and_overflow_refused(self):
        for count in (-12, 0, 1, True, 2.5):
            model = contrast_moments(np.zeros((2, 3)))
            model['samples'] = count
            with self.assertRaises(ValueError):
                score_contrasts(model, np.zeros((2, 3)))
        model = contrast_moments(np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, 'finite arithmetic'):
            score_contrasts(model, np.full((2, 3), 1e308))


if __name__ == '__main__':
    unittest.main()
