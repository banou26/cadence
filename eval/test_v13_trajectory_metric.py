import unittest

import numpy as np

from probes.probe_v13_trajectory_metric import compare_metrics


def data():
    rng = np.random.default_rng(753)
    n, k = 8, 40
    b = np.repeat(np.linspace(110, 130, n)[:, None], 3, axis=1)
    residuals = (rng.normal(size=(k, 1, 1)) + rng.normal(size=(k, n, 1))*.2)*np.ones((1, 1, 3))
    return dict(source_ids=np.arange(n), groups=np.arange(k)%2, corrected=residuals,
                target_backgrounds=b, query_corrected_images=b+residuals[0])


class TrajectoryMetricTests(unittest.TestCase):
    def test_insufficient_paths_abstain_without_fitting(self):
        report, arrays = compare_metrics(data())
        self.assertEqual(report['status'], 'insufficient_complete_group_paths')
        self.assertIsNone(report['opacity_decision'])
        self.assertEqual(arrays, {})

    def test_fixed_train_test_and_identical_diagonal_blocks(self):
        bundle = data()
        report, arrays = compare_metrics(bundle, minimum_group_paths=16, maximum_validation_fits=4)
        train = bundle['corrected'][bundle['groups'] == 0].reshape(20, 24)
        np.testing.assert_array_equal(arrays['training_path_indices'], np.arange(0, 40, 2))
        np.testing.assert_allclose(arrays['full_second_moment'], train.T@train/20)
        for t in range(8):
            sl = slice(3*t, 3*t+3)
            np.testing.assert_array_equal(arrays['full_second_moment'][sl, sl],
                                          arrays['block_diagonal_second_moment'][sl, sl])
        self.assertEqual(report['validation_fits'], 4)
        self.assertGreater(report['temporal_offdiagonal_frobenius'], 0)
        self.assertLess(report['metrics']['full']['maximum_null_fit_gap'], 1e-6)

    def test_validation_mutation_cannot_change_training_metric_or_query(self):
        bundle = data()
        first, a = compare_metrics(bundle, minimum_group_paths=16, maximum_validation_fits=2)
        bundle['corrected'][bundle['groups'] == 1] += 3.
        second, b = compare_metrics(bundle, minimum_group_paths=16, maximum_validation_fits=2)
        np.testing.assert_array_equal(a['full_second_moment'], b['full_second_moment'])
        self.assertEqual(first['metrics']['full']['query'], second['metrics']['full']['query'])
        self.assertNotEqual(first['metrics']['full']['validation_gaussian_score'],
                            second['metrics']['full']['validation_gaussian_score'])

    def test_invalid_group_ids_order_and_nonfinite_rejected(self):
        for key, value in (('groups', np.zeros(39)), ('source_ids', np.arange(8)[::-1]),
                           ('query_corrected_images', np.full((8, 3), np.nan))):
            bundle = data()
            bundle[key] = value
            with self.assertRaises(ValueError):
                compare_metrics(bundle)
        with self.assertRaises(ValueError):
            compare_metrics(data(), maximum_validation_fits=True)


if __name__ == '__main__':
    unittest.main()
