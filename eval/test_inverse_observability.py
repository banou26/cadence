"""Global normal-matrix controls; no recovery pixels or oracle images involved."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence

from cadence.inverse_observability import assess_normal


def _joint_design(weights, backgrounds):
    weights, backgrounds = np.asarray(weights, float), np.asarray(backgrounds, float)
    rows, size = [], weights.shape[1]
    center = np.median(backgrounds, axis=0)
    for row, below in zip(weights, backgrounds):
        for channel in range(3):
            equation = np.zeros(4 * size)
            equation[channel * size:(channel + 1) * size] = row
            equation[3 * size:] = (center[channel] - below[channel]) * row
            rows.append(equation)
    matrix = np.asarray(rows)
    norms = np.linalg.norm(matrix, axis=0)
    return matrix / np.where(norms > 0, norms, 1.)


class InverseObservabilityTests(unittest.TestCase):
    def test_repeated_half_phase_is_globally_rank_four_of_eight(self):
        backgrounds = [[.1 + i * .08, .8 - i * .06, .2 + (i % 3) * .19] for i in range(8)]
        design = _joint_design(np.full((8, 2), .5), backgrounds)
        self.assertEqual(np.linalg.matrix_rank(design), 4)
        result = assess_normal(design.T @ design, np.arange(8))
        self.assertEqual(result['status'], 'rank_deficient')
        self.assertEqual(result['numerical_rank'], 4)
        self.assertTrue(result['converged'])
        self.assertLess(result['eigenvalue_ratio'], 1e-12)

    def test_constant_background_retains_zero_opacity_columns(self):
        weights = np.tile(np.eye(3), (4, 1))
        design = _joint_design(weights, np.full((12, 3), .4))
        self.assertTrue((design[:, 9:] == 0).all())
        result = assess_normal(sparse.csr_matrix(design.T @ design), np.arange(12))
        self.assertEqual(result['active_size'], 12)
        self.assertEqual(result['numerical_rank'], 9)
        self.assertEqual(result['status'], 'rank_deficient')

    def test_varied_sampling_and_background_resolve_the_joint_design(self):
        weights, backgrounds = [], []
        for index in range(12):
            phase = (index % 3) / 2
            weights.append([1 - phase, phase])
            backgrounds.append([.1 + .06 * index, .2 + .1 * (index % 4), .8 - .05 * index])
        design = _joint_design(weights, backgrounds)
        result = assess_normal(design.T @ design, np.arange(8))
        self.assertEqual(np.linalg.matrix_rank(design), 8)
        self.assertEqual(result['status'], 'full_rank')
        self.assertEqual(result['numerical_rank'], 8)
        self.assertTrue(result['residuals_accepted'])
        self.assertGreater(result['eigenvalue_ratio'], .01)

    def test_ill_conditioning_is_not_promoted_to_full_rank(self):
        correlation = 1 - 1e-7
        normal = np.array([[1, correlation], [correlation, 1]])
        result = assess_normal(normal, [0, 1])
        self.assertEqual(result['status'], 'ill_conditioned')
        self.assertEqual(result['numerical_rank'], 2)
        self.assertAlmostEqual(result['eigenvalue_ratio'], (1 - correlation) / (1 + correlation), places=14)
        self.assertAlmostEqual(result['design_singular_value_ratio'] ** 2, result['eigenvalue_ratio'])

    def test_inactive_variables_are_only_selected_by_caller(self):
        matrix = sparse.diags([0., 1., 0., 2.], format='csr')
        selected = assess_normal(matrix, [1, 3])
        included_zero = assess_normal(matrix, [1, 2, 3])
        boolean_selection = assess_normal(matrix, np.array([False, True, False, True]))
        self.assertEqual(selected['status'], 'full_rank')
        self.assertEqual(selected['inactive_size'], 2)
        self.assertEqual(included_zero['status'], 'rank_deficient')
        self.assertEqual(boolean_selection, selected)
        np.testing.assert_array_equal(matrix.diagonal(), [0, 1, 0, 2])

    def test_large_sparse_well_conditioned_system_converges_deterministically(self):
        matrix = sparse.diags([np.full(299, -.1), np.ones(300), np.full(299, -.1)],
                              [-1, 0, 1], format='csr')
        first = assess_normal(matrix, np.arange(300))
        second = assess_normal(matrix, np.arange(300))
        self.assertEqual(first['method'], 'sparse_eigsh_SA_LA')
        self.assertEqual(first['status'], 'full_rank')
        self.assertTrue(first['converged'])
        self.assertLess(first['maximum_relative_residual'], 1e-7)
        self.assertAlmostEqual(first['minimum_eigenvalue'], second['minimum_eigenvalue'], places=12)
        self.assertAlmostEqual(first['maximum_eigenvalue'], second['maximum_eigenvalue'], places=12)
        self.assertIsNone(first['numerical_rank'])

    def test_sparse_rank_deficiency_is_detected_without_dropping_zero_columns(self):
        matrix = sparse.diags(np.r_[np.ones(299), 0.], format='csr')
        result = assess_normal(matrix, np.arange(300))
        self.assertEqual(result['status'], 'rank_deficient')
        self.assertEqual(result['active_size'], 300)
        self.assertLess(result['eigenvalue_ratio'], 1e-12)
        self.assertGreater(result['minimum_solver_shift'], 0)

    def test_sparse_noncoordinate_nullspace_is_not_lost_by_the_eigensolver(self):
        repeated = sparse.csr_matrix([[.5, .5], [.5, .5]])
        matrix = sparse.block_diag((sparse.eye(298), repeated), format='csr')
        self.assertTrue((matrix.diagonal() > 0).all())
        result = assess_normal(matrix, np.arange(300))
        self.assertEqual(result['status'], 'rank_deficient')
        self.assertLess(result['minimum_residual'], 1e-10)
        self.assertLess(abs(result['minimum_eigenvalue']), 1e-10)

    def test_large_zero_normal_matrix_is_rank_deficient_without_arpack(self):
        with patch('cadence.inverse_observability.eigsh', side_effect=AssertionError('not needed')):
            result = assess_normal(sparse.csr_matrix((300, 300)), np.arange(300))
        self.assertEqual(result['status'], 'rank_deficient')
        self.assertEqual(result['numerical_rank'], 0)
        self.assertTrue(result['converged'])

    def test_sparse_nonconvergence_is_explicitly_inconclusive(self):
        error = ArpackNoConvergence('bounded test failure', np.empty(0), np.empty((300, 0)))
        with patch('cadence.inverse_observability.eigsh', side_effect=error) as solver:
            result = assess_normal(sparse.eye(300), np.arange(300), maxiter=7)
        self.assertEqual(result['status'], 'inconclusive')
        self.assertFalse(result['converged'])
        self.assertIn('ArpackNoConvergence', result['reason'])
        self.assertEqual(solver.call_args.kwargs['maxiter'], 7)
        self.assertEqual(result['maximum_iterations'], 7)

    def test_smallest_failure_does_not_promote_converged_largest_eigenpair(self):
        vector = np.zeros((300, 1)); vector[0, 0] = 1
        error = ArpackNoConvergence('smallest unresolved', np.empty(0), np.empty((300, 0)))
        with patch('cadence.inverse_observability.eigsh', side_effect=[(np.array([1.]), vector), error]):
            result = assess_normal(sparse.eye(300), np.arange(300))
        self.assertEqual(result['status'], 'inconclusive')
        self.assertFalse(result['converged'])
        self.assertEqual(result['maximum_eigenvalue'], 1.)
        self.assertIsNone(result['minimum_eigenvalue'])

    def test_invalid_eigenpair_residual_cannot_be_accepted(self):
        vector = np.zeros((300, 1)); vector[0, 0] = 1
        with patch('cadence.inverse_observability.eigsh', return_value=(np.array([.5]), vector)):
            result = assess_normal(sparse.eye(300), np.arange(300))
        self.assertEqual(result['status'], 'inconclusive')
        self.assertFalse(result['residuals_accepted'])
        self.assertIn('residual', result['reason'])

    def test_nonfinite_eigensolver_return_stays_json_safe_and_inconclusive(self):
        with patch('cadence.inverse_observability.eigsh', return_value=(np.array([np.nan]), np.ones((300, 1)))):
            result = assess_normal(sparse.eye(300), np.arange(300))
        self.assertEqual(result['status'], 'inconclusive')
        self.assertFalse(result['converged'])
        json.dumps(result, allow_nan=False)

    def test_threshold_uncertainty_is_inconclusive_not_loosened(self):
        # The eigenvalue is exactly at the conditioning threshold; a finite
        # backward-error interval must not be converted into acceptance.
        angle = .37
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        matrix = rotation @ np.diag([1e-6, 1.]) @ rotation.T
        result = assess_normal(matrix, [0, 1])
        self.assertIn(result['status'], ('inconclusive', 'ill_conditioned'))
        self.assertNotEqual(result['status'], 'full_rank')

    def test_empty_zero_and_indefinite_systems_are_not_accepted(self):
        empty = assess_normal(np.eye(3), [])
        zero = assess_normal(np.zeros((3, 3)), [0, 1, 2])
        negative = assess_normal(np.diag([-1., 1.]), [0, 1])
        self.assertEqual(empty['status'], 'inconclusive')
        self.assertEqual(zero['status'], 'rank_deficient')
        self.assertEqual(zero['numerical_rank'], 0)
        self.assertEqual(negative['status'], 'invalid_psd')
        for result in (empty, zero, negative):
            json.dumps(result, allow_nan=False)

    def test_invalid_matrix_columns_and_configuration_are_rejected(self):
        for matrix, columns in ((np.ones((2, 3)), [0]), (np.array([[1, 1], [0, 1]]), [0, 1]),
                                (np.full((2, 2), np.nan), [0]), (np.eye(2, dtype=complex), [0]),
                                (np.eye(2), [0, 0]), (np.eye(2), [-1]), (np.eye(2), [2]),
                                (np.eye(2), [.5]), (np.eye(2), np.array([True]))):
            with self.subTest(columns=columns):
                with self.assertRaises(ValueError):
                    assess_normal(matrix, columns)
        for options in ({'maxiter': 0}, {'dense_limit': False}, {'tolerance': np.nan},
                        {'rank_ratio_threshold': 1e-3, 'conditioning_ratio_threshold': 1e-4}):
            with self.assertRaises(ValueError):
                assess_normal(np.eye(2), [0, 1], **options)


if __name__ == '__main__':
    unittest.main()
