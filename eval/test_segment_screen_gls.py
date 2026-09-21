"""Analytic sparse-segment controls, independent of native quality data."""
import unittest

import numpy as np

from probes.joint_screen_gls import JointScreenGLS, ScreenBlock
from probes.segment_screen_gls import SegmentAccumulator, compile_segments


class SegmentScreenTests(unittest.TestCase):
    def test_inactive_rows_change_linear_term_without_becoming_null_donors(self):
        temporal = np.array([[1., -.5], [-.5, 1.]])
        precision = np.kron(temporal, np.eye(3))
        accumulator = SegmentAccumulator(1)
        accumulator.add_block([0, -1], [[1., 0, 0], [0, 0, 0]],
            [[0., 0, 0], [-1, 0, 0]], precision)
        model = accumulator.finish()
        np.testing.assert_array_equal(model.matrix.toarray(), [[1.]])
        np.testing.assert_array_equal(model.linear, [.5])
        self.assertEqual(model.constant, .5)
        result = model.solve()
        np.testing.assert_allclose(result['point'], [.5], rtol=0, atol=1e-14)
        self.assertEqual(model.report['inactive_source_rows'], 1)
        self.assertFalse(result['exact_solver_or_quality_certificate'])
        truncated = SegmentAccumulator(1)
        truncated.add_block([0], [[1., 0, 0]], [[0., 0, 0]], np.eye(3))
        np.testing.assert_array_equal(truncated.finish().solve()['point'], [0.])

    def test_repeated_segment_id_combines_all_source_channels(self):
        accumulator = SegmentAccumulator(1)
        accumulator.add_block([0, 0], [[1., 2, 0], [-1, 0, 3]],
            [[2., 0, 1], [1, 2, 3]], np.eye(6))
        model = accumulator.finish()
        np.testing.assert_array_equal(model.matrix.toarray(), [[15.]])
        np.testing.assert_array_equal(model.linear, [10.])
        np.testing.assert_allclose(model.solve()['point'], [2/3], rtol=0, atol=1e-14)

    def test_compiled_quadratic_matches_full_absolute_objective_and_gradient(self):
        rng = np.random.default_rng(6293)
        blocks = []
        for ids in ([0, 1, 2], [3, 2, 1], [0, 0]):
            q = 3*len(ids)
            matrix = rng.normal(size=(q, q))
            blocks.append(ScreenBlock(ids, rng.uniform(0, 255, (len(ids), 3)),
                rng.normal(size=(len(ids), 3)), matrix.T@matrix+np.eye(q), np.arange(len(ids))))
        model = JointScreenGLS([('a', 0, 0), ('a', 0, 1), ('b', 0, 0), ('b', 0, 1)], blocks)
        baseline, proposal = [], []
        for target in (baseline, proposal):
            alpha = rng.uniform(.4, .9, 4)
            target.extend(np.column_stack((rng.uniform(.1, .8, (4, 3))*alpha[:, None], alpha)))
        baseline, proposal = np.array(baseline), np.array(proposal)
        selected = [0, 2, 3]
        compiled = compile_segments(model, baseline, proposal, selected)
        delta = proposal[selected]-baseline[selected]
        baseline_objective = model.objective_gradient(baseline)[0]
        self.assertAlmostEqual(compiled.constant/baseline_objective, 1., places=14)
        for weights in ([0., 0, 0], [1., 1, 1], [.2, .6, .9]):
            point = baseline.copy()
            point[selected] += np.asarray(weights)[:, None]*delta
            objective, gradient = model.objective_gradient(point)
            reduced, actual_gradient = compiled.objective_gradient(weights)
            self.assertAlmostEqual((compiled.constant+reduced)/objective, 1., places=13)
            expected = np.sum(gradient[selected]*delta, axis=1)
            np.testing.assert_allclose(actual_gradient, expected, rtol=2e-13, atol=1e-8)
        self.assertEqual(compiled.report['scalar_rows'], model.scalar_rows)
        self.assertEqual(compiled.report['selected_variable_keys'], [('a', 0, 0), ('b', 0, 0), ('b', 0, 1)])

    def test_box_solution_at_both_endpoints_and_interior(self):
        accumulator = SegmentAccumulator(3)
        accumulator.add_block([0, 1, 2], [[1., 0, 0]]*3,
            [[-2., 0, 0], [.3, 0, 0], [5., 0, 0]], np.eye(9))
        model = accumulator.finish()
        result = model.solve()
        self.assertEqual(result['status'], 'numerical_gap')
        np.testing.assert_allclose(result['point'], [0., .3, 1.], rtol=0, atol=1e-12)
        repeated = model.solve()
        np.testing.assert_array_equal(result['point'], repeated['point'])
        self.assertEqual(result['reduced_objective'], repeated['reduced_objective'])

    def test_zero_columns_are_unidentifiable_not_spuriously_fitted(self):
        accumulator = SegmentAccumulator(2)
        accumulator.add_block([0], [[1., 0, 0]], [[.4, 0, 0]], np.eye(3))
        result = accumulator.finish().solve(initial=[0., .7])
        np.testing.assert_allclose(result['point'], [.4, .7], rtol=0, atol=1e-12)
        self.assertEqual(result['status'], 'numerical_gap')

    def test_bounded_coordinate_polish_checks_fresh_full_gradient(self):
        accumulator = SegmentAccumulator(3)
        precision = np.kron(np.array([[2., .2, -.1], [.2, 3., .4], [-.1, .4, 1.]]), np.eye(3))
        accumulator.add_block([0, 1, 2], [[1., 0, 0]]*3,
            [[.2, 0, 0], [.3, 0, 0], [.8, 0, 0]], precision)
        model = accumulator.finish()
        result = model.solve(max_iterations=1, gap_tolerance=1e-10)
        self.assertEqual(result['status'], 'numerical_gap')
        self.assertGreater(result['polish_sweeps'], 0)
        self.assertLessEqual(result['polish_sweeps'], 100)
        np.testing.assert_allclose(result['point'], [.2, .3, .8], rtol=0, atol=2e-10)
        _, gradient = model.objective_gradient(result['point'])
        self.assertEqual(result['numerical_gap'], float(gradient@(result['point']-(gradient < 0))))
        unresolved = model.solve(max_iterations=1, maximum_polish_sweeps=0, gap_tolerance=0)
        self.assertEqual(unresolved['status'], 'numerically_unresolved')

    def test_constant_only_blocks_and_empty_selection_are_explicit(self):
        accumulator = SegmentAccumulator(0)
        accumulator.add_block([-1], [[0., 0, 0]], [[1., 2, 3]], np.eye(3))
        model = accumulator.finish()
        self.assertEqual(model.constant, 7.)
        self.assertEqual(model.report['scalar_rows'], 3)
        self.assertEqual(model.solve()['status'], 'no_variables')

    def test_finish_is_independent_of_later_accumulation(self):
        accumulator = SegmentAccumulator(1)
        accumulator.add_block([0], [[1., 0, 0]], [[.4, 0, 0]], np.eye(3))
        first = accumulator.finish()
        accumulator.add_block([0], [[2., 0, 0]], [[2., 0, 0]], np.eye(3))
        np.testing.assert_array_equal(first.matrix.toarray(), [[1.]])
        np.testing.assert_array_equal(first.linear, [.4])
        np.testing.assert_array_equal(accumulator.finish().matrix.toarray(), [[5.]])

    def test_duplicate_sparse_reduction_restores_exact_stored_symmetry(self):
        rng = np.random.default_rng(63219)
        accumulator = SegmentAccumulator(31)
        for index in range(200):
            ids = rng.choice(31, index % 4+1, replace=False)
            delta = rng.normal(size=(len(ids), 3))
            accumulator.add_block(ids, delta, rng.normal(size=delta.shape),
                np.eye(delta.size)+.1*np.ones((delta.size, delta.size)))
        compiled = accumulator.finish()
        self.assertEqual((compiled.matrix-compiled.matrix.T).nnz, 0)
        self.assertTrue(compiled.report['matrix_symmetrized_after_duplicate_accumulation'])

    def test_inactive_nonzero_delta_and_malformed_rows_fail_closed(self):
        for ids, delta, residual, precision in (
                ([-1], [[1., 0, 0]], [[0., 0, 0]], np.eye(3)),
                ([1], [[1., 0, 0]], [[0., 0, 0]], np.eye(3)),
                ([0.], [[1., 0, 0]], [[0., 0, 0]], np.eye(3)),
                ([0], [[1., 0, 0]], [[0., 0, 0]], np.zeros((3, 3))),
                ([0], [[1., 0, 0]], [[0., 0]], np.eye(3))):
            with self.assertRaises(ValueError):
                SegmentAccumulator(1).add_block(ids, delta, residual, precision)
        with self.assertRaises(ValueError):
            SegmentAccumulator(2, maximum_entries=3).add_block([0, 1],
                [[1., 0, 0]]*2, [[0., 0, 0]]*2, np.eye(6))

    def test_nonphysical_endpoints_and_duplicate_selection_rejected(self):
        block = ScreenBlock([0], [[0., 0, 0]], [[0., 0, 0]], np.eye(3), [0])
        model = JointScreenGLS([('a', 0, 0)], [block])
        with self.assertRaises(ValueError):
            compile_segments(model, [[.8, .2, .3, .5]], [[.3, .3, .3, .5]], [0])
        with self.assertRaises(ValueError):
            compile_segments(model, [[.2, .2, .2, .5]], [[.3, .3, .3, .5]], [0, 0])


if __name__ == '__main__':
    unittest.main()
