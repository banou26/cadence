"""Small independent controls for the experimental joint-screen quadratic."""
import unittest

import numpy as np
from scipy.optimize import minimize

from probes.joint_screen_gls import (
    JointScreenGLS, ScreenBlock, ScreenNoiseModel,
    physical_linear_minimizer, project_physical,
)


def dense_design(model):
    rows = []
    for block in model.blocks:
        matrix = np.zeros((block.data.size, np.prod(model.shape)))
        for t, variable in enumerate(block.variable_ids):
            for channel in range(3):
                matrix[3*t+channel, 4*variable+channel] = 255
                matrix[3*t+channel, 4*variable+3] = -block.background[t, channel]
        rows.append(matrix)
    return rows


def fixture_model():
    rng = np.random.default_rng(3159)
    blocks = []
    for index, variables in enumerate(([0, 1, 0], [2, 1], [2])):
        matrix = rng.normal(size=(3*len(variables), 3*len(variables)))
        precision = matrix.T@matrix+np.eye(len(matrix))
        blocks.append(ScreenBlock(variables, rng.uniform(10, 240, (len(variables), 3)),
            rng.normal(size=(len(variables), 3)), precision, np.arange(len(variables))))
    return JointScreenGLS([('first', 0, 0), ('first', 0, 1), ('redraw', 0, 0)], blocks)


class PhysicalProjectionTests(unittest.TestCase):
    def test_coupled_projection_not_component_clip(self):
        value = np.array([1.3, .2, -.1, .4])
        np.testing.assert_allclose(project_physical(value), [.85, .2, 0, .85], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(project_physical([.2, .3, .4, .5]), [.2, .3, .4, .5])
        np.testing.assert_array_equal(project_physical([-1, -2, -3, -4]), np.zeros(4))

    def test_projection_against_independent_constrained_solver(self):
        rng = np.random.default_rng(901)
        values = rng.normal(size=(16, 4))
        projected = project_physical(values)
        matrix = np.array([[-1., 0, 0, 1], [0, -1, 0, 1], [0, 0, -1, 1]])
        for original, point in zip(values, projected):
            solved = minimize(lambda x: .5*np.sum((x-original)**2), np.full(4, .5),
                jac=lambda x: x-original, bounds=[(0, 1)]*4, method='SLSQP',
                constraints={'type': 'ineq', 'fun': lambda x: matrix@x, 'jac': lambda x: matrix},
                options={'ftol': 1e-12, 'maxiter': 100})
            self.assertTrue(solved.success, solved.message)
            np.testing.assert_allclose(point, solved.x, rtol=0, atol=2e-7)
        np.testing.assert_allclose(project_physical(projected), projected, rtol=0, atol=1e-15)

    def test_linear_oracle_enumerates_all_vertices(self):
        rng = np.random.default_rng(32)
        gradients = rng.normal(size=(20, 4))
        vertices = np.array([[0, 0, 0, 0]]+
            [[(bits >> 0) & 1, (bits >> 1) & 1, (bits >> 2) & 1, 1] for bits in range(8)])
        actual = physical_linear_minimizer(gradients)
        np.testing.assert_allclose(np.sum(actual*gradients, axis=1),
            np.min(gradients@vertices.T, axis=1), rtol=0, atol=1e-15)
        np.testing.assert_array_equal(physical_linear_minimizer(np.zeros(4)), np.zeros(4))

    def test_reject_nonreal_nonfinite_or_wrong_shape(self):
        for invalid in ([1, 2, 3], [0, 0, 0, float('inf')], [0, 0, 0, 1j], [True]*4):
            for helper in (project_physical, physical_linear_minimizer):
                with self.assertRaises(ValueError):
                    helper(invalid)


class StructuredOperatorTests(unittest.TestCase):
    def test_dense_apply_adjoint_normal_objective_gradient(self):
        model = fixture_model()
        matrices = dense_design(model)
        rng = np.random.default_rng(573)
        point = rng.normal(size=model.shape)
        rows = tuple(rng.normal(size=block.data.shape) for block in model.blocks)
        for actual, matrix in zip(model.apply(point), matrices):
            np.testing.assert_allclose(actual.ravel(), matrix@point.ravel(), atol=1e-12, rtol=1e-14)
        expected_adjoint = sum(matrix.T@row.ravel() for matrix, row in zip(matrices, rows))
        np.testing.assert_allclose(model.adjoint(rows).ravel(), expected_adjoint, rtol=1e-14, atol=1e-12)
        lhs = sum(np.sum(row*pred) for row, pred in zip(rows, model.apply(point)))
        self.assertAlmostEqual(lhs, np.sum(point*model.adjoint(rows)), places=10)
        normal = sum(matrix.T@block.precision@matrix for matrix, block in zip(matrices, model.blocks))
        np.testing.assert_allclose(model.normal(point).ravel(), normal@point.ravel(), rtol=1e-14, atol=1e-8)
        objective, gradient = model.objective_gradient(point)
        residuals = [matrix@point.ravel()-block.data.ravel() for matrix, block in zip(matrices, model.blocks)]
        expected = .5*sum(row@block.precision@row for row, block in zip(residuals, model.blocks))
        self.assertAlmostEqual(objective/expected, 1., places=14)
        expected_gradient = sum(matrix.T@block.precision@row
            for matrix, block, row in zip(matrices, model.blocks, residuals))
        np.testing.assert_allclose(gradient.ravel(), expected_gradient, rtol=1e-14, atol=1e-8)

    def test_permutation_preserves_quadratic(self):
        model = fixture_model()
        block = model.blocks[0]
        order = np.array([2, 0, 1])
        rgb = (3*order[:, None]+np.arange(3)).ravel()
        permuted = ScreenBlock(block.variable_ids[order], block.background[order], block.data[order],
            block.precision[np.ix_(rgb, rgb)], block.source_ids[order])
        other = JointScreenGLS(model.variable_keys, [permuted, *model.blocks[1:]])
        point = np.array([[.2, .3, .4, .5], [.4, .5, .5, .8], [.3, .7, .1, .9]])
        objective, gradient = model.objective_gradient(point)
        new_objective, new_gradient = other.objective_gradient(point)
        self.assertAlmostEqual(objective/new_objective, 1., places=14)
        np.testing.assert_allclose(gradient, new_gradient, rtol=1e-14, atol=1e-8)

    def test_constant_background_has_alpha_null_direction(self):
        block = ScreenBlock([0, 0], np.full((2, 3), 100.), np.full((2, 3), 50.),
            np.eye(6), [2, 7])
        model = JointScreenGLS([('art', 0, 0)], [block])
        direction = np.array([[100/255, 100/255, 100/255, 1.]])
        np.testing.assert_allclose(model.normal(direction), 0, rtol=0, atol=1e-10)
        low = np.array([[100/255, 100/255, 100/255, .5]])
        high = np.array([[150/255, 150/255, 150/255, 1.]])
        self.assertEqual(model.objective_gradient(low)[0], 0.)
        self.assertEqual(model.objective_gradient(high)[0], 0.)

    def test_inputs_are_immutable_copies_and_malformed_rows_fail(self):
        precision = np.eye(3)
        block = ScreenBlock([0], [[10, 20, 30]], [[4, 5, 6]], precision, [5])
        precision[:] = 0
        np.testing.assert_array_equal(block.precision, np.eye(3))
        with self.assertRaises(ValueError):
            block.data.setflags(write=True)
        for ids, bg, data, weight, sources in (
                ([0, 0], np.zeros((2, 3)), np.zeros((2, 3)), np.eye(6), [1, 1]),
                ([-1], np.zeros((1, 3)), np.zeros((1, 3)), np.eye(3), [1]),
                ([0], np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((3, 3)), [1]),
                ([0.], np.zeros((1, 3)), np.zeros((1, 3)), np.eye(3), [1])):
            with self.assertRaises(ValueError):
                ScreenBlock(ids, bg, data, weight, sources)

    def test_components_keep_whole_rows_and_independent_redraw_variables(self):
        first = ScreenBlock([0, 2], np.ones((2, 3)), np.ones((2, 3)), np.eye(6), [0, 1])
        second = ScreenBlock([1], np.ones((1, 3)), np.ones((1, 3)), np.eye(3), [0])
        keys = [('a', 0, 0), ('a', 0, 1), ('b', 0, 0), ('unused', 0, 0)]
        model = JointScreenGLS(keys, [first, second])
        components = model.connected_components()
        self.assertEqual(components, (
            dict(variable_ids=(0, 2), block_ids=(0,)),
            dict(variable_ids=(1,), block_ids=(1,)),
            dict(variable_ids=(3,), block_ids=())))
        point = np.array([[.2, .1, .3, .4], [.3, .2, .1, .5], [.2, .2, .2, .6], [.8, .7, .6, .9]])
        parts = []
        for index in (0, 1):
            component = model.component_model(index)
            parts.append(component.objective_gradient(point[list(components[index]['variable_ids'])])[0])
        self.assertAlmostEqual(sum(parts), model.objective_gradient(point)[0], places=12)
        self.assertEqual(sum(model.component_model(index).scalar_rows for index in (0, 1)), model.scalar_rows)
        with self.assertRaises(ValueError):
            model.component_model(2)


class SourceFacadeTests(unittest.TestCase):
    def source_args(self):
        temporal = np.array([[1., .8, .6, .1], [.8, 1., .5, .1],
            [.6, .5, 1., .1], [.1, .1, .1, 1.]])
        return dict(variable_keys=[('first', 0, 0), ('second', 0, 0)],
            source_ids=[0, 2, 6, 8], drawing_ids=['first', 'second', 'first', 'first'],
            screen_xy=[[11, 9]],
            variable_ids=np.array([[0, 1, -1, -1]]),
            original=np.array([[[101., 111, 121], [91, 101, 111], [105, 106, 107], [230, 231, 232]]]),
            background=np.full((1, 4, 3), 100.),
            visible=np.array([[True, True, True, False]]),
            known_null=np.array([[False, False, True, False]]),
            noise=ScreenNoiseModel(np.zeros(12), np.kron(temporal, np.eye(3))))

    def test_exact_null_schur_and_missing_marginalization(self):
        args = self.source_args()
        model = JointScreenGLS.from_sources(**args)
        self.assertEqual(model.scalar_rows, 6)
        self.assertEqual(model.blocks[0].source_ids.tolist(), [0, 2])
        covariance = np.array([[.64, .5], [.5, .75]])
        expected = np.linalg.inv(np.kron(covariance, np.eye(3)))
        np.testing.assert_allclose(model.blocks[0].precision, expected, rtol=0, atol=5e-15)
        expected_mean = np.array([[3, 3.6, 4.2], [2.5, 3, 3.5]])
        np.testing.assert_allclose(model.source_report['blocks'][0]['conditional_mean'], expected_mean,
            rtol=0, atol=1e-15)
        np.testing.assert_allclose(model.blocks[0].data,
            args['original'][0, :2]-100-expected_mean, rtol=0, atol=2e-15)
        self.assertEqual(model.source_report['unavailable_rows'], 1)

    def test_covered_values_never_change_nuisance_and_missing_ignored(self):
        args = self.source_args()
        original = JointScreenGLS.from_sources(**args)
        args['original'][0, :2] += 40
        args['original'][0, 3] = 0
        changed = JointScreenGLS.from_sources(**args)
        self.assertEqual(original.source_report, changed.source_report)
        np.testing.assert_array_equal(original.blocks[0].precision, changed.blocks[0].precision)
        np.testing.assert_allclose(changed.blocks[0].data-original.blocks[0].data, 40, rtol=0, atol=1e-14)

    def test_same_coordinates_different_redraws_remain_distinct(self):
        args = self.source_args()
        model = JointScreenGLS.from_sources(**args)
        np.testing.assert_array_equal(model.blocks[0].variable_ids, [0, 1])
        self.assertEqual(model.shape, (2, 4))
        args['variable_ids'][0, 1] = 0
        with self.assertRaises(ValueError):
            JointScreenGLS.from_sources(**args)

    def test_no_null_uses_unconditional_absolute_rows(self):
        args = self.source_args()
        args['visible'][0, 2] = False
        args['known_null'][0, 2] = False
        model = JointScreenGLS.from_sources(**args)
        precision = np.linalg.inv(args['noise'].covariance[:6, :6])
        np.testing.assert_allclose(model.blocks[0].precision, precision, atol=2e-14, rtol=0)
        np.testing.assert_array_equal(model.blocks[0].data, args['original'][0, :2]-100)

    def test_source_identity_masks_and_missing_canonical_rows_fail_closed(self):
        for change in ('covered_missing', 'null_covered', 'null_invisible', 'integer_mask', 'duplicate_source'):
            args = self.source_args()
            if change == 'covered_missing':
                args['variable_ids'][0, 0] = -1
            elif change == 'null_covered':
                args['known_null'][0, 0] = True
            elif change == 'null_invisible':
                args['known_null'][0, 3] = True
            elif change == 'integer_mask':
                args['visible'] = args['visible'].astype(int)
            else:
                args['source_ids'] = [0, 0, 6, 8]
            with self.subTest(change=change), self.assertRaises(ValueError):
                JointScreenGLS.from_sources(**args)

    def test_noise_model_requires_one_coherent_spd_covariance(self):
        readonly_infinite = np.frombuffer(np.diag([np.inf]*3).tobytes(), dtype=np.float64).reshape(3, 3)
        for covariance in (readonly_infinite, np.zeros((3, 3)), np.array([[1, .2, 0], [.1, 1, 0], [0, 0, 1]]),
                           np.diag([1, -1, 1]), np.eye(3, dtype=complex)):
            with self.assertRaises(ValueError):
                ScreenNoiseModel(np.zeros(3), covariance)
        noise = ScreenNoiseModel(np.zeros(6), np.eye(6))
        one = noise.pattern([0], [1])
        two = noise.pattern([0], [1])
        self.assertIs(one, two)
        self.assertEqual(noise.cached_pattern_count, 1)
        for name in ('mean', 'covariance', 'source_count'):
            with self.assertRaises(AttributeError):
                setattr(noise, name, 0)
        with self.assertRaises(TypeError):
            one['gain'] = 0
        with self.assertRaises(ValueError):
            one['observed'].setflags(write=True)

    def test_conditional_precision_is_shared_without_mutable_aliases(self):
        args = self.source_args()
        for name in ('original', 'background', 'visible', 'known_null', 'variable_ids'):
            args[name] = np.repeat(args[name], 3, axis=0)
        args['screen_xy'] = [[11, 9], [12, 9], [13, 9]]
        model = JointScreenGLS.from_sources(**args)
        self.assertIs(model.blocks[0].precision, model.blocks[1].precision)
        self.assertEqual(model.storage_report()['distinct_precision_buffers'], 1)
        self.assertEqual(model.storage_report()['precision_bytes'], 6*6*8)

    def test_repeated_screen_location_rejected(self):
        args = self.source_args()
        for name in ('original', 'background', 'visible', 'known_null', 'variable_ids'):
            args[name] = np.repeat(args[name], 2, axis=0)
        args['screen_xy'] = [[11, 9], [11, 9]]
        with self.assertRaises(ValueError):
            JointScreenGLS.from_sources(**args)


class SolverTests(unittest.TestCase):
    def test_physical_fractional_solution_with_informative_absolute_views(self):
        background = np.array([[0., 40., 70.], [200., 160., 220.]])
        truth = np.array([[.2, .3, .25, .5]])
        data = 255*truth[0, :3]-truth[0, 3]*background
        model = JointScreenGLS([('art', 0, 0)],
            [ScreenBlock([0, 0], background, data, np.eye(6), [0, 4])])
        result = model.solve(np.zeros((1, 4)), max_iterations=3000, gap_tolerance=1e-6)
        self.assertEqual(result['status'], 'numerical_gap')
        np.testing.assert_allclose(result['point'], truth, rtol=0, atol=1e-8)
        self.assertTrue(np.all(np.diff(result['objective_history']) <= 0))
        repeated = model.solve(np.zeros((1, 4)), max_iterations=3000, gap_tolerance=1e-6)
        np.testing.assert_array_equal(result['point'], repeated['point'])
        self.assertEqual(result['objective_history'], repeated['objective_history'])
        self.assertFalse(result['exact_solver_or_noise_certificate'])

    def test_bounded_limit_and_physical_outputs(self):
        model = fixture_model()
        result = model.solve(np.ones(model.shape), max_iterations=2, gap_tolerance=0)
        self.assertEqual(result['status'], 'iteration_limit')
        self.assertEqual(result['iterations'], 2)
        point = result['point']
        self.assertTrue(np.all((point >= 0) & (point <= 1)))
        self.assertTrue(np.all(point[:, :3] <= point[:, 3, None]))
        self.assertTrue(np.all(np.diff(result['objective_history']) <= 0))


if __name__ == '__main__':
    unittest.main()
