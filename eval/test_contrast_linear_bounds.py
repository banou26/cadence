"""Exact small-program controls for conditional linear support certificates."""
from fractions import Fraction
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes.contrast_linear_bounds import BoundedPolytope, outward_float


def rational(value):
    return Fraction.from_float(float(value))


def solved(marginals, point, value=0.):
    return SimpleNamespace(status=0, success=True, message='synthetic numerical success',
        ineqlin=SimpleNamespace(marginals=np.asarray(marginals)), x=np.asarray(point), fun=value)


class ContrastLinearBoundsTests(unittest.TestCase):
    def assert_encloses(self, result, minimum, maximum):
        self.assertEqual(result['status'], 'bounded')
        self.assertIs(result['numerically_feasible'], True)
        self.assertIs(result['verified_nonempty'], False)
        for low, high, wanted_low, wanted_high in zip(result['lower'], result['upper'], minimum, maximum):
            self.assertLessEqual(rational(low), wanted_low)
            self.assertGreaterEqual(rational(high), wanted_high)

    def test_exact_triangle_vertex_bounds(self):
        shape = BoundedPolytope([[1., 1.]], [1.], [0., 0.], [1., 1.])
        result = shape.bounds([[1., -2.], [3., 4.]], offsets=[0., .125])
        self.assert_encloses(result, [Fraction(-2), Fraction(1, 8)], [Fraction(1), Fraction(33, 8)])
        np.testing.assert_array_equal(result['lower'], [-2., .125])
        np.testing.assert_array_equal(result['upper'], [1., 4.125])
        for witness in ([0., 0.], [1., 0.], [0., 1.]):
            self.assertTrue(shape.contains(witness))
        self.assertFalse(shape.contains([1., 1.]))

    def test_joint_constraint_is_not_independent_coordinate_bounds(self):
        plane = BoundedPolytope([[1., -1.], [-1., 1.]], [0., 0.], [-1., -1.], [1., 1.])
        result = plane.bounds([[1., -1.]])
        np.testing.assert_array_equal(result['lower'], [0.])
        np.testing.assert_array_equal(result['upper'], [0.])
        self.assertTrue(plane.contains([.25, .25]))
        self.assertFalse(plane.contains([.25, np.nextafter(.25, 1.)]))

    def test_non_dyadic_vertex_with_float_as_rational_rhs(self):
        rhs = np.nextafter(1., 2.)
        shape = BoundedPolytope([[3., 5.]], [rhs], [0., 0.], [1., 1.])
        result = shape.bounds([[2., 1.]])
        self.assert_encloses(result, [Fraction()], [2*rational(rhs)/3])
        self.assertLess(result['upper'][0]-float(2*rational(rhs)/3), 1e-14)

    def test_degenerate_box_and_equality_plane(self):
        shape = BoundedPolytope([[1., 0.], [-1., 0.]], [.25, -.25], [-1., 2.], [1., 2.])
        result = shape.bounds([[3., -2.], [0., 0.]], [1., -.125])
        expected = [-2.25, -.125]
        np.testing.assert_array_equal(result['lower'], expected)
        np.testing.assert_array_equal(result['upper'], expected)
        self.assertTrue(shape.contains([.25, 2.]))

    def test_random_dyadic_boxes_against_exact_vertices(self):
        rng = np.random.default_rng(8174)
        for _ in range(12):
            low = rng.integers(-20, 0, 3)/8.
            high = low+rng.integers(0, 20, 3)/8.
            objectives = rng.integers(-10, 10, (3, 3))/16.
            offsets = rng.integers(-10, 10, 3)/16.
            shape = BoundedPolytope(np.empty((0, 3)), [], low, high)
            result = shape.bounds(objectives, offsets)
            minimum, maximum = [], []
            vertices = list(product(*zip(low, high)))
            for objective, offset in zip(objectives, offsets):
                values = [sum((rational(c)*rational(x) for c, x in zip(objective, point)), rational(offset))
                    for point in vertices]
                minimum.append(min(values)); maximum.append(max(values))
            self.assert_encloses(result, minimum, maximum)
            self.assertTrue(all(shape.contains(point) for point in vertices))

    def test_outward_rounding_rational_subnormal_and_overflow(self):
        values = [Fraction(1, 10), -Fraction(1, 10), Fraction(1, 2**1075),
            -Fraction(1, 2**1075), Fraction(1, 2**1074), Fraction(), Fraction(2**1024), -Fraction(2**1024)]
        for value in values:
            low, high = outward_float(value, 'lower'), outward_float(value, 'upper')
            self.assertTrue(np.isneginf(low) or rational(low) <= value)
            self.assertTrue(np.isposinf(high) or rational(high) >= value)
            if np.isfinite(low) and rational(low) != value:
                with np.errstate(over='ignore', under='ignore'):
                    after = np.nextafter(low, np.inf)
                self.assertTrue(np.isposinf(after) or rational(after) > value)
            if np.isfinite(high) and rational(high) != value:
                with np.errstate(over='ignore', under='ignore'):
                    before = np.nextafter(high, -np.inf)
                self.assertTrue(np.isneginf(before) or rational(before) < value)
        with self.assertRaises(ValueError):
            outward_float(.1)
        with self.assertRaises(ValueError):
            outward_float(Fraction(1, 10), 'nearest')

    def test_exact_float_constraints_do_not_inherit_numpy_sum_rounding(self):
        shape = BoundedPolytope([[1., 1.]], [.3], [0., 0.], [1., 1.])
        self.assertFalse(shape.contains([.1, .2]))
        self.assertTrue(shape.contains([.1, np.nextafter(.2, 0.)]))

    def test_bad_dual_candidate_still_has_exact_box_support_proof(self):
        shape = BoundedPolytope([[1., 1.]], [1.], [0., 0.], [1., 1.])
        for marginals in ([2.], [-.123456789], [-1e4]):
            with patch('probes.contrast_linear_bounds.linprog', return_value=solved(marginals, [0., 0.])):
                result = shape.bounds([[.1, -.3]], [.2])
            minimum = rational(.2)-rational(.3)
            maximum = rational(.2)+rational(.1)
            self.assert_encloses(result, [minimum], [maximum])
            self.assertEqual(result['certificates'][0]['negative_candidate_weights_clipped'], int(marginals[0] > 0))

    def test_solver_success_does_not_prove_nonempty(self):
        shape = BoundedPolytope([[1.], [-1.]], [0., -1.], [0.], [1.])
        with patch('probes.contrast_linear_bounds.linprog', return_value=solved([0., 0.], [.5])):
            result = shape.bounds([[1.]])
        self.assertEqual(result['status'], 'bounded')
        self.assertTrue(result['numerically_feasible'])
        self.assertFalse(result['verified_nonempty'])
        self.assertFalse(shape.contains([.5]))

    def test_infeasible_and_failed_solve_have_no_interval(self):
        shape = BoundedPolytope([[1.], [-1.]], [0., -1.], [0.], [1.])
        result = shape.bounds([[1.]])
        self.assertEqual(result['status'], 'solver_failure')
        self.assertFalse(result['numerically_feasible'])
        self.assertIsNone(result['lower']); self.assertIsNone(result['upper'])
        with patch('probes.contrast_linear_bounds.linprog', side_effect=RuntimeError('test failure')):
            failed = shape.bounds([[1.]])
        self.assertIsNone(failed['numerically_feasible'])
        self.assertEqual(failed['certificates'], [])
        self.assertIsNone(failed['lower']); self.assertIsNone(failed['upper'])

    def test_late_solver_failure_discards_partial_interval(self):
        shape = BoundedPolytope([[1.]], [1.], [0.], [1.])
        failure = SimpleNamespace(status=3, success=False, message='numerically reported unbounded')
        with patch('probes.contrast_linear_bounds.linprog', side_effect=[solved([0.], [0.]), failure]):
            result = shape.bounds([[1.]])
        self.assertIsNone(result['lower']); self.assertIsNone(result['upper'])
        self.assertIsNone(result['numerically_feasible'])
        self.assertEqual(result['certificates'], [])
        self.assertEqual(len(result['solves']), 2)

    def test_contradictory_exact_certificates_fail_closed(self):
        shape = BoundedPolytope([[1.], [-1.]], [0., -1.], [0.], [1.])
        candidates = [solved([0., -1.], [.5]), solved([-1., 0.], [.5])]
        with patch('probes.contrast_linear_bounds.linprog', side_effect=candidates):
            result = shape.bounds([[1.]])
        self.assertEqual(result['status'], 'solver_failure')
        self.assertIs(result['numerically_feasible'], True)
        self.assertIn('contradictory exact', result['failure'])
        self.assertIsNone(result['lower']); self.assertIsNone(result['upper'])

    def test_nonfinite_or_wrong_solver_outputs_fail_closed(self):
        shape = BoundedPolytope([[1.]], [1.], [0.], [1.])
        candidates = [solved([np.nan], [0.]), solved([], [0.]), solved([0.], [np.inf]),
            solved([0.], [0., 0.]), solved([0.], [0.], np.inf), SimpleNamespace()]
        for candidate in candidates:
            with self.subTest(candidate=candidate), patch('probes.contrast_linear_bounds.linprog', return_value=candidate):
                result = shape.bounds([[1.]])
                self.assertEqual(result['status'], 'solver_failure')
                self.assertIsNone(result['lower']); self.assertIsNone(result['upper'])

    def test_constructor_and_query_invalid_inputs(self):
        values = dict(matrix=[[1.]], rhs=[1.], lower=[0.], upper=[1.])
        changes = [dict(matrix=[1.]), dict(matrix=[[np.nan]]), dict(matrix=[[1j]]),
            dict(rhs=[np.inf]), dict(rhs=[]), dict(lower=[2.]), dict(upper=[]),
            dict(lower=[False]), dict(matrix=np.empty((0, 0)), rhs=[], lower=[], upper=[])]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                BoundedPolytope(**dict(values, **change))
        shape = BoundedPolytope(**values)
        for objectives, offsets in (([1.], None), ([], None), ([[np.inf]], None),
            ([[1., 2.]], None), ([[1.]], [np.nan]), ([[1.]], []), ([[True]], None)):
            with self.subTest(objectives=objectives, offsets=offsets), self.assertRaises(ValueError):
                shape.bounds(objectives, offsets)
        for point in ([1., 2.], [np.nan], [1j]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                shape.contains(point)

    def test_constructor_copies_and_freezes_coefficients(self):
        matrix, rhs = np.array([[1.]]), np.array([1.])
        shape = BoundedPolytope(matrix, rhs, [0.], [1.])
        matrix[0, 0], rhs[0] = 2., 0.
        self.assertTrue(shape.contains([1.]))
        for value in (shape.matrix, shape.rhs, shape.lower, shape.upper):
            with self.assertRaises(ValueError):
                value.setflags(write=True)


if __name__ == '__main__':
    unittest.main()
