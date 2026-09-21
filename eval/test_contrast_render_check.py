"""Independent rendered-interval algebra controls, not a native quality gate."""
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from probes.contrast_render_check import check_rendered_change, check_rendered_intervals


def _bgr(value):
    return np.full(3, value, np.float64)


def _scalar_render(source, difference):
    # Independent scalar operation order, with IEEE addition preceding clipping.
    return float(np.float32(max(0., min(255., float(source)+float(difference)))))


def _exact_not_worse(old, new, truth):
    old, new, truth = map(Fraction.from_float, (old, new, truth))
    return abs(new-truth) <= abs(old-truth)


class ContrastRenderCheckTests(unittest.TestCase):
    def test_clipping_counterexample_rejects_unclipped_improvement(self):
        result = check_rendered_change(*map(_bgr, (200., 100., 30., 60., 60.)))
        np.testing.assert_array_equal(result.old, _bgr(255.))
        np.testing.assert_array_equal(result.new, _bgr(230.))
        np.testing.assert_array_equal(result.true_lower, result.old)
        np.testing.assert_array_equal(result.true_upper, result.old)
        self.assertFalse(result.accepted.item())
        self.assertTrue(result.changed.item())
        self.assertLess(abs(30.-60.), abs(100.-60.))

    def test_helpful_harmful_and_mixed_possible_truths(self):
        cases = ((100., 120., 115., 130., True),
                 (100., 120., 0., 110., False),
                 (100., 120., 109., 130., False),
                 (120., 100., 90., 110., True),
                 (120., 100., 110., 130., False),
                 (120., 100., 90., 111., False))
        for old, new, lower, upper, accepted in cases:
            with self.subTest(old=old, new=new, interval=(lower, upper)):
                result = check_rendered_change(*map(_bgr, (0., old, new, lower, upper)))
                self.assertEqual(result.accepted.item(), accepted)
                self.assertTrue(result.changed.item())

    def test_exact_midpoint_tie_is_nonworsening_in_both_directions(self):
        for old, new in ((100., 120.), (120., 100.)):
            result = check_rendered_change(*map(_bgr, (0., old, new, 110., 110.)))
            self.assertTrue(result.accepted.item())
            self.assertTrue(result.per_component_nonworsening.all())

    def test_float64_midpoint_rounding_does_not_hide_subnormal_harm(self):
        tiny = float(np.nextafter(np.float32(0.), np.float32(1.)))
        self.assertEqual((tiny+2.)/2, 1.)
        self.assertFalse(_exact_not_worse(tiny, 2., 1.))
        result = check_rendered_change(*map(_bgr, (0., tiny, 2., 1., 1.)))
        self.assertFalse(result.accepted.item())
        reverse = check_rendered_change(*map(_bgr, (0., 2., tiny, 1., 1.)))
        self.assertTrue(reverse.accepted.item())

    def test_float32_ties_and_float64_addition_happen_in_declared_order(self):
        half_ulp = 2.**-24
        for difference in (half_ulp, np.nextafter(half_ulp, np.inf)):
            result = check_rendered_change(*map(_bgr, (1., 0., difference, 0., 0.)))
            self.assertEqual(result.new[0], 1.)
            self.assertTrue(result.accepted.item())
            self.assertFalse(result.changed.item())
        difference = half_ulp+2.**-52
        result = check_rendered_change(*map(_bgr, (1., 0., difference, half_ulp, half_ulp)))
        self.assertEqual(result.new[0], np.nextafter(np.float32(1.), np.float32(2.)))
        self.assertEqual(result.true_lower[0], 1.)
        self.assertFalse(result.accepted.item())
        exact = check_rendered_change(*map(_bgr, (1., 0., difference, difference, difference)))
        self.assertTrue(exact.accepted.item())

    def test_unchanged_render_is_allowed_even_when_differences_change(self):
        cases = ((255., 1., 100.), (0., -1., -100.), (128., 1., 1.))
        for source, old, new in cases:
            result = check_rendered_change(*map(_bgr, (source, old, new, -1e300, 1e300)))
            self.assertTrue(result.accepted.item())
            self.assertFalse(result.changed.item())

    def test_finite_extremes_saturate_and_keep_endpoint_monotonicity(self):
        limit = np.finfo(np.float64).max
        for source, difference, expected in ((limit, limit, 255.), (-limit, -limit, 0.)):
            with np.errstate(all='raise'):
                result = check_rendered_change(*map(_bgr, (source, difference, difference, -limit, limit)))
            np.testing.assert_array_equal(result.old, _bgr(expected))
            np.testing.assert_array_equal(result.new, _bgr(expected))
            self.assertTrue((result.true_lower <= result.true_upper).all())
            self.assertTrue(result.accepted.item())
            self.assertFalse(result.changed.item())

    def test_partial_channel_failure_rejects_whole_triplet(self):
        result = check_rendered_change(_bgr(0.), _bgr(100.), np.array([120., 80., 100.]),
            np.array([115., 115., 0.]), np.array([125., 125., 255.]))
        np.testing.assert_array_equal(result.per_component_nonworsening, [True, False, True])
        self.assertFalse(result.accepted.item())
        self.assertTrue(result.changed.item())
        batch = check_rendered_change(np.zeros((2, 3)), np.full((2, 3), 100.),
            np.array([[120., 80., 100.], [120., 120., 120.]]),
            np.full((2, 3), 115.), np.full((2, 3), 125.))
        np.testing.assert_array_equal(batch.accepted, [False, True])
        self.assertEqual(batch.changed.shape, (2,))

    def test_exhaustive_small_scalar_reference_uses_absolute_errors(self):
        levels = (-12., -2., 0., 2., 12.)
        rows, expected = [], []
        for source, old, new, lower, upper in product((-4., 0., 3., 250., 260.), levels,
                                                     levels, levels, levels):
            if lower > upper:
                continue
            old_render, new_render = _scalar_render(source, old), _scalar_render(source, new)
            truths = np.arange(lower, upper+.25, .5)
            expected.append(all(_exact_not_worse(old_render, new_render, _scalar_render(source, value))
                                for value in truths))
            rows.append((source, old, new, lower, upper))
        values = np.asarray(rows, np.float64)
        result = check_rendered_change(*(np.repeat(values[:, i, None], 3, axis=1) for i in range(5)))
        self.assertEqual(len(rows), 1875)
        np.testing.assert_array_equal(result.accepted, expected)
        np.testing.assert_array_equal(result.per_component_nonworsening,
            np.repeat(np.asarray(expected)[:, None], 3, axis=1))

    def test_exhaustive_dyadic_extremes_match_exact_fraction_endpoint_checks(self):
        tiny = float(np.nextafter(np.float32(0.), np.float32(1.)))
        levels = (0., tiny, 2.**-100, 2.**-50, .5, 1., 2., 128., 255.)
        rows, expected = [], []
        for old, new, lower, upper in product(levels, repeat=4):
            if lower > upper:
                continue
            rows.append((old, new, lower, upper))
            expected.append(_exact_not_worse(old, new, lower) and _exact_not_worse(old, new, upper))
        values = np.asarray(rows)
        result = check_rendered_change(np.zeros((len(rows), 3)),
            *(np.repeat(values[:, i, None], 3, axis=1) for i in range(4)))
        np.testing.assert_array_equal(result.accepted, expected)

    def test_result_is_readonly_and_does_not_alias_or_modify_inputs(self):
        values = [np.full((2, 3), value) for value in (0., 100., 120., 115., 125.)]
        before = [value.copy() for value in values]
        result = check_rendered_change(*values)
        for actual, previous in zip(values, before):
            np.testing.assert_array_equal(actual, previous)
        for name in result.__dataclass_fields__:
            value = getattr(result, name)
            self.assertFalse(value.flags.writeable)
            self.assertTrue(all(not np.shares_memory(value, item) for item in values))
        self.assertEqual(result.old.dtype, np.float32)
        self.assertEqual(result.true_lower.dtype, np.float32)
        self.assertEqual(result.accepted.dtype, np.bool_)
        with self.assertRaises(ValueError):
            result.new[0, 0] = 0.
        with self.assertRaises(FrozenInstanceError):
            result.accepted = np.zeros(2, bool)

    def test_empty_batch_has_stable_shapes(self):
        result = check_rendered_change(*(np.empty((0, 3), np.float64) for _ in range(5)))
        self.assertEqual(result.old.shape, (0, 3))
        self.assertEqual(result.per_component_nonworsening.shape, (0, 3))
        self.assertEqual(result.accepted.shape, (0,))
        self.assertEqual(result.changed.shape, (0,))

    def test_native_association_differs_and_requires_actual_rendered_values(self):
        from probes.audit_regression import restore_frame
        source = np.full(3, 128., np.float32)
        donor = source.copy()
        query = np.full(3, 2.**-100, np.float32)
        original_order = restore_frame(query, donor, source)
        proposed = restore_frame(np.zeros(3, np.float32), donor, source)
        np.testing.assert_array_equal(original_order, query)
        old_difference = query.astype(np.float64)-donor.astype(np.float64)
        new_difference = -donor.astype(np.float64)
        reassociated = check_rendered_change(source.astype(np.float64), old_difference,
            new_difference, old_difference, old_difference)
        np.testing.assert_array_equal(reassociated.old, np.zeros(3))
        self.assertTrue(reassociated.accepted.item())
        self.assertFalse(reassociated.changed.item())
        actual = check_rendered_intervals(original_order, proposed, original_order, original_order)
        self.assertFalse(actual.accepted.item())
        self.assertTrue(actual.changed.item())

    def test_direct_rendered_check_is_exact_readonly_and_does_not_clip_inputs(self):
        values = [np.full((2, 3), value, np.float32) for value in (100., 120., 115., 125.)]
        result = check_rendered_intervals(*values)
        self.assertTrue(result.accepted.all())
        self.assertTrue(result.changed.all())
        for name in result.__dataclass_fields__:
            value = getattr(result, name)
            self.assertFalse(value.flags.writeable)
            self.assertTrue(all(not np.shares_memory(value, item) for item in values))
        for invalid in (np.full((2, 3), -1., np.float32), np.full((2, 3), 256., np.float32),
                        np.full((2, 3), np.nan, np.float32), np.zeros((2, 3), np.float64),
                        np.zeros((3,), np.float32)):
            for index in range(4):
                with self.subTest(invalid=repr(invalid), index=index):
                    changed = values.copy()
                    changed[index] = invalid
                    with self.assertRaises(ValueError):
                        check_rendered_intervals(*changed)
        with self.assertRaises(ValueError):
            check_rendered_intervals(values[0], values[1], values[3], values[2])

    def test_invalid_shapes_dtypes_nonfinite_and_inverted_intervals_raise(self):
        valid = [_bgr(value) for value in (0., 100., 120., 115., 125.)]
        for invalid in (np.array(0.), np.zeros(2), np.zeros((1, 3)), np.zeros((1, 1, 3)),
                        np.zeros(3, np.float32), np.zeros(3, np.int64), np.zeros(3, bool),
                        np.zeros(3, complex), np.array(['0', '0', '0']), None,
                        np.array([np.nan, 0., 0.]), np.array([np.inf, 0., 0.]),
                        np.array([-np.inf, 0., 0.])):
            for index in range(5):
                with self.subTest(invalid=repr(invalid), position=index):
                    values = valid.copy()
                    values[index] = invalid
                    with self.assertRaises(ValueError):
                        check_rendered_change(*values)
        for lower, upper in ((126., 125.), (1000., 999.)):
            with self.assertRaises(ValueError):
                check_rendered_change(*valid[:3], _bgr(lower), _bgr(upper))


if __name__ == '__main__':
    unittest.main()
