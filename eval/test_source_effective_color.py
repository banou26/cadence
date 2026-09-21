from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes.contrast_linear_bounds import BoundedPolytope
from probes.source_effective_color import SourceEffectiveColor, color_transform, contains_exact, ideal_errors


def exact(value):
    return Fraction.from_float(float(value))


def family(background, image, depth=128, **options):
    args = dict(clean_confirmed=True, clean_provenance='independent clean synthetic source', paint_depth=depth,
        paint_recurrence_confirmed=True, paint_provenance='bounded synthetic independent paint history')
    args.update(options)
    return SourceEffectiveColor(np.asarray(background, np.float32), np.asarray(image, np.float32), **args)


def history(coverages, colors, backgrounds):
    p, a = np.zeros(3, np.float32), np.float32(0)
    ideal_p, ideal_a = [Fraction()]*3, Fraction()
    for coverage, color in zip(np.asarray(coverages, np.float32), np.asarray(colors, np.float32)):
        retained = np.float32(1)-coverage
        p = np.float32(np.float32(coverage*color)+np.float32(retained*p))
        a = np.float32(coverage+np.float32(retained*a))
        weight = exact(coverage)
        ideal_p = [weight*exact(c)+(1-weight)*old for c, old in zip(color, ideal_p)]
        ideal_a = weight+(1-weight)*ideal_a
    images = np.clip(np.float32(p+np.float32((np.float32(1)-a)*backgrounds)), 0, 255)
    return images, tuple(ideal_p)+(1-ideal_a,), p, a


class SourceEffectiveColorTests(unittest.TestCase):
    def test_exact_budget_depth_and_provenance_refusals(self):
        self.assertEqual(ideal_errors(128), (Fraction(5, 1024), Fraction(385, 2**25)))
        self.assertLess(ideal_errors(4096)[0], 1)
        for depth in (0, -1, 4097, True, np.int64(128), 1., None):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                ideal_errors(depth)
        for options in (dict(clean_confirmed=False), dict(clean_confirmed=np.bool_(True)),
                dict(clean_provenance=''), dict(paint_recurrence_confirmed=False), dict(paint_provenance=None)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                family([[0]*3], [[50]*3], **options)

    def test_source_arrays_are_strict_immutable_private_copies(self):
        background, image = np.array([[-0., 0., 0.]], np.float32), np.full((1, 3), 50, np.float32)
        result = SourceEffectiveColor(background, image, True, 'clean', 128, True, 'history')
        background[:] = 100; image[:] = 1
        self.assertEqual(result.background[0, 0].view(np.uint32), 0x80000000)
        self.assertEqual(result.image[0, 0], 50)
        for array in (result.background, result.image, result.polytope.matrix):
            with self.assertRaises(ValueError): array.setflags(write=True)
        for source in (np.zeros((0, 3), np.float32), np.zeros((65, 3), np.float32),
                np.zeros((1, 3), np.float64), np.array([[np.nan, 0, 0]], np.float32)):
            with self.assertRaises(ValueError):
                SourceEffectiveColor(source, np.zeros(source.shape, np.float32), True, 'clean', 128, True, 'history')

    def test_multibackground_opaque_color_is_interval_not_forced_opacity(self):
        background = np.array([[0, 0, 0], [255, 200, 150], [31, 81, 137]], np.float32)
        result = family(background, [[90, 110, 130]]*3).effective_color()
        self.assertEqual(result['status'], 'bounded_effective_color')
        self.assertTrue(result['effective_color_rgb8_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [90, 110, 130])
        self.assertEqual(result['lower'].dtype, np.float64)
        self.assertTrue(np.all(result['lower'] <= [90, 110, 130]))
        self.assertTrue(np.all(result['upper'] >= [90, 110, 130]))
        self.assertGreater(result['beta_upper'], 0)
        self.assertFalse(result['opacity_identified'])
        self.assertFalse(result['native_admission'])
        self.assertFalse(result['effective_color_is_native_query_rgb'])

    def test_transparent_possible_is_undefined_not_a_zero_color(self):
        background = np.array([[0, 64, 128], [128, 64, 0]], np.float32)
        result = family(background, background).effective_color()
        self.assertEqual(result['status'], 'effective_color_undefined')
        self.assertEqual(result['beta_upper'], 1)
        self.assertIsNone(result['lower']); self.assertIsNone(result['rgb8'])
        self.assertFalse(result['effective_color_rgb8_singleton'])

    def test_half_integer_color_intervals_do_not_round_away_uncertainty(self):
        result = family([[0]*3, [255]*3], [[90.5, 110.5, 130.5]]*2, 1).effective_color()
        self.assertEqual(result['status'], 'bounded_effective_color')
        self.assertTrue(np.all(result['lower'] < [90.5, 110.5, 130.5]))
        self.assertTrue(np.all(result['upper'] > [90.5, 110.5, 130.5]))
        self.assertFalse(result['effective_color_rgb8_singleton'])
        self.assertIsNone(result['rgb8'])

    def test_single_background_color_remains_broad(self):
        result = family([[64]*3], [[80]*3]).effective_color()
        self.assertEqual(result['status'], 'bounded_effective_color')
        self.assertFalse(result['effective_color_rgb8_singleton'])
        self.assertLess(result['lower'].max(), 81)
        self.assertGreater(result['upper'].min(), 254)

    def test_successive_distinct_paints_have_mixture_color_not_a_palette_label(self):
        backgrounds = np.array([[0]*3, [255]*3, [90, 17, 224]], np.float32)
        images, point, _, _ = history([.5, .5], [[240, 0, 0], [0, 0, 240]], backgrounds)
        fitted = family(backgrounds, images, 2)
        self.assertTrue(contains_exact(fitted.polytope, point))
        result = fitted.effective_color()
        color = np.array([float(v/(1-point[3])) for v in point[:3]])
        np.testing.assert_array_equal(color, [80, 0, 160])
        self.assertTrue(np.all(result['lower'] <= color))
        self.assertTrue(np.all(result['upper'] >= color))
        self.assertTrue(result['effective_color_rgb8_singleton'])

    def test_clipped_zero_background_255_remains_one_sided_with_ideal_slack(self):
        fitted = family([[0]*3], [[255]*3], 128)
        for channel in range(3):
            upper = (fitted.polytope.matrix[:, channel] == 1) & (fitted.polytope.matrix[:, 3] == 0)
            self.assertFalse(upper.any())
        point = (Fraction(255)-Fraction(1, 1024),)*3+(Fraction(),)
        self.assertTrue(contains_exact(fitted.polytope, point))
        result = fitted.effective_color()
        self.assertLess(result['lower'][0], 255)
        self.assertTrue(result['effective_color_rgb8_singleton'])

    def test_tiny_alpha_signed_zero_and_endpoint_histories_are_contained(self):
        backgrounds = np.array([[-0., 0., 0.], [255, 128, 64]], np.float32)
        for coverage in (0, np.nextafter(np.float32(0), np.float32(1)), 2**-30, 2**-25, 1):
            images, point, _, _ = history([coverage], [[255, 90, 1]], backgrounds)
            fitted = family(backgrounds, images, 1)
            self.assertTrue(contains_exact(fitted.polytope, point))
            result = fitted.effective_color()
            if coverage == 1:
                self.assertEqual(result['status'], 'bounded_effective_color')
            else:
                self.assertEqual(result['status'], 'effective_color_undefined')

    def test_stored_color_above255_does_not_violate_ideal_physical_box(self):
        backgrounds = np.array([[0]*3, [255]*3], np.float32)
        images, point, p, a = history([1, np.float32(7.123803516151384e-05)],
            [[255]*3, [255]*3], backgrounds)
        self.assertTrue(np.all(p > 255)); self.assertEqual(a, 1)
        self.assertEqual(point, (Fraction(255),)*3+(Fraction(),))
        fitted = family(backgrounds, images, 2)
        self.assertTrue(contains_exact(fitted.polytope, point))
        result = fitted.effective_color()
        self.assertTrue(result['effective_color_rgb8_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [255]*3)

    def test_random_histories_retain_exact_ideal_source_and_transformed_points(self):
        rng = np.random.default_rng(9417)
        for depth in (1, 2, 9, 32, 128):
            backgrounds = rng.uniform(0, 255, (8, 3)).astype(np.float32)
            backgrounds[0] = 0; backgrounds[1] = 255
            coverage = rng.uniform(0, .25, depth).astype(np.float32)
            colors = rng.uniform(0, 255, (depth, 3)).astype(np.float32)
            images, point, p, a = history(coverage, colors, backgrounds)
            eps_p, eps_beta = ideal_errors(depth)
            self.assertTrue(all(abs(exact(v)-ideal) <= eps_p for v, ideal in zip(p, point[:3])))
            self.assertLessEqual(abs(exact(np.float32(1)-a)-point[3]), eps_beta)
            fitted = family(backgrounds, images, depth)
            self.assertTrue(contains_exact(fitted.polytope, point))
            result = fitted.effective_color()
            self.assertEqual(result['status'], 'bounded_effective_color')
            transformed = BoundedPolytope(**result['color_family'])
            t = 1/(1-point[3]); mapped = tuple(v*t for v in point[:3])+(t,)
            self.assertTrue(contains_exact(transformed, mapped))
            self.assertTrue(all(exact(lo) <= value <= exact(hi)
                for lo, value, hi in zip(result['lower'], mapped[:3], result['upper'])))

    def test_transform_rounds_positive_t_coefficient_outward_not_nearest(self):
        rows = np.vstack(([1., 0., 0., 1.], np.column_stack((np.eye(3), np.full(3, 255.)))))
        source = BoundedPolytope(rows, [2**-54, 255, 255, 255], np.zeros(4), [255, 255, 255, 1])
        point = (Fraction(1, 2**55), Fraction(), Fraction(), Fraction())
        transformed, mapped = color_transform(source, .5, point)
        self.assertEqual(transformed.matrix[0, 3], np.nextafter(1., -np.inf))
        self.assertTrue(contains_exact(transformed, mapped))
        nearest = transformed.matrix.copy(); nearest[0, 3] = 1.
        self.assertFalse(contains_exact(BoundedPolytope(nearest, transformed.rhs,
            transformed.lower, transformed.upper), mapped))

    def test_transform_requires_physical_rows_positive_alpha_and_verified_witness(self):
        source = family([[0]*3], [[50]*3]).polytope
        point = (Fraction(50),)*3+(Fraction(),)
        for bound in (1., float('nan'), -1., 0):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                color_transform(source, bound, point)
        missing = BoundedPolytope(source.matrix[:-3], source.rhs[:-3], source.lower, source.upper)
        with self.assertRaises(ValueError): color_transform(missing, .9, point)
        with self.assertRaises(ValueError): color_transform(source, .9, (Fraction(256),)*4)

    def test_exact_empty_outer_family_refuses_before_lp(self):
        fitted = family([[0]*3, [0]*3], [[0]*3, [1]*3])
        with patch('probes.contrast_linear_bounds.linprog', side_effect=AssertionError('no LP')):
            result = fitted.effective_color()
        self.assertEqual(result['status'], 'empty_outer_family')
        self.assertFalse(result['continuous_outer_nonempty_verified'])
        self.assertIsNone(result['rgb8'])

    def test_solver_exception_malformed_and_numerical_infeasibility_never_certify(self):
        fitted = family([[0]*3, [255]*3], [[90]*3, [90]*3])
        outputs = (RuntimeError('test'), SimpleNamespace(status=2, message='infeasible', success=False),
            SimpleNamespace(status=0, message='bad', success=True, x=[0], fun=0,
                ineqlin=SimpleNamespace(marginals=[float('nan')])))
        for output in outputs:
            option = dict(side_effect=output) if isinstance(output, Exception) else dict(return_value=output)
            with self.subTest(output=output), patch('probes.contrast_linear_bounds.linprog', **option):
                result = fitted.effective_color()
            self.assertEqual(result['status'], 'beta_solver_failure')
            self.assertTrue(result['continuous_outer_nonempty_verified'])
            self.assertIsNone(result['lower']); self.assertIsNone(result['rgb8'])

    def test_color_solver_failure_retains_beta_proof_but_no_color_certificate(self):
        fitted = family([[0]*3, [255]*3], [[90]*3, [90]*3])
        original, count = BoundedPolytope.bounds, []
        def later_failure(polytope, objectives, offsets=None):
            count.append(1)
            if len(count) == 2:
                return dict(status='solver_failure', finite_interval=False)
            return original(polytope, objectives, offsets)
        with patch.object(BoundedPolytope, 'bounds', new=later_failure):
            result = fitted.effective_color()
        self.assertEqual(result['status'], 'color_solver_failure')
        self.assertIsNotNone(result['color_witness_exact'])
        self.assertIsNone(result['lower']); self.assertFalse(result['effective_color_rgb8_singleton'])


if __name__ == '__main__':
    unittest.main()
