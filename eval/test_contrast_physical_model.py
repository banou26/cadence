"""Independent tiny physical families; no native fitted or held-out artwork.

Closed-form extrema are derived from the supplied constraints. LP success alone
is not a nonemptiness certificate, and these error bounds are analytic inputs.
"""
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from probes.audit_regression import restore_frame
from probes.contrast_physical_model import AffineColor, PhysicalContrastModel


def bgr(value):
    return [value]*3


def family(*texels, nuisance=None):
    return PhysicalContrastModel(texels, bound_provenance='explicit synthetic algebra control',
        nuisance_bounds=nuisance)


def opaque(model, key):
    difference = model.contrast(model.composite(key, bgr(0)), model.composite(key, bgr(255)))
    model.constrain(difference, bgr(0), error_bound=bgr(0))


class PhysicalContrastTests(unittest.TestCase):
    def assert_interval(self, result, lower, upper):
        self.assertEqual(result['status'], 'bounded')
        self.assertFalse(result['verified_nonempty'])
        self.assertFalse(result['bound_justification_verified'])
        lo, hi = Fraction(lower), Fraction(upper)
        for actual_lo, actual_hi in zip(result['lower'], result['upper']):
            self.assertLessEqual(Fraction.from_float(float(actual_lo)), lo)
            self.assertGreaterEqual(Fraction.from_float(float(actual_hi)), hi)
        np.testing.assert_allclose(result['lower'], float(lo), rtol=0, atol=1e-9)
        np.testing.assert_allclose(result['upper'], float(hi), rtol=0, atol=1e-9)

    def test_constant_background_identifies_composite_not_opacity(self):
        key = ('a', 'x')
        model = family(key)
        model.observe(key, bgr(100), bgr(150), error_bound=bgr(0))
        source = model.composite(key, bgr(100))
        other = model.composite(key, bgr(200))
        self.assert_interval(model.bounds(source), 150, 150)
        self.assert_interval(model.bounds(model.composite(key, bgr(0))), Fraction(2550, 31), 150)
        self.assert_interval(model.bounds(other), 150, Fraction(6750, 31))
        self.assert_interval(model.bounds(model.contrast(other, source)), 0, Fraction(2100, 31))
        for alpha, p in ((.5, 100), (1., 150)):
            self.assertTrue(model.contains(model.witness({key: [p, p, p, alpha]})))
        self.assertFalse(model.contains(model.witness({key: [50, 50, 50, 0]})))

    def test_informative_absolute_background_views_identify_affine_art(self):
        key = ('a', 'x')
        model = family(key)
        model.observe(key, bgr(0), bgr(40), error_bound=bgr(0))
        model.observe(key, bgr(200), bgr(140), error_bound=bgr(0))
        self.assert_interval(model.bounds(model.composite(key, bgr(100))), 90, 90)
        self.assert_interval(model.bounds(model.composite(key, bgr(0))), 40, 40)
        self.assertTrue(model.contains(model.witness({key: [40, 40, 40, .5]})))
        self.assertFalse(model.contains(model.witness({key: [40, 40, 40, 1.]})))

    def test_common_nuisance_cancels_but_product_intervals_discard_it(self):
        q, d = ('a', 'q'), ('a', 'd')
        model = family(q, d, nuisance={'shared': (bgr(-3), bgr(3))})
        for key, image in ((q, 110), (d, 100)):
            opaque(model, key)
            model.observe(key, bgr(0), bgr(image), error_bound=bgr(0), nuisance_loadings={'shared': 1})
        query, donor = model.composite(q, bgr(0)), model.composite(d, bgr(0))
        self.assert_interval(model.bounds(query), 107, 113)
        self.assert_interval(model.bounds(donor), 97, 103)
        self.assert_interval(model.bounds(model.contrast(query, donor)), 10, 10)
        self.assertEqual((107-103, 113-97), (4, 16))
        self.assertTrue(model.contains(model.witness({q: [108]*3+[1], d: [98]*3+[1]}, {'shared': bgr(2)})))

    def test_independent_nuisance_keeps_the_full_contrast_uncertainty(self):
        q, d = ('a', 'q'), ('a', 'd')
        model = family(q, d, nuisance={name: (bgr(-3), bgr(3)) for name in ('q', 'd')})
        for key, image, name in ((q, 110, 'q'), (d, 100, 'd')):
            opaque(model, key)
            model.observe(key, bgr(0), bgr(image), error_bound=bgr(0), nuisance_loadings={name: 1})
        self.assert_interval(model.bounds(model.contrast(model.composite(q, bgr(0)), model.composite(d, bgr(0)))), 4, 16)
        for noise_q, noise_d in ((3, -3), (-3, 3)):
            witness = model.witness({q: bgr(110-noise_q)+[1], d: bgr(100-noise_d)+[1]},
                {'q': bgr(noise_q), 'd': bgr(noise_d)})
            self.assertTrue(model.contains(witness))

    def test_shared_and_independent_nuisance_parts_remain_distinct(self):
        q, d = ('a', 'q'), ('a', 'd')
        model = family(q, d, nuisance={'shared': (bgr(-3), bgr(3)),
            'q': (bgr(-.25), bgr(.25)), 'd': (bgr(-.25), bgr(.25))})
        for key, image, name in ((q, 110, 'q'), (d, 100, 'd')):
            opaque(model, key)
            model.observe(key, bgr(0), bgr(image), error_bound=bgr(0), nuisance_loadings={'shared': 1, name: 1})
        delta = model.contrast(model.composite(q, bgr(0)), model.composite(d, bgr(0)))
        self.assert_interval(model.bounds(delta), Fraction(19, 2), Fraction(21, 2))

    def test_even_source_offsets_leave_an_odd_midpoint_gauge(self):
        keys = tuple(('a', str(i)) for i in range(4))
        model = family(*keys)
        for key in keys:
            opaque(model, key)
        values = [model.composite(key, bgr(0)) for key in keys]
        for a, b in ((2, 0), (3, 1)):
            difference = model.contrast(values[a], values[b])
            model.constrain(difference, bgr(2), error_bound=bgr(0))
            self.assert_interval(model.bounds(difference), 2, 2)
        midpoint = model.contrast(values[1], values[0])
        self.assert_interval(model.bounds(midpoint), -253, 253)
        self.assertTrue(model.contains(model.witness({key: bgr(100+i)+[1] for i, key in enumerate(keys)})))
        model.observe(keys[0], bgr(0), bgr(100), error_bound=bgr(0))
        self.assert_interval(model.bounds(midpoint), -100, 153)
        model.observe(keys[1], bgr(0), bgr(101), error_bound=bgr(0))
        self.assert_interval(model.bounds(midpoint), 1, 1)

    def test_odd_link_identifies_contrast_without_identifying_absolute_level(self):
        keys = tuple(('a', str(i)) for i in range(4))
        model = family(*keys)
        for key in keys:
            opaque(model, key)
        values = [model.composite(key, bgr(0)) for key in keys]
        for q, d, difference in ((2, 0, 2), (3, 1, 2), (1, 0, 1)):
            model.constrain(model.contrast(values[q], values[d]), bgr(difference), error_bound=bgr(0))
        self.assert_interval(model.bounds(model.contrast(values[1], values[0])), 1, 1)
        self.assert_interval(model.bounds(values[0]), 0, 252)

    def test_redraw_identity_prevents_accidental_texel_merging(self):
        a, b = ('art-a', 'same-coordinate'), ('art-b', 'same-coordinate')
        model = family(a, b)
        model.observe(a, bgr(0), bgr(100), error_bound=bgr(0))
        model.observe(b, bgr(0), bgr(160), error_bound=bgr(0))
        self.assert_interval(model.bounds(model.composite(a, bgr(0))), 100, 100)
        self.assert_interval(model.bounds(model.composite(b, bgr(0))), 160, 160)
        self.assertTrue(model.contains(model.witness({a: bgr(100)+[1], b: bgr(160)+[1]})))
        merged = family(a)
        merged.observe(a, bgr(0), bgr(100), error_bound=bgr(0))
        merged.observe(a, bgr(0), bgr(160), error_bound=bgr(0))
        result = merged.bounds(merged.composite(a, bgr(0)))
        self.assertEqual(result['status'], 'solver_failure')
        self.assertIsNone(result['lower'])

    def test_unobserved_cropped_texel_is_not_an_observed_zero(self):
        q, d = ('a', 'cropped'), ('a', 'observed')
        model = family(q, d)
        opaque(model, d)
        model.observe(d, bgr(0), bgr(100), error_bound=bgr(0))
        delta = model.contrast(model.composite(q, bgr(100)), model.composite(d, bgr(100)))
        self.assert_interval(model.bounds(delta), -100, 155)
        self.assertTrue(model.contains(model.witness({q: bgr(255)+[1], d: bgr(100)+[1]})))
        self.assertTrue(model.contains(model.witness({q: bgr(0)+[1], d: bgr(100)+[1]})))

    def test_out_of_model_set_returns_no_interval_not_a_noise_fallback(self):
        key = ('a', 'x')
        for radius, expected in ((1, None), (2, 122)):
            model = family(key)
            for image in (120, 124):
                model.observe(key, bgr(100), bgr(image), error_bound=bgr(radius))
            result = model.bounds(model.composite(key, bgr(100)))
            if expected is None:
                self.assertEqual(result['status'], 'solver_failure')
                self.assertIsNone(result['lower'])
                self.assertIsNone(result['upper'])
            else:
                self.assert_interval(result, expected, expected)
                self.assertTrue(model.contains(model.witness({key: bgr(122)+[1]})))

    def test_exact_fraction_expressions_are_outer_compiled_not_nearest_only(self):
        key = ('a', 'x')
        model = family(key)
        rows = tuple(tuple(Fraction(1, 10) if i == channel else Fraction(0) for i in range(4))
            for channel in range(3))
        expression = AffineColor(model, rows, (Fraction(1, 3),)*3)
        self.assert_interval(model.bounds(expression), Fraction(1, 3), Fraction(155, 6))
        model.constrain(expression, bgr(1), error_bound=bgr(0))
        self.assert_interval(model.bounds(model.composite(key, bgr(0))), Fraction(20, 3), Fraction(20, 3))

    def test_original_expression_roundoff_certificates_replay_independently(self):
        key = ('a', 'x')
        model = family(key)
        rows = tuple(tuple(Fraction(1, 10) if i == channel else Fraction(0) for i in range(4))
            for channel in range(3))
        offsets = (Fraction(1, 3),)*3
        expression = AffineColor(model, rows, offsets)
        result = model.bounds(expression)
        self.assert_interval(result, Fraction(1, 3), Fraction(155, 6))
        self.assertEqual(result['certificate_scope'], 'compiled_float64_outer_polytope_and_objectives')
        self.assertEqual(result['outer_interval_scope'], 'original_exact_physical_expression')
        self.assertEqual(len(result['objective_roundoff_certificates']), 3)
        lower_box, upper_box = (Fraction(0),)*4, (Fraction(255),)*3+(Fraction(1),)
        for channel, record in enumerate(result['objective_roundoff_certificates']):
            residual = tuple(c-Fraction.from_float(float(c)) for c in rows[channel])
            offset_error = offsets[channel]-Fraction.from_float(float(offsets[channel]))
            lower_error = offset_error+sum(min(c*lo, c*hi) for c, lo, hi in zip(residual, lower_box, upper_box))
            upper_error = offset_error+sum(max(c*lo, c*hi) for c, lo, hi in zip(residual, lower_box, upper_box))
            low = Fraction.from_float(float(result['compiled_lower'][channel]))+lower_error
            high = Fraction.from_float(float(result['compiled_upper'][channel]))+upper_error
            self.assertEqual(record['channel'], channel)
            self.assertEqual(tuple(map(Fraction, record['exact_coefficient_residual'])), residual)
            self.assertEqual(Fraction(record['exact_offset_residual']), offset_error)
            self.assertEqual(Fraction(record['exact_lower_correction']), lower_error)
            self.assertEqual(Fraction(record['exact_upper_correction']), upper_error)
            self.assertEqual(Fraction(record['exact_original_expression_lower']), low)
            self.assertEqual(Fraction(record['exact_original_expression_upper']), high)
            self.assertLessEqual(Fraction.from_float(float(result['lower'][channel])), low)
            self.assertGreaterEqual(Fraction.from_float(float(result['upper'][channel])), high)
            self.assertNotEqual(lower_error, 0)

    def test_partly_nonfinite_compiled_bounds_cannot_escape_unadjusted(self):
        key = ('a', 'x')
        model = family(key)
        expression = model.composite(key, bgr(100))
        for lower, upper in (([0., -np.inf, 0.], [1., 1., 1.]),
                ([0., 0., 0.], [1., 1., np.inf])):
            compiled = dict(status='bounded', lower=np.array(lower), upper=np.array(upper),
                finite_interval=False, numerically_feasible=True, verified_nonempty=False,
                certificates=[dict(scope='compiled test placeholder')])
            with self.subTest(lower=lower, upper=upper), patch(
                    'probes.contrast_physical_model.BoundedPolytope.bounds', return_value=compiled):
                result = model.bounds(expression)
            self.assertEqual(result['status'], 'solver_failure')
            self.assertFalse(result['finite_interval'])
            self.assertIsNone(result['lower'])
            self.assertIsNone(result['upper'])
            np.testing.assert_array_equal(result['compiled_lower'], lower)
            np.testing.assert_array_equal(result['compiled_upper'], upper)
            self.assertEqual(result['objective_roundoff_certificates'], [])
            self.assertIn('nonfinite compiled interval', result['failure'])

    def test_foreign_or_malformed_affine_expressions_fail_before_mutation(self):
        key = ('a', 'x')
        model, other = family(key), family(key)
        good = model.composite(key, bgr(100))
        invalid = [other.composite(key, bgr(100)),
            AffineColor(model, (), ()),
            AffineColor(model, good.coefficients[:2], good.offsets[:2]),
            AffineColor(model, tuple(row[:3] for row in good.coefficients), good.offsets),
            AffineColor(model, tuple(tuple(float(c) for c in row) for row in good.coefficients), good.offsets)]
        for expression in invalid:
            with self.subTest(expression=expression):
                before = model.observation_count
                with self.assertRaises(ValueError):
                    model.constrain(expression, bgr(150), error_bound=bgr(0))
                self.assertEqual(model.observation_count, before)

    def test_malformed_nuisance_contracts_fail_closed(self):
        key = ('a', 'x')
        for bounds in ({'e': [bgr(-1)]}, {'e': [bgr(-1), bgr(1), bgr(2)]},
                {'e': np.array(1.)}, ['not-a-mapping']):
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError):
                    family(key, nuisance=bounds)
        model = family(key, nuisance={'e': (bgr(-1), bgr(1))})
        for loadings in ({'e': np.array([1.])}, {'e': np.array([1., 2.])}, ['not-a-mapping']):
            with self.subTest(loadings=loadings):
                with self.assertRaises(ValueError):
                    model.observe(key, bgr(100), bgr(120), error_bound=bgr(0), nuisance_loadings=loadings)
        self.assertEqual(model.observation_count, 0)

    def test_complex_colors_are_rejected_without_discarding_imaginary_part(self):
        key = ('a', 'x')
        model = family(key)
        with self.assertRaises(ValueError):
            model.observe(key, bgr(100), np.array([120+2j]*3), error_bound=bgr(0))
        with self.assertRaises(ValueError):
            family(key, nuisance={'e': (np.array([-1+2j]*3), bgr(1))})
        self.assertEqual(model.observation_count, 0)

    def test_source_plus_difference_is_not_bit_identical_to_native_association(self):
        source = np.full((1, 1, 3), 128., np.float32)
        donor = source.copy()
        query = np.full_like(source, 2.**-100)
        actual = restore_frame(query, donor, source)
        reassociated = np.clip(source.astype(float)+(query.astype(float)-donor.astype(float)), 0, 255).astype(np.float32)
        np.testing.assert_array_equal(actual, query)
        np.testing.assert_array_equal(reassociated, np.zeros_like(query))
        self.assertFalse(np.array_equal(actual, reassociated))

    def test_float32_composite_is_not_exact_affine_dyadic_prediction(self):
        p, alpha, background = (np.float32(value) for value in (.1, .1, 100.))
        emitted = np.add(p, np.multiply(np.subtract(np.float32(1), alpha), background))
        ideal = Fraction.from_float(float(p))+(1-Fraction.from_float(float(alpha)))*Fraction.from_float(float(background))
        self.assertNotEqual(Fraction.from_float(float(emitted)), ideal)
        self.assertGreater(abs(Fraction.from_float(float(emitted))-ideal), Fraction(1, 1_000_000))


if __name__ == '__main__':
    unittest.main()
