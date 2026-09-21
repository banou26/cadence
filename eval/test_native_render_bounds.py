"""Conditional IEEE enclosures against the actual native compositor/restorer."""
from fractions import Fraction
import unittest

import numpy as np

from probes.audit_occupancy_graph import composite
from probes.audit_regression import restore_frame
from probes.contrast_linear_bounds import outward_float
from probes.contrast_render_check import check_rendered_intervals
from probes.native_render_bounds import NativeCompositeSpec, bound_native_restore


def exact(value):
    return Fraction.from_float(float(value))


def ideal(p, alpha, background, foreground_p, foreground_alpha):
    return tuple(exact(fp)+(1-exact(fa))*(exact(color)+(1-exact(a))*exact(b))
        for color, a, b, fp, fa in zip(p, [alpha]*3, background, foreground_p, [foreground_alpha]*3))


def exact_contrast(query, donor, query_p, query_alpha, donor_p, donor_alpha):
    shape = query.background.shape
    differences, qideal, dideal = [], [], []
    for index, (qp, qa, dp, da) in enumerate(zip(query_p.reshape(-1, 3), query_alpha.reshape(-1),
            donor_p.reshape(-1, 3), donor_alpha.reshape(-1))):
        rows = []
        for spec, p, a in ((query, qp, qa), (donor, dp, da)):
            if not spec.layer_present.reshape(-1)[index]:
                p, a = np.zeros(3, np.float32), np.float32(0)
            rows.append(ideal(p, a, spec.background.reshape(-1, 3)[index],
                spec.foreground_p.reshape(-1, 3)[index], spec.foreground_alpha.reshape(-1)[index]))
        qideal.append(rows[0]); dideal.append(rows[1])
        differences.append(tuple(q-d for q, d in zip(*rows)))
    low = np.asarray([[outward_float(value, 'lower') for value in row] for row in differences]).reshape(shape)
    high = np.asarray([[outward_float(value, 'upper') for value in row] for row in differences]).reshape(shape)
    return low, high, qideal, dideal


def native_composite(spec, p, alpha):
    n = spec.background.size//3
    drawing = dict(premultiplied=p.reshape(1, n, 3), alpha=alpha.reshape(1, n),
        supported=np.ones((1, n), bool))
    background = spec.background.reshape(1, n, 3)
    front, opacity = spec.foreground_p.reshape(1, n, 3), spec.foreground_alpha.reshape(1, n)
    present, _ = composite(drawing, (0, 0), background, front, opacity)
    absent, _ = composite(drawing, (n+1, 0), background, front, opacity)
    result = np.where(spec.layer_present.reshape(1, n, 1), present, absent)
    return result.reshape(spec.background.shape)


class NativeRenderBoundsTests(unittest.TestCase):
    def assert_enclosure(self, query, donor, qp, qa, dp, da, source):
        low, high, ideal_query, ideal_donor = exact_contrast(query, donor, qp, qa, dp, da)
        result = bound_native_restore(source, low, high, query=query, donor=donor,
            bound_provenance='synthetic exact dyadic stored-input contrast')
        q, d = native_composite(query, qp, qa), native_composite(donor, dp, da)
        emitted = restore_frame(q, d, source)
        self.assertEqual(q.dtype, np.float32); self.assertEqual(d.dtype, np.float32)
        self.assertEqual(emitted.dtype, np.float32)
        self.assertTrue(np.all(result['lower'] <= emitted))
        self.assertTrue(np.all(result['upper'] >= emitted))
        for name, actual, values in (('query', q, ideal_query), ('donor', d, ideal_donor)):
            for i, (row, real) in enumerate(zip(actual.reshape(-1, 3), values)):
                for c in range(3):
                    error = exact(row[c])-real[c]
                    self.assertLessEqual(Fraction(result[name+'_error_lower_exact'][i][c]), error)
                    self.assertGreaterEqual(Fraction(result[name+'_error_upper_exact'][i][c]), error)
        self.assertFalse(result['physical_p_alpha_coupling_assumed'])
        self.assertFalse(result['bound_justification_verified'])
        return result

    def test_joint_cancellation_does_not_subtract_independent_marginal_ranges(self):
        spec = NativeCompositeSpec(np.zeros(3, np.float32))
        source = np.full(3, 100., np.float32)
        result = bound_native_restore(source, np.zeros(3), np.zeros(3), query=spec, donor=spec,
            bound_provenance='query and donor share one arbitrary stored P')
        np.testing.assert_array_equal(result['lower'], source)
        np.testing.assert_array_equal(result['upper'], source)
        decision = check_rendered_intervals(source+np.float32(1), source, result['lower'], result['upper'])
        self.assertTrue(decision.accepted)
        self.assertTrue(result['joint_contrast_preserved'])

    def test_random_actual_native_producer_and_signed_composition_errors(self):
        rng = np.random.default_rng(2719)
        count = 512
        color = lambda: rng.uniform(0, 255, (count, 3)).astype(np.float32)
        alpha = lambda: rng.uniform(0, 1, count).astype(np.float32)
        query = NativeCompositeSpec(color(), color(), alpha(), rng.random(count) > .25)
        donor = NativeCompositeSpec(color(), color(), alpha(), rng.random(count) > .25)
        self.assert_enclosure(query, donor, color(), alpha(), color(), alpha(), color())

    def test_partial_foreground_and_extreme_stored_ranges(self):
        backgrounds = np.array([[0., 255., 128.], [255., 255., 255.], [0., 0., 0.]], np.float32)
        p = np.array([[255., 255., 255.], [0., 0., 0.], [255., 0., 128.]], np.float32)
        alpha = np.array([0., 1., np.nextafter(np.float32(1), np.float32(0))], np.float32)
        query = NativeCompositeSpec(backgrounds, np.full((3, 3), 255, np.float32), np.array([0., .5, 1.], np.float32))
        donor = NativeCompositeSpec(backgrounds[::-1].copy(), p, np.array([1., .25, 0.], np.float32))
        source = np.array([[0., 255., 128.], [255., 0., 1.], [50., 100., 200.]], np.float32)
        self.assert_enclosure(query, donor, p, alpha, p[::-1].copy(), alpha[::-1].copy(), source)

    def test_independent_storage_rounding_can_violate_exact_physical_coupling(self):
        a = np.float32(.7)
        p = np.float32(np.float32(255)*a)
        self.assertGreater(exact(p), 255*exact(a))
        spec = NativeCompositeSpec(np.full(3, 255, np.float32), np.full(3, p, np.float32), a)
        zero = NativeCompositeSpec(np.zeros(3, np.float32))
        self.assert_enclosure(spec, zero, np.full(3, p, np.float32), np.asarray(a),
            np.zeros(3, np.float32), np.asarray(np.float32(0)), np.full(3, 10, np.float32))

    def test_off_canvas_and_opaque_foreground_are_exact_known_branches(self):
        p = np.full(3, 255., np.float32); alpha = np.asarray(np.float32(.75))
        query = NativeCompositeSpec(np.array([.1, 23.7, 250.3], np.float32),
            np.array([.2, 40., 255.], np.float32), np.asarray(np.float32(.2)), layer_present=False)
        donor = NativeCompositeSpec(np.full(3, 99., np.float32), np.array([1., 2., 3.], np.float32),
            np.asarray(np.float32(1)))
        result = self.assert_enclosure(query, donor, p, alpha, p, alpha, np.full(3, 20., np.float32))
        self.assertEqual(result['query_error_lower_exact'], result['query_error_upper_exact'])
        self.assertEqual(result['donor_error_lower_exact'], [['0', '0', '0']])

    def test_subnormal_source_restoration_is_not_assumed_exactly_reassociated(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        source = np.array([tiny, np.float32(1e-30), np.float32(1e-20)], np.float32)
        spec = NativeCompositeSpec(np.zeros(3, np.float32))
        p = np.full(3, 255., np.float32); alpha = np.asarray(np.float32(1))
        result = self.assert_enclosure(spec, spec, p, alpha, p, alpha, source)
        actual = restore_frame(p, p, source)
        np.testing.assert_array_equal(actual, np.zeros(3, np.float32))
        self.assertTrue(np.any(source != actual))
        self.assertTrue(np.all(result['lower'] <= actual))

    def test_subnormal_layer_and_foreground_values(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        p = np.array([tiny, 1e-30, 255.], np.float32)
        query = NativeCompositeSpec(p, p, np.asarray(tiny))
        donor = NativeCompositeSpec(p[::-1].copy(), np.zeros(3, np.float32), np.asarray(np.float32(.5)))
        self.assert_enclosure(query, donor, p, np.asarray(tiny), p[::-1].copy(),
            np.asarray(np.float32(1)), np.array([tiny, 255., 100.], np.float32))

    def test_clipping_endpoints_and_interval_width(self):
        spec = NativeCompositeSpec(np.full(3, 255., np.float32))
        source = np.array([0., 128., 255.], np.float32)
        result = bound_native_restore(source, np.full(3, -1000.), np.full(3, 1000.),
            query=spec, donor=spec, bound_provenance='deliberately broad supplied family')
        np.testing.assert_array_equal(result['lower'], np.zeros(3, np.float32))
        np.testing.assert_array_equal(result['upper'], np.full(3, 255., np.float32))

    def test_invalid_dtypes_shapes_ranges_and_provenance(self):
        background = np.zeros(3, np.float32)
        invalid = [dict(background=np.zeros(3)), dict(background=np.full(3, np.nan, np.float32)),
            dict(background=np.zeros((2, 2), np.float32)), dict(background=background, foreground_p=np.ones(3)),
            dict(background=background, foreground_alpha=np.asarray(.5)),
            dict(background=background, foreground_alpha=np.asarray(np.float32(-.1))),
            dict(background=background, foreground_p=np.full(3, 256., np.float32)),
            dict(background=background, layer_present=1), dict(background=background, layer_present=np.ones(2, bool))]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NativeCompositeSpec(**kwargs)
        spec = NativeCompositeSpec(background)
        args = dict(source=background, contrast_lower=np.zeros(3), contrast_upper=np.zeros(3),
            query=spec, donor=spec, bound_provenance='test supplied family')
        for change in (dict(source=np.zeros(3)), dict(source=np.full(3, 256., np.float32)),
            dict(contrast_lower=np.ones(3)), dict(contrast_upper=np.full(3, np.inf)),
            dict(contrast_lower=np.full(3, 800.), contrast_upper=np.full(3, 900.)),
            dict(bound_provenance=''), dict(query=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bound_native_restore(**dict(args, **change))

    def test_specs_and_results_cannot_be_made_writable(self):
        background = np.zeros(3, np.float32)
        spec = NativeCompositeSpec(background)
        background[:] = 100.
        np.testing.assert_array_equal(spec.background, np.zeros(3, np.float32))
        self.assertEqual(spec.foreground_alpha.shape, ())
        result = bound_native_restore(spec.background, np.zeros(3), np.zeros(3),
            query=spec, donor=spec, bound_provenance='test')
        for value in (spec.background, spec.foreground_p, spec.foreground_alpha, spec.layer_present,
                      result['lower'], result['upper'], result['preclip_lower'], result['preclip_upper']):
            with self.assertRaises(ValueError):
                value.setflags(write=True)


if __name__ == '__main__':
    unittest.main()
