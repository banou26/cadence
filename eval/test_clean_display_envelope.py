"""Native witnesses and ambiguity controls for the unadmitted clean envelope."""
from fractions import Fraction
from unittest import TestCase, mock

import numpy as np

from probes.clean_display_envelope import CleanDisplayFamily
from probes.contrast_linear_bounds import BoundedPolytope


def native(p, beta, background):
    return np.clip(np.float32(p+np.float32(beta*background)), 0, 255).astype(np.float32)


def family(background=64., image=80.):
    return CleanDisplayFamily(np.full((2, 3), background, np.float32),
        np.full((2, 3), image, np.float32), True, 'independently declared synthetic clean inputs')


class CleanDisplayEnvelopeTests(TestCase):
    def test_ambiguous_materials_are_both_retained(self):
        model = family()
        first, second = np.array([48., 48., 48., .5]), np.array([32., 32., 32., .75])
        self.assertTrue(model.polytope.contains(first))
        self.assertTrue(model.polytope.contains(second))
        result = model.query(np.full(3, 128., np.float32))
        self.assertFalse(result['display_singleton'])
        self.assertIsNone(result['rgb8'])
        self.assertTrue(np.all(result['lower'] <= 112))
        self.assertTrue(np.all(result['upper'] >= 128))
        self.assertFalse(result['coefficients_identified'])

    def test_ambiguous_coefficients_can_have_one_display_color(self):
        result = family().query(np.full(3, 64.25, np.float32))
        self.assertTrue(result['display_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [80, 80, 80])
        self.assertGreater(result['maximum_native_width'], .24)
        self.assertFalse(result['source_contract_verified'])
        self.assertFalse(result['native_candidate'])

    def test_crossing_half_code_abstains(self):
        result = family().query(np.full(3, 64.75, np.float32))
        self.assertFalse(result['display_singleton'])
        self.assertIsNone(result['rgb8'])

    def test_exact_zero_background_ties_even(self):
        for source, encoded in ((80.5, 80), (81.5, 82), (0., 0), (255., 255)):
            with self.subTest(source=source):
                result = family(0., source).query(np.zeros(3, np.float32))
                self.assertTrue(result['display_singleton'])
                np.testing.assert_array_equal(result['lower'], np.full(3, source, np.float32))
                np.testing.assert_array_equal(result['upper'], result['lower'])
                np.testing.assert_array_equal(result['rgb8'], [encoded]*3)

    def test_narrow_interval_across_rounding_boundary_is_not_singleton(self):
        observed = np.nextafter(np.float32(80.5), np.float32(0))
        result = family(64., observed).query(np.full(3, 64., np.float32))
        self.assertLess(result['maximum_native_width'], .001)
        self.assertFalse(result['display_singleton'])

    def test_all_clipped_observations_do_not_invent_exact_composite(self):
        model = family(255., 255.)
        self.assertTrue(model.polytope.contains(np.array([255., 255., 255., 1.])))
        self.assertTrue(model.polytope.contains(np.array([0., 0., 0., 1.])))
        result = model.query(np.zeros(3, np.float32))
        self.assertFalse(result['display_singleton'])
        np.testing.assert_array_equal(result['lower'], [0, 0, 0])
        np.testing.assert_array_equal(result['upper'], [255, 255, 255])

    def test_independently_rounded_p_and_alpha_are_not_excluded(self):
        alpha = np.float32(.7)
        p = np.full(3, np.float32(255)*alpha, np.float32)
        beta = np.float32(np.float32(1)-alpha)
        self.assertGreater(float(p[0]), 255*float(alpha))
        background = np.array([[0., 1., 255.], [255., 128., 0.]], np.float32)
        model = CleanDisplayFamily(background, native(p, beta, background), True, 'clean stored model')
        self.assertTrue(model.polytope.contains(np.r_[p.astype(float), float(beta)]))
        query = np.array([255., 64., 12.], np.float32)
        result, actual = model.query(query), native(p, beta, query)
        self.assertTrue(np.all(result['lower'] <= actual))
        self.assertTrue(np.all(result['upper'] >= actual))

    def test_random_native_witnesses_saturation_and_diverse_backgrounds(self):
        rng = np.random.default_rng(85133)
        for index in range(48):
            p = rng.uniform(0, 255, 3).astype(np.float32)
            alpha = np.float32(rng.uniform())
            beta = np.float32(np.float32(1)-alpha)
            background = rng.uniform(0, 255, (7, 3)).astype(np.float32)
            model = CleanDisplayFamily(background, native(p, beta, background), True, 'synthetic clean')
            with self.subTest(index=index):
                self.assertTrue(model.polytope.contains(np.r_[p.astype(float), float(beta)]))
                query = rng.uniform(0, 255, 3).astype(np.float32)
                result, actual = model.query(query), native(p, beta, query)
                self.assertEqual(result['family_bounds']['status'], 'bounded')
                self.assertTrue(np.all(result['lower'] <= actual))
                self.assertTrue(np.all(result['upper'] >= actual))
                if result['display_singleton']:
                    np.testing.assert_array_equal(result['rgb8'], np.rint(actual).astype(np.uint8))

    def test_subnormal_zero_background_is_enclosed(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        model = family(0., tiny)
        self.assertTrue(model.polytope.contains(np.array([float(tiny)]*3+[.5])))
        result = model.query(np.zeros(3, np.float32))
        self.assertTrue(np.all(result['lower'] <= tiny))
        self.assertTrue(np.all(result['upper'] >= tiny))
        self.assertTrue(result['display_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [0, 0, 0])

    def test_solver_failure_never_becomes_display_certificate(self):
        result = dict(status='solver_failure', finite_interval=False, lower=None, upper=None)
        with mock.patch.object(BoundedPolytope, 'bounds', return_value=result):
            query = family().query(np.zeros(3, np.float32))
        self.assertFalse(query['display_singleton'])
        for name in ('rgb8', 'lower', 'upper', 'maximum_native_width'):
            self.assertIsNone(query[name])

    def test_inconsistent_originals_do_not_certify(self):
        background = np.zeros((2, 3), np.float32)
        observed = np.array([[0, 0, 0], [255, 255, 255]], np.float32)
        query = CleanDisplayFamily(background, observed, True, 'declared clean but inconsistent').query(background[0])
        self.assertFalse(query['display_singleton'])

    def test_subnormal_and_subtolerance_empty_families_never_certify(self):
        background = np.zeros((2, 3), np.float32)
        for tiny in (np.nextafter(np.float32(0), np.float32(1)),
                     np.float32(np.finfo(np.float32).tiny), np.float32(1e-8)):
            observed = np.array([[0, 0, 0], [tiny, tiny, tiny]], np.float32)
            with self.subTest(tiny=float(tiny)):
                query = CleanDisplayFamily(background, observed, True,
                    'exactly inconsistent despite numerical feasibility tolerance').query(background[0])
                self.assertFalse(query['display_singleton'])
                self.assertIsNone(query['rgb8'])
                self.assertFalse(query['continuous_outer_nonempty_verified'])
                self.assertEqual(query['family_bounds']['status'], 'empty_outer_family')

    def test_one_exactly_inconsistent_channel_refuses_the_whole_display_color(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        background = np.zeros((2, 3), np.float32)
        observed = np.array([[80.5, 0, 42], [80.5, tiny, 42]], np.float32)
        query = CleanDisplayFamily(background, observed, True,
            'only the second channel is exactly inconsistent').query(background[0])
        self.assertFalse(query['display_singleton'])
        self.assertIsNone(query['rgb8'])

    def test_consistent_tiny_sources_are_not_rejected_as_an_empty_family(self):
        for tiny in (np.nextafter(np.float32(0), np.float32(1)), np.float32(1e-8)):
            with self.subTest(tiny=float(tiny)):
                model = family(0., tiny)
                self.assertTrue(model.polytope.contains(np.array([float(tiny)]*3+[.5])))
                query = model.query(np.zeros(3, np.float32))
                self.assertTrue(query['display_singleton'])
                self.assertTrue(query['continuous_outer_nonempty_verified'])
                self.assertFalse(query['stored_native_feasibility_verified'])
                witness = tuple(Fraction(value) for value in query['continuous_outer_witness_exact'])
                self.assertEqual(len(witness), 4)
                exact = lambda value: Fraction.from_float(float(value))
                for low, value, high in zip(model.polytope.lower, witness, model.polytope.upper):
                    self.assertLessEqual(exact(low), value)
                    self.assertLessEqual(value, exact(high))
                for row, rhs in zip(model.polytope.matrix, model.polytope.rhs):
                    self.assertLessEqual(sum((exact(c)*v for c, v in zip(row, witness)), Fraction()), exact(rhs))
                self.assertTrue(np.all(query['lower'] <= tiny))
                self.assertTrue(np.all(query['upper'] >= tiny))
                np.testing.assert_array_equal(query['rgb8'], [0, 0, 0])

    def test_cross_channel_beta_contradiction_is_refused_before_numerical_solver(self):
        background = np.array([[0, 0, 0], [128, 128, 128]], np.float32)
        observed = np.array([[10, 20, 30], [74, 148, 94]], np.float32)
        model = CleanDisplayFamily(background, observed, True, 'inconsistent shared transmission')
        with mock.patch.object(BoundedPolytope, 'bounds', side_effect=AssertionError('must not solve an empty family')):
            query = model.query(np.full(3, 64, np.float32))
        self.assertFalse(query['continuous_outer_nonempty_verified'])
        self.assertFalse(query['display_singleton'])
        self.assertIsNone(query['rgb8'])

    def test_inputs_are_owned_and_private(self):
        background, observed = np.zeros((1, 3), np.float32), np.full((1, 3), 42., np.float32)
        model = CleanDisplayFamily(background, observed, True, 'independent clean')
        background[:] = 255
        observed[:] = 0
        np.testing.assert_array_equal(model.background, np.zeros((1, 3), np.float32))
        result = model.query(np.zeros(3, np.float32))
        for value in (model.background, model.image, result['lower'], result['upper'], result['rgb8']):
            with self.assertRaises(ValueError):
                value.setflags(write=True)

    def test_invalid_contracts_and_inputs(self):
        bg, image = np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32)
        for args in ((bg, image, False, 'grain'), (bg, image, np.bool_(True), 'not explicit'),
                (bg, image, True, ''), (bg.astype(float), image, True, 'clean'),
                (bg, np.full_like(image, np.nan), True, 'clean'),
                (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), True, 'empty'),
                (np.zeros((65, 3), np.float32), np.zeros((65, 3), np.float32), True, 'too many')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                CleanDisplayFamily(*args)
        for invalid in (np.zeros(3), np.zeros((1, 3), np.float32), np.full(3, -1, np.float32)):
            with self.subTest(query=invalid), self.assertRaises(ValueError):
                family().query(invalid)
