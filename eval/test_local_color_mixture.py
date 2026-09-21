from fractions import Fraction
from dataclasses import fields
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_source_effective_color import history
from probes.contrast_linear_bounds import BoundedPolytope
from probes.local_color_mixture import ConditionalLocalColorMixture, PAINT_DEPTH
from probes.source_effective_color import contains_exact, ideal_errors


def exact(value):
    return Fraction.from_float(float(value))


def family(background, image, low, high=None, offsets=None, **changes):
    low = np.asarray(low, np.float64)
    kwargs = dict(background=np.asarray(background, np.float32), image=np.asarray(image, np.float32),
        basis_lower=low, basis_upper=low.copy() if high is None else np.asarray(high, np.float64),
        neighbor_offsets=np.array([[-1, 0], [1, 0], [0, -1], [0, 1]][:len(low)], np.int64)
            if offsets is None else np.asarray(offsets, np.int64),
        basis_provenance=tuple('independent synthetic interval '+str(i) for i in range(len(low))),
        source_provenance='complete visible same-art synthetic originals with jointly visible neighbors',
        clean_provenance='independent synthetic zero noise', paint_provenance='synthetic separate float32 paint depth<=128',
        clean_confirmed=True, complete_sources_confirmed=True, paint_recurrence_confirmed=True,
        basis_intervals_confirmed=True, local_basis_prior_assumed=True)
    return ConditionalLocalColorMixture(**dict(kwargs, **changes))


def point(model, p, beta, original_weights):
    weights = [Fraction() for _ in model.unique_lower]
    for group, value in zip(model.basis_group_ids, original_weights):
        weights[int(group)] += value if isinstance(value, Fraction) else exact(value)
    return tuple(exact(value) for value in p)+(exact(beta), *weights)


def native(p, beta, background):
    return np.clip(np.float32(p+np.float32(beta*background)), 0, 255)


class LocalColorMixtureTests(unittest.TestCase):
    def test_successive_multicolor_paints_share_one_weight_vector_and_transparency(self):
        backgrounds = np.array([[0]*3, [255]*3, [37, 83, 141]], np.float32)
        colors = np.array([[240, 0, 0], [0, 0, 240]], np.float64)
        images, _, p, alpha = history([.5, .5], colors, backgrounds)
        model = family(backgrounds, images, colors)
        witness = point(model, p, np.float32(1)-alpha, [Fraction(1, 4), Fraction(1, 2)])
        self.assertTrue(contains_exact(model.polytope, witness))
        result = model.compatibility(witness=witness, propose=False)
        self.assertTrue(result['continuous_outer_nonempty_verified'])
        self.assertEqual(result['ideal_p_error_exact'], str(Fraction(5, 1024)))
        self.assertEqual(result['ideal_beta_error_exact'], str(Fraction(385, 2**25)))
        self.assertEqual(model.polytope.matrix.shape[1], 6)
        # Independent per-channel weights could make magenta with full red and
        # blue. Shared weights plus the explicit total<=1 row forbid it.
        bad = point(model, [240, 0, 240], 0, [1, 1])
        self.assertFalse(contains_exact(model.polytope, bad))
        query = np.array([10, 125, 220], np.float32)
        bounds = model.query(query, witness=witness, propose=False)
        truth = native(p, np.float32(1)-alpha, query)
        self.assertTrue(np.all(bounds['lower'] <= truth))
        self.assertTrue(np.all(bounds['upper'] >= truth))

    def test_transparent_and_fractional_camouflage_stays_ambiguous(self):
        model = family([[64]*3, [64]*3], [[64]*3, [64]*3], [[64]*3])
        for alpha in (0., .5, 1.):
            witness = point(model, [64*alpha]*3, 1-alpha, [alpha])
            self.assertTrue(contains_exact(model.polytope, witness))
        transparent = point(model, [0]*3, 1, [0])
        result = model.query(np.full(3, 128, np.float32), witness=transparent, propose=False)
        self.assertTrue(np.all(result['lower'] <= 64))
        self.assertTrue(np.all(result['upper'] >= 128))
        self.assertFalse(result['conditional_display_singleton'])
        self.assertFalse(result['opacity_identified'])

    def test_absent_thin_material_can_produce_a_false_conditional_singleton(self):
        # True F80, alpha.5 over B100 produces90. An incomplete neighboring
        # F90 interval also permits opaque90, but query B200 then differs by50.
        model = family([[100]*3, [100]*3], [[90]*3, [90]*3], [[89.995]*3], [[90.005]*3])
        alternate = point(model, [90]*3, 0, [1])
        true = point(model, [40]*3, .5, [.5])
        self.assertTrue(contains_exact(model.polytope, alternate))
        self.assertFalse(contains_exact(model.polytope, true))
        result = model.query(np.full(3, 200, np.float32), witness=alternate, propose=False)
        self.assertTrue(result['conditional_display_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [90]*3)
        self.assertTrue(np.all(result['upper'] < 140))
        self.assertTrue(result['conditional_spatial_prior'])
        for name in ('local_basis_completeness_verified', 'source_only_recovery', 'native_admission',
                'stored_native_feasibility_verified', 'basis_interval_proofs_verified'):
            self.assertFalse(result[name])

    def test_full_float64_intervals_are_not_rounded_or_replaced_by_midpoints(self):
        low = np.array([[90., 110., 130.]], np.float64)
        high = np.nextafter(low, np.inf)
        model = family([[0]*3], [[90, 110, 130]], low, high)
        self.assertEqual(model.basis_lower.dtype, np.float64)
        self.assertEqual(model.basis_upper.tobytes(), high.tobytes())
        self.assertNotEqual(model.basis_lower.tobytes(), model.basis_upper.tobytes())
        rows = model.polytope.matrix[-8:-2]
        for channel in range(3):
            self.assertEqual(rows[2*channel, 4], low[0, channel])
            self.assertEqual(rows[2*channel+1, 4], -high[0, channel])

    def test_source_rows_and_signed_zero_are_retained_with_immutable_copies(self):
        background = np.array([[-0., 0., 10.], [-0., 0., 10.], [1., 2., 3.]], np.float32)
        image = np.full((3, 3), 90, np.float32)
        low, high = np.full((1, 3), 89.99), np.full((1, 3), 90.01)
        model = family(background, image, low, high)
        source = model.source_family.polytope
        np.testing.assert_array_equal(model.polytope.matrix[:len(source.rhs), :4], source.matrix)
        np.testing.assert_array_equal(model.polytope.rhs[:len(source.rhs)], source.rhs)
        self.assertEqual(model.background.tobytes(), background.tobytes())
        self.assertEqual(model.compatibility(propose=False)['source_count'], 3)
        background[:] = 5; image[:] = 3; low[:] = 7; high[:] = 8
        self.assertEqual(model.background[0, 0].view(np.uint32), 0x80000000)
        self.assertEqual(model.image[0, 0], 90)
        self.assertEqual(model.basis_lower[0, 0], 89.99)
        for value in (model.background, model.image, model.basis_lower, model.basis_upper,
                model.neighbor_offsets, model.unique_lower, model.unique_upper,
                model.basis_group_ids, model.polytope.matrix):
            with self.assertRaises(ValueError): value.setflags(write=True)

    def test_neighbor_permutation_and_exact_duplicate_boxes_compile_identical_models(self):
        low = np.array([[90, 60, 20], [20, 100, 140]], np.float64)
        high = low+.01
        first = family([[0]*3], [[30, 40, 40]], low, high)
        second = family([[0]*3], [[30, 40, 40]], low[::-1], high[::-1], offsets=[[0, 1], [0, -1]])
        duplicate = family([[0]*3], [[30, 40, 40]], low[[1, 0, 1]], high[[1, 0, 1]])
        for other in (second, duplicate):
            for name in ('matrix', 'rhs', 'lower', 'upper'):
                self.assertEqual(getattr(first.polytope, name).tobytes(), getattr(other.polytope, name).tobytes())
        self.assertEqual(len(duplicate.basis_provenance), 3)
        self.assertEqual(duplicate.basis_group_ids.tolist(), [0, 1, 0])
        self.assertEqual(duplicate.compatibility(propose=False)['unique_box_count'], 2)

    def test_native_over255_tiny_alpha_subnormals_and_endpoints_remain_contained(self):
        backgrounds = np.array([[-0., 0., 0.], [255, 128, 64]], np.float32)
        for coverage in (0., np.nextafter(np.float32(0), np.float32(1)), 2**-30, 2**-25, 1.):
            color = np.array([[255., 90., 1.]])
            images, _, p, alpha = history([coverage], color, backgrounds)
            model = family(backgrounds, images, color)
            witness = point(model, p, np.float32(1)-alpha, [exact(np.float32(coverage))])
            self.assertTrue(contains_exact(model.polytope, witness))
        coverage = np.float32(7.123803516151384e-05)
        images, _, p, alpha = history([1, coverage], [[255]*3, [255]*3], backgrounds)
        self.assertTrue((p > 255).all())
        model = family(backgrounds, images, [[255]*3])
        witness = point(model, p, np.float32(1)-alpha, [1])
        self.assertTrue(contains_exact(model.polytope, witness))
        self.assertTrue((model.polytope.upper[:3] > 255).all())
        result = model.query(np.zeros(3, np.float32), witness=witness, propose=False)
        self.assertTrue(result['conditional_display_singleton'])
        np.testing.assert_array_equal(result['rgb8'], [255]*3)

    def test_random_native_multicolor_histories_with_exact_weights_are_contained(self):
        rng = np.random.default_rng(4598)
        for depth in (1, 2, 9, 32, 128):
            basis = rng.uniform(0, 255, (4, 3)).astype(np.float32)
            indices = rng.integers(0, 4, depth)
            coverage = rng.uniform(0, .3, depth).astype(np.float32)
            backgrounds = rng.uniform(0, 255, (8, 3)).astype(np.float32)
            backgrounds[0] = 0; backgrounds[1] = 255
            images, _, p, alpha = history(coverage, basis[indices], backgrounds)
            weights = [Fraction() for _ in range(4)]
            for a, index in zip(coverage, indices):
                weights = [(1-exact(a))*value for value in weights]
                weights[index] += exact(a)
            low = np.maximum(0., basis.astype(np.float64)-.001)
            high = np.minimum(255., basis.astype(np.float64)+.001)
            model = family(backgrounds, images, low, high)
            witness = point(model, p, np.float32(1)-alpha, weights)
            self.assertTrue(contains_exact(model.polytope, witness))
            result = model.compatibility(witness=witness, propose=False)
            self.assertTrue(result['continuous_outer_nonempty_verified'])
            self.assertEqual(result['paint_depth'], 128)
        self.assertEqual(PAINT_DEPTH, 128)
        self.assertEqual(ideal_errors(PAINT_DEPTH)[0], Fraction(5, 1024))

    def test_malformed_boxes_stencils_contracts_and_unseen_targets_refuse(self):
        base = dict(background=np.zeros((1, 3), np.float32), image=np.full((1, 3), 90, np.float32),
            basis_lower=np.full((1, 3), 89., np.float64), basis_upper=np.full((1, 3), 91., np.float64),
            neighbor_offsets=np.array([[-1, 0]], np.int64))
        changes = [dict(basis_lower=np.zeros((0, 3), np.float64)),
            dict(basis_lower=np.zeros((5, 3), np.float64)), dict(basis_lower=np.zeros((1, 3), np.float32)),
            dict(basis_upper=np.full((1, 3), np.nan)), dict(basis_lower=np.full((1, 3), -1.)),
            dict(basis_upper=np.full((1, 3), 256.)), dict(basis_upper=np.full((1, 3), 88.)),
            dict(neighbor_offsets=np.array([[1, 1]], np.int64)), dict(neighbor_offsets=np.array([[2, 0]], np.int64)),
            dict(neighbor_offsets=np.array([[0, 0]], np.int64)), dict(neighbor_offsets=np.array([[-1., 0.]])),
            dict(background=np.zeros((0, 3), np.float32), image=np.zeros((0, 3), np.float32)),
            dict(background=np.zeros((65, 3), np.float32), image=np.zeros((65, 3), np.float32)),
            dict(background=np.zeros((1, 3), np.float64)), dict(source_provenance=''),
            dict(basis_provenance=('',)), dict(basis_provenance='single string')]
        for flag in ('clean_confirmed', 'complete_sources_confirmed', 'paint_recurrence_confirmed',
                'basis_intervals_confirmed', 'local_basis_prior_assumed'):
            changes.extend(({flag: False}, {flag: np.bool_(True)}))
        valid = family(base['background'], base['image'], base['basis_lower'], base['basis_upper'])
        arguments = {field.name: getattr(valid, field.name) for field in fields(valid) if field.init}
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                ConditionalLocalColorMixture(**dict(arguments, **change))

    def test_last_of64_source_rows_is_not_dropped_or_replaced_by_a_mean(self):
        backgrounds = np.zeros((64, 3), np.float32)
        images = np.full((64, 3), 90, np.float32)
        images[-1] = 91
        model = family(backgrounds, images, [[90]*3])
        witness = point(model, [90]*3, 0, [1])
        result = model.compatibility(witness=witness, propose=False)
        self.assertEqual(result['source_count'], 64)
        self.assertEqual(model.image[-1, 0], 91)
        self.assertFalse(result['continuous_outer_nonempty_verified'])
        self.assertFalse(result['exact_emptiness_proved'])

    def test_exact_witness_is_required_and_invalid_or_unsearched_is_not_empty(self):
        model = family([[0]*3], [[90]*3], [[90]*3])
        for result in (model.compatibility(propose=False),
                model.compatibility(witness=(Fraction(256),)*5, propose=False)):
            self.assertEqual(result['status'], 'conditional_nonemptiness_unknown')
            self.assertFalse(result['continuous_outer_nonempty_verified'])
            self.assertFalse(result['exact_emptiness_proved'])
        with self.assertRaises(ValueError): model.compatibility(witness=(90., 90., 90., 0., 1.))
        with self.assertRaises(ValueError): model.compatibility(witness=(Fraction(),)*4)
        with self.assertRaises(ValueError): model.compatibility(propose=1)
        # A real incompatible source pair must not be relabeled exact empty by
        # a numerical solver's infeasible status.
        inconsistent = family([[0]*3, [0]*3], [[0]*3, [1]*3], [[90]*3])
        result = inconsistent.compatibility()
        self.assertFalse(result['continuous_outer_nonempty_verified'])
        self.assertFalse(result['exact_emptiness_proved'])

    def test_proposal_solver_failure_malformed_output_and_tiny_violation_never_accept(self):
        model = family([[0]*3], [[90]*3], [[90]*3])
        good = np.array([90., 90., 90., 0., 1.])
        bad = good.copy(); bad[0] = np.nextafter(90., np.inf)
        results = [SimpleNamespace(status=2, success=False, message='numerically infeasible'),
            SimpleNamespace(status=1, success=False, message='limit'),
            SimpleNamespace(status=0, success=True, message='ok', x=bad),
            SimpleNamespace(status=0, success=True, message='ok', x=np.array([np.nan]*5)),
            SimpleNamespace(status=0, success=True, message='ok', x=np.zeros(4)), SimpleNamespace()]
        for proposal in results:
            with patch('probes.local_color_mixture.linprog', return_value=proposal):
                result = model.compatibility()
            self.assertFalse(result['continuous_outer_nonempty_verified'])
            self.assertFalse(result['exact_emptiness_proved'])
        with patch('probes.local_color_mixture.linprog', side_effect=RuntimeError('synthetic')):
            result = model.compatibility()
        self.assertEqual(result['witness_search']['status'], 'proposal_solver_exception')
        with patch('probes.local_color_mixture.linprog', return_value=SimpleNamespace(
                status=0, success=True, message='ok', x=good)):
            result = model.compatibility()
        self.assertTrue(result['continuous_outer_nonempty_verified'])
        self.assertEqual(result['witness_exact'], ['90', '90', '90', '0', '1'])

    def test_query_solver_failure_never_publishes_partial_or_singleton_bounds(self):
        model = family([[0]*3], [[90]*3], [[90]*3])
        witness = point(model, [90]*3, 0, [1])
        with patch('probes.contrast_linear_bounds.linprog', side_effect=RuntimeError('synthetic LP failure')):
            result = model.query(np.full(3, 200, np.float32), witness=witness, propose=False)
        self.assertTrue(result['continuous_outer_nonempty_verified'])
        self.assertEqual(result['status'], 'conditional_query_solver_failure')
        self.assertIsNone(result['lower']); self.assertIsNone(result['upper']); self.assertIsNone(result['rgb8'])
        self.assertFalse(result['conditional_display_singleton'])
        with patch('probes.contrast_linear_bounds.linprog', side_effect=AssertionError('no bound without witness')):
            result = model.query(np.full(3, 200, np.float32), propose=False)
        self.assertIsNone(result['family_bounds'])


if __name__ == '__main__':
    unittest.main()
