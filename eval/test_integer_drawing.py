"""Exact integer specialization versus the general constrained forward solve."""
import gc
import json
import unittest
import weakref

import cv2
import numpy as np

from cadence.integer_drawing import _block_observability, fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig, fit_drawing


def fixture(*, noise=0., labels=False, constant=False, hidden=False):
    shape, screen_shape = (6, 8), (11, 14)
    alpha = np.zeros(shape, np.float32)
    alpha[1:5, 1:5] = .4
    alpha[2:4, 2:4] = 1
    alpha[3, 4:8] = 1  # A one-pixel appendage is not reduced or erased.
    y, x = np.indices(shape)
    color = np.stack((30 + x * 14, 60 + y * 17, 190 - x * 9), axis=2).astype(np.float32)
    premultiplied = color * alpha[..., None]
    covered = np.zeros(shape, np.float32)
    if hidden:
        covered[2:4, 2:4] = 1
    rng, result = np.random.default_rng(741), []
    for index, (dx, dy) in enumerate(((2, 2), (3, 2), (2, 3), (1, 2))):
        matrix = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)
        below = np.full((*screen_shape, 3), 120 if constant else (20, 80, 160, 220)[index], np.float32)
        p = cv2.warpAffine(premultiplied, matrix[:2], screen_shape[::-1])
        a = cv2.warpAffine(alpha, matrix[:2], screen_shape[::-1])
        visible = cv2.warpAffine(covered, matrix[:2], screen_shape[::-1]) == 0
        image = np.clip(p + (1 - a[..., None]) * below
                        + rng.normal(0, noise, p.shape), 0, 255).astype(np.float32)
        result.append(CompositeObservation(index, 'drawing', index / 24, image, below, matrix, visible,
                      visible & (a == 1) if labels else None, visible & (a == 0) if labels else None))
    return result, alpha, premultiplied, covered.astype(bool)


def objective(drawing, observations, opacity_weight=1.):
    total, equations = 0., 0
    for obs in observations:
        sample = drawing.render(obs.local_to_screen, obs.image.shape[:2], require_complete=False)
        domain = cv2.warpAffine(np.ones(drawing.alpha.shape, np.float32), obs.local_to_screen[:2],
                                obs.image.shape[1::-1]) > 0
        visible = domain & obs.unoccluded
        residual = (sample.premultiplied.astype(np.float64)
                    + (1 - sample.alpha[..., None].astype(np.float64)) * obs.background - obs.image) / 255
        total += float(np.sum(residual[visible] ** 2))
        equations += 3 * int(visible.sum())
        labels = visible & (obs.known_opaque | obs.known_transparent)
        total += float(np.sum((opacity_weight * (sample.alpha[labels] - obs.known_opaque[labels])) ** 2))
        equations += int(labels.sum())
    return total, equations


class IntegerDrawingTests(unittest.TestCase):
    def test_clean_matches_general_solver_and_keeps_one_pixel_appendage(self):
        source, alpha, premultiplied, _ = fixture()
        result = fit_integer_drawing(iter(source), alpha.shape, outside_known=True)
        general = fit_drawing(source, alpha.shape, outside_known=True)
        np.testing.assert_allclose(result.alpha, alpha, atol=2e-7)
        np.testing.assert_allclose(result.premultiplied, premultiplied, atol=5e-5)
        np.testing.assert_allclose(result.alpha, general.alpha, atol=2e-6)
        np.testing.assert_allclose(result.premultiplied, general.premultiplied, atol=1e-3)
        np.testing.assert_array_equal(result.supported, general.supported)
        self.assertTrue(result.supported[3, 4:8].all())
        self.assertEqual(result.report['global_observability']['status'], 'full_rank')
        self.assertTrue(result.report['solver']['converged'])
        self.assertIsNone(result.report['solver']['equation_maximum'])
        json.dumps(result.report, allow_nan=False)

    def test_noisy_and_opacity_labeled_objective_matches_general_minimum(self):
        for labels in (False, True):
            with self.subTest(labels=labels):
                source, alpha, _, _ = fixture(noise=1.7, labels=labels)
                config = InverseConfig(opacity_weight=2.)
                result = fit_integer_drawing(source, alpha.shape, config=config, outside_known=True)
                general = fit_drawing(source, alpha.shape, config=config, outside_known=True)
                fast_loss, equations = objective(result, source, config.opacity_weight)
                general_loss, _ = objective(general, source, config.opacity_weight)
                self.assertAlmostEqual(fast_loss, general_loss, delta=2e-7)
                self.assertAlmostEqual(fast_loss, result.report['solver']['equation_squared_error'], delta=2e-7)
                self.assertEqual(equations, result.report['equations'])
                self.assertGreaterEqual(float(result.alpha.min()), 0)
                self.assertLessEqual(float(result.alpha.max()), 1)
                self.assertTrue(np.all(result.premultiplied >= 0))
                self.assertTrue(np.all(result.premultiplied <= 255 * result.alpha[..., None] + 2e-5))

    def test_occluded_and_never_observed_remain_unsupported(self):
        source, alpha, _, hidden = fixture(hidden=True)
        result = fit_integer_drawing(source, alpha.shape)
        general = fit_drawing(source, alpha.shape)
        np.testing.assert_array_equal(result.observation_count, general.observation_count)
        np.testing.assert_array_equal(result.supported, general.supported)
        self.assertFalse(result.supported[hidden].any())
        self.assertTrue((result.observation_count[hidden] == 0).all())
        self.assertEqual(result.report['global_observability']['inactive_size'], 4 * int(hidden.sum()))
        with self.assertRaises(ValueError):
            result.render(np.eye(3), alpha.shape)

    def test_constant_background_retains_zero_opacity_direction(self):
        source, alpha, _, _ = fixture(constant=True)
        result = fit_integer_drawing(source, alpha.shape, outside_known=True)
        general = fit_drawing(source, alpha.shape, outside_known=True)
        self.assertFalse(result.supported.any())
        self.assertEqual(result.report['global_observability']['status'], 'rank_deficient')
        self.assertEqual(result.report['global_observability']['numerical_rank'], 3 * alpha.size)
        self.assertTrue(result.report['global_observability']['zero_alpha_columns_retained'])
        self.assertAlmostEqual(objective(result, source)[0], objective(general, source)[0], delta=1e-9)

    def test_optional_labels_resolve_constant_background_where_supplied(self):
        source, alpha, _, _ = fixture(constant=True, labels=True)
        result = fit_integer_drawing(source, alpha.shape)
        general = fit_drawing(source, alpha.shape)
        np.testing.assert_array_equal(result.supported, general.supported)
        self.assertTrue(result.supported[(alpha == 0) | (alpha == 1)].all())
        self.assertFalse(result.supported[(alpha > 0) & (alpha < 1)].any())
        self.assertAlmostEqual(objective(result, source)[0], objective(general, source)[0], delta=1e-8)

    def test_single_pass_does_not_retain_observation_objects(self):
        released = []

        def stream():
            for index, value in enumerate((20., 80., 160., 220.)):
                background = np.full((4, 7, 3), value, np.float32)
                item = CompositeObservation(index, 'stream', index / 24, 35 + .5 * background,
                                            background, np.eye(3), np.ones((4, 7), bool))
                reference = weakref.ref(item)
                yield item
                del item
                gc.collect()
                released.append(reference() is None)

        result = fit_integer_drawing(stream(), (4, 7))
        self.assertEqual(released, [True] * 4)
        self.assertEqual(result.report['solver']['retained_source_images'], 0)
        self.assertEqual(result.report['source_ids'], [0, 1, 2, 3])
        np.testing.assert_allclose(result.alpha, .5, atol=2e-7)
        np.testing.assert_allclose(result.premultiplied, 35., atol=2e-5)

    def test_negative_translation_crops_without_wrapping_or_filling_unknowns(self):
        shape = (2, 3)
        alpha = np.full(shape, .5, np.float32)
        p = np.full((*shape, 3), 35., np.float32)
        matrix = np.array([[1, 0, -1], [0, 1, 0], [0, 0, 1]], float)
        source = []
        for index, value in enumerate((20., 80., 160., 220.)):
            below = np.full((2, 2, 3), value, np.float32)
            image = cv2.warpAffine(p, matrix[:2], (2, 2)) + .5 * below
            source.append(CompositeObservation(index, 'crop', index, image, below, matrix,
                                              np.ones((2, 2), bool)))
        result = fit_integer_drawing(source, shape)
        self.assertFalse(result.supported[:, 0].any())
        self.assertTrue(result.supported[:, 1:].all())
        self.assertTrue((result.observation_count[:, 0] == 0).all())
        self.assertTrue((result.observation_count[:, 1:] == 4).all())
        np.testing.assert_allclose(result.alpha[:, 1:], alpha[:, 1:], atol=2e-7)
        np.testing.assert_allclose(result.premultiplied[:, 1:], p[:, 1:], atol=2e-5)

    def test_closed_form_block_rank_matches_independent_dense_spectrum(self):
        count = np.array([3, 4, 0])
        means = np.array([[.1, .3, .2], [.4, .1, .2], [0, 0, 0]])
        variance, labels = np.array([.01, 0, 0]), np.array([0, .5, 0])
        center = np.array([.2, .4, .6])
        report, _ = _block_observability(count, means, variance, labels, center)
        spectra = []
        for n, mean, var, label in zip(count[:2], means[:2], variance[:2], labels[:2]):
            block = np.diag([float(n)] * 3 + [var + n * np.sum((center - mean) ** 2) + label])
            block[:3, 3] = block[3, :3] = n * (center - mean)
            scales = np.sqrt(np.diag(block))
            spectra.extend(np.linalg.eigvalsh(block / scales[:, None] / scales[None, :]))
        self.assertAlmostEqual(report['minimum_eigenvalue'], min(spectra), places=13)
        self.assertAlmostEqual(report['maximum_eigenvalue'], max(spectra), places=13)
        self.assertEqual(report['numerical_rank'], 8)
        self.assertEqual(report['inactive_size'], 4)
        weak, _ = _block_observability(np.array([4]), np.full((1, 3), .2),
                                      np.array([1e-8]), np.zeros(1), np.full(3, .5))
        self.assertEqual(weak['status'], 'ill_conditioned')

    def test_minimum_views_and_bounded_iterations_are_not_bypassed(self):
        source, alpha, _, _ = fixture()
        insufficient = fit_integer_drawing(source, alpha.shape, config=InverseConfig(minimum_views=5))
        self.assertFalse(insufficient.supported.any())
        unfinished = fit_integer_drawing(source, alpha.shape, config=InverseConfig(iterations=1))
        self.assertFalse(unfinished.report['solver']['converged'])
        with self.assertRaises(ValueError):
            unfinished.render(np.eye(3), alpha.shape)

    def test_exactness_rejects_near_integer_and_all_nontranslation_affines(self):
        source, alpha, _, _ = fixture()
        original = source[0]
        matrices = []
        for value in (.5, np.nextafter(2., 3.), np.nextafter(-2., -3.)):
            matrix = np.eye(3)
            matrix[0, 2] = value
            matrices.append(matrix)
        for row, column, value in ((0, 0, np.nextafter(1., 2.)), (0, 1, 1e-15), (1, 0, .1), (1, 1, -1.)):
            matrix = np.eye(3)
            matrix[row, column] = value
            matrices.append(matrix)
        for matrix in matrices:
            with self.subTest(matrix=matrix), self.assertRaisesRegex(ValueError, 'exact integer'):
                bad = CompositeObservation(0, 'drawing', 0., original.image, original.background,
                                           matrix, original.unoccluded)
                fit_integer_drawing([bad], alpha.shape)

    def test_invalid_inputs_and_zero_overlap_refuse(self):
        source, alpha, _, _ = fixture()
        with self.assertRaises(ValueError):
            fit_integer_drawing([], alpha.shape)
        with self.assertRaises(ValueError):
            fit_integer_drawing([source[0], source[0]], alpha.shape)
        other = CompositeObservation(9, 'different', 1., source[0].image, source[0].background,
                                      np.eye(3), source[0].unoccluded)
        with self.assertRaises(ValueError):
            fit_integer_drawing([source[0], other], alpha.shape)
        for shape in ((0, 3), (3.2, 4), (True, 3), (3,), None, 5):
            with self.assertRaises(ValueError):
                fit_integer_drawing(source, shape)
        with self.assertRaises(ValueError):
            fit_integer_drawing(source, alpha.shape, outside_known=1)
        with self.assertRaises(ValueError):
            fit_integer_drawing([None], alpha.shape)
        empty = CompositeObservation(0, 'empty', 0., source[0].image, source[0].background,
                                      np.eye(3), np.zeros(source[0].unoccluded.shape, bool))
        with self.assertRaises(ValueError):
            fit_integer_drawing([empty], alpha.shape)


if __name__ == '__main__':
    unittest.main()
