"""Forward-model recovery, material ambiguity and physically bounded estimates."""
import unittest

import cv2
import numpy as np

from cadence.inverse_drawing import (CompositeObservation, InverseConfig, _project,
                                     fit_drawing)


def observations(alpha=None, colors=None, *, backgrounds=(20., 80., 160., 220.), hidden=None,
                 noise=0., opacity_labels=False):
    alpha = np.full((6, 8), .4, np.float32) if alpha is None else alpha
    colors = np.full((*alpha.shape, 3), 70, np.float32) if colors is None else colors
    rng, result = np.random.default_rng(731), []
    for index, value in enumerate(backgrounds):
        background = np.full_like(colors, value)
        image = colors * alpha[..., None] + (1 - alpha[..., None]) * background
        image = np.clip(image + rng.normal(0, noise, image.shape), 0, 255)
        visible = np.ones(alpha.shape, bool) if hidden is None else ~hidden
        result.append(CompositeObservation(index, 'a', float(index), image, background, np.eye(3), visible,
                      visible & (alpha == 1) if opacity_labels else None,
                      visible & (alpha == 0) if opacity_labels else None))
    return result


class InverseDrawingTests(unittest.TestCase):
    def test_joint_color_and_partial_alpha_are_recovered_without_target_labels(self):
        source = observations()
        drawing = fit_drawing(source, (6, 8))
        np.testing.assert_allclose(drawing.alpha, .4, atol=1e-6)
        np.testing.assert_allclose(drawing.premultiplied, 28., atol=1e-4)
        self.assertTrue(drawing.supported.all())
        self.assertEqual(drawing.report['supplied_opacity_equations'], 0)
        self.assertTrue(drawing.report['solver']['converged'])
        for obs in source:
            sample = drawing.render(np.eye(3), (6, 8))
            prediction = sample.premultiplied + (1 - sample.alpha[..., None]) * obs.background
            np.testing.assert_allclose(prediction, obs.image, atol=2e-5)

    def test_transparent_and_opaque_boundaries_are_not_forced_to_partial_alpha(self):
        alpha = np.zeros((6, 8), np.float32)
        alpha[:, 2:5] = 1
        drawing = fit_drawing(observations(alpha), alpha.shape)
        np.testing.assert_allclose(drawing.alpha, alpha, atol=1e-6)
        np.testing.assert_allclose(drawing.premultiplied,
                                   np.repeat(70 * alpha[..., None], 3, axis=2), atol=1e-4)

    def test_hidden_is_not_confirmed_transparent(self):
        hidden = np.zeros((6, 8), bool)
        hidden[2:4, 3:5] = True
        drawing = fit_drawing(observations(hidden=hidden), hidden.shape)
        self.assertFalse(drawing.supported[hidden].any())
        self.assertTrue((drawing.observation_count[hidden] == 0).all())
        self.assertTrue(drawing.supported[~hidden].all())
        with self.assertRaises(ValueError):
            drawing.render(np.eye(3), hidden.shape)

    def test_constant_background_does_not_identify_opacity(self):
        drawing = fit_drawing(observations(backgrounds=(120.,) * 4), (6, 8))
        self.assertFalse(drawing.supported.any())
        self.assertTrue((drawing.information_ratio == 0).all())
        self.assertEqual(drawing.report['locally_ambiguous_pixels'], 48)

    def test_unknown_crop_exterior_cannot_enter_fit_as_transparency(self):
        matrix = np.array([[1, 0, .5], [0, 1, 0], [0, 0, 1]], float)
        source = []
        for index, value in enumerate((20., 80., 160., 220.)):
            background = np.full((1, 2, 3), value, np.float32)
            image = 40 + .7 * background
            source.append(CompositeObservation(index, 'crop', float(index), image, background,
                                               matrix, np.ones((1, 2), bool)))
        with self.assertRaises(ValueError):
            fit_drawing(source, (1, 1), outside_known=False)
        declared_complete = fit_drawing(source, (1, 1), outside_known=True)
        np.testing.assert_allclose(declared_complete.alpha, .6, atol=1e-6)
        np.testing.assert_allclose(declared_complete.premultiplied, 80, atol=1e-4)

    def test_explicit_opaque_labels_can_resolve_constant_background(self):
        alpha = np.ones((6, 8), np.float32)
        drawing = fit_drawing(observations(alpha, backgrounds=(120.,) * 4, opacity_labels=True), alpha.shape)
        np.testing.assert_allclose(drawing.alpha, alpha, atol=1e-6)
        np.testing.assert_allclose(drawing.premultiplied, 70, atol=1e-4)
        self.assertTrue(drawing.supported.all())

    def test_repeated_half_pixel_phases_do_not_prove_global_recovery(self):
        source = []
        matrix = np.array([[1, 0, -.5], [0, 1, 0], [0, 0, 1]], float)
        for index, value in enumerate((20., 40., 80., 110., 140., 170., 200., 220.)):
            below = np.full((1, 1, 3), value, np.float32)
            image = np.array([[[80., 80., 75.]]], np.float32) + .5 * below
            source.append(CompositeObservation(index, 'alias', float(index), image, below,
                                               matrix, np.ones((1, 1), bool)))
        drawing = fit_drawing(source, (1, 2), outside_known=True)
        self.assertTrue(drawing.supported.all())
        self.assertEqual(drawing.report['global_observability']['status'], 'rank_deficient')
        self.assertEqual(drawing.report['global_observability']['numerical_rank'], 4)
        self.assertTrue(drawing.report['solver']['converged'])
        with self.assertRaises(ValueError):
            drawing.render(np.eye(3), (1, 2))

    def test_noisy_solution_obeys_premultiplied_color_bounds(self):
        alpha = np.zeros((6, 8), np.float32)
        alpha[:, 1:6] = 1
        drawing = fit_drawing(observations(alpha, noise=2), alpha.shape)
        self.assertGreaterEqual(float(drawing.alpha.min()), 0)
        self.assertLessEqual(float(drawing.alpha.max()), 1)
        self.assertGreaterEqual(float(drawing.premultiplied.min()), 0)
        self.assertTrue(np.all(drawing.premultiplied <= 255 * drawing.alpha[..., None] + 1e-5))

    def test_supplied_arrays_and_fitted_assets_are_owned_immutable(self):
        image = np.full((6, 8, 3), 20, np.float32)
        obs = CompositeObservation(0, 'a', 0., image, image, np.eye(3), np.ones((6, 8), bool))
        image[:] = 80
        self.assertTrue((obs.image == 20).all())
        drawing = fit_drawing(observations(), (6, 8))
        for array in (obs.image, obs.background, obs.unoccluded, obs.local_to_screen,
                      drawing.alpha, drawing.premultiplied, drawing.supported):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_minimum_views_and_unknown_exterior_are_explicit(self):
        drawing = fit_drawing(observations(), (6, 8), config=InverseConfig(minimum_views=5))
        self.assertFalse(drawing.supported.any())
        drawing = fit_drawing(observations(), (6, 8))
        move = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]], float)
        self.assertFalse(drawing.render(move, (6, 8), require_complete=False).supported[:, :2].any())
        complete = fit_drawing(observations(), (6, 8), outside_known=True)
        sample = complete.render(move, (6, 8))
        self.assertTrue(sample.supported.all())
        self.assertTrue((sample.alpha[:, :2] == 0).all())

    def test_render_matches_a_single_direct_canonical_warp(self):
        drawing = fit_drawing(observations(), (6, 8), outside_known=True)
        move = np.array([[1, .03, .35], [-.02, 1, -.4], [0, 0, 1]], float)
        sample = drawing.render(move, (6, 8), require_complete=False)
        np.testing.assert_array_equal(sample.premultiplied,
                                      cv2.warpAffine(drawing.premultiplied, move[:2], (8, 6)))
        np.testing.assert_array_equal(sample.alpha, cv2.warpAffine(drawing.alpha, move[:2], (8, 6)))

    def test_projection_agrees_with_independent_scalar_search(self):
        rng, center = np.random.default_rng(19), np.array([.2, .45, .7])
        values, weights = rng.normal(size=(4, 12)), rng.uniform(.1, 5, (4, 12))
        actual = _project(values, weights, center).reshape(4, -1)
        grid = np.linspace(0, 1, 20001)
        for index in range(values.shape[1]):
            clipped = np.clip(values[:3, index, None], -center[:, None] * grid,
                              (1 - center[:, None]) * grid)
            cost = (weights[:3, index, None] * (clipped - values[:3, index, None]) ** 2).sum(axis=0)
            cost += weights[3, index] * (grid - values[3, index]) ** 2
            self.assertAlmostEqual(actual[3, index], grid[np.argmin(cost)], delta=1e-4)

    def test_duplicate_sources_mixed_art_and_no_visibility_refuse(self):
        source = observations()
        with self.assertRaises(ValueError):
            fit_drawing([source[0], source[0]], (6, 8))
        other = CompositeObservation(5, 'b', 5., source[0].image, source[0].background,
                                     np.eye(3), source[0].unoccluded)
        with self.assertRaises(ValueError):
            fit_drawing([source[0], other], (6, 8))
        with self.assertRaises(ValueError):
            fit_drawing(observations(hidden=np.ones((6, 8), bool)), (6, 8))

    def test_invalid_configuration_and_opacity_support_refuse(self):
        for kwargs in ({'iterations': 0}, {'rho': 0}, {'tolerance': float('nan')},
                       {'local_information_ratio': 1}, {'minimum_views': True}):
            with self.assertRaises(ValueError):
                InverseConfig(**kwargs)
        image, mask = np.zeros((6, 8, 3)), np.ones((6, 8), bool)
        with self.assertRaises(ValueError):
            CompositeObservation(0, 'a', 0, image, image, np.eye(3), mask, mask, mask)
        with self.assertRaises(ValueError):
            CompositeObservation(0, 'a', 0, image, image, np.eye(3), ~mask, mask)


if __name__ == '__main__':
    unittest.main()
