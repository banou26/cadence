"""Independent fixture checks; these do not assert recovery is implemented."""
from dataclasses import fields, replace
import unittest

import cv2
import numpy as np

from eval.decomposition_fixture import (DecompositionObservations, SUPPORT_PROVENANCE,
                                        make_decomposition_suite)


class DecompositionFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case.name: case for case in make_decomposition_suite()}

    def test_recovery_inputs_exclude_clean_art_alpha_and_oracle(self):
        expected = ['frames', 'times', 'local_to_screen', 'visible_opaque',
                    'confirmed_transparent', 'drawing_ids', 'local_shape', 'support_provenance']
        self.assertEqual([field.name for field in fields(DecompositionObservations)], expected)
        for case in self.cases.values():
            observations = case.observations
            self.assertEqual(observations.support_provenance, SUPPORT_PROVENANCE)
            self.assertFalse(hasattr(observations, 'truth'))
            self.assertFalse(hasattr(observations, 'alpha'))
            self.assertFalse(hasattr(observations, 'art'))
            self.assertEqual(observations.frames.dtype, np.float32)
            self.assertEqual(observations.frames.shape, (49, 128, 176, 3))
            self.assertEqual(observations.times[-1], 2.)
            self.assertFalse(observations.frames.flags.writeable)
            self.assertFalse(observations.visible_opaque.flags.writeable)
            self.assertFalse(observations.local_to_screen.flags.writeable)

    def test_supplied_geometry_and_support_are_not_automatic_inference(self):
        for case in self.cases.values():
            observations = case.observations
            self.assertIn('not automatic inference', observations.support_provenance)
            for index in (0, 7, 25, 48):
                time = observations.times[index]
                opaque, transparent = case.truth.screen_support(time)
                np.testing.assert_array_equal(observations.visible_opaque[index], opaque)
                np.testing.assert_array_equal(observations.confirmed_transparent[index], transparent)
                np.testing.assert_array_equal(observations.local_to_screen[index],
                                              case.truth.local_to_screen(time))

    def test_every_observation_pixel_has_exactly_one_evidence_state(self):
        for case in self.cases.values():
            observations = case.observations
            states = (observations.visible_opaque.astype(int)
                      + observations.confirmed_transparent.astype(int) + observations.unknown.astype(int))
            np.testing.assert_array_equal(states, 1)
            self.assertGreater(observations.visible_opaque.sum(), 1000)
            self.assertGreater(observations.confirmed_transparent.sum(), 1000)
            self.assertGreater(observations.unknown.sum(), 1000)

    def test_occlusion_outside_canvas_and_partial_alpha_are_unknown_not_transparent(self):
        case = self.cases['subpixel_rotation']
        observations = case.observations
        counts = np.zeros(3, int)
        for index, time in enumerate(observations.times):
            layers = case.truth.layers_at(time)
            domain = cv2.warpAffine(np.ones(observations.local_shape, np.float32),
                                    layers.local_to_screen[:2], (176, 128), flags=cv2.INTER_LINEAR)
            selectors = [layers.occluder_alpha > 0, domain < 1 - 1e-7,
                         (layers.target_alpha > 0) & (layers.target_alpha < 1)]
            for kind, selected in enumerate(selectors):
                counts[kind] += selected.sum()
                self.assertTrue(observations.unknown[index][selected].all())
        self.assertTrue(np.all(counts > 100))

    def test_integer_source_known_opaque_pixels_are_exact_original_art_not_occluder_color(self):
        case = self.cases['integer_exact']
        for index, time in enumerate(case.observations.times):
            observations = case.observations
            matrix = observations.local_to_screen[index]
            np.testing.assert_array_equal(matrix[:2, :2], np.eye(2))
            np.testing.assert_array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))
            y, x = np.nonzero(observations.visible_opaque[index])
            local_x, local_y = x - int(matrix[0, 2]), y - int(matrix[1, 2])
            identity = observations.drawing_ids[index]
            np.testing.assert_array_equal(observations.frames[index, y, x],
                                          case.truth.art[identity][local_y, local_x])
            np.testing.assert_array_equal(observations.frames[index], case.truth.render(time))

    def test_background_and_front_occluder_have_independent_original_colors(self):
        case = self.cases['integer_exact']
        layers = case.truth.layers_at(0.)
        frame = case.observations.frames[0]
        transparent = case.observations.confirmed_transparent[0]
        np.testing.assert_array_equal(frame[transparent], layers.background[transparent])
        occluded = layers.occluder_alpha == 1
        np.testing.assert_array_equal(frame[occluded], layers.occluder_premultiplied[occluded])
        self.assertGreater(float(layers.background.std()), 5.)
        self.assertGreater(np.abs(frame[occluded].mean(axis=0) - frame[transparent].mean(axis=0)).max(), 70.)

    def test_interleaved_different_drawings_keep_fixed_local_coordinates(self):
        case = self.cases['integer_exact']
        observations, truth = case.observations, case.truth
        self.assertEqual(observations.drawing_ids[:7], ('a',) * 6 + ('b',))
        self.assertEqual(observations.drawing_ids[12], 'a')
        self.assertGreater(np.abs(truth.art['a'] - truth.art['b']).sum(), 10000)
        self.assertGreater(np.count_nonzero(truth.alpha['a'] != truth.alpha['b']), 200)
        self.assertGreater(np.count_nonzero(truth.alpha['a'] != np.fliplr(truth.alpha['a'])), 500)
        for identity in ('a', 'b'):
            subset = observations.for_drawing(identity)
            self.assertEqual(set(subset.drawing_ids), {identity})
            self.assertEqual(subset.local_shape, (80, 88))
            self.assertTrue(np.all(np.diff(subset.times) > 0))
        with self.assertRaises(ValueError):
            observations.for_drawing('absent')

    def test_crop_changes_do_not_change_the_canonical_origin(self):
        case = self.cases['integer_exact']
        matrices = case.observations.local_to_screen
        self.assertLess(matrices[0, 0, 2], 0)
        self.assertGreater(matrices[-1, 0, 2] + 88, 176)
        self.assertTrue(np.all(np.diff(matrices[:, 0, 2]) == 3))
        self.assertGreater(len(set(case.observations.visible_opaque.sum(axis=(1, 2)))), 8)

    def test_multi_view_exposes_one_pixel_staff_missing_from_initial_cutout(self):
        case = self.cases['integer_exact']
        observations, truth = case.observations, case.truth
        first = replace(observations, frames=observations.frames[:1], times=observations.times[:1],
                        local_to_screen=observations.local_to_screen[:1],
                        visible_opaque=observations.visible_opaque[:1],
                        confirmed_transparent=observations.confirmed_transparent[:1], drawing_ids=('a',))
        initial = truth.observed_opaque_local(first, 'a')
        combined = truth.observed_opaque_local(observations, 'a')
        thin = truth.thin_appendage['a']
        self.assertEqual(thin.sum(), 52)
        self.assertEqual(np.unique(np.nonzero(thin)[1]).size, 1)
        self.assertFalse(initial[thin].any())
        self.assertTrue(combined[thin].all())
        self.assertGreater((combined & ~initial).sum(), 300)

    def test_never_observed_foreground_is_an_explicit_refusal_denominator(self):
        for case in self.cases.values():
            for identity in ('a', 'b'):
                never = case.truth.never_observed_foreground[identity]
                self.assertEqual(never.sum(), 30)
                self.assertTrue((case.truth.alpha[identity][never] == 1).all())
                coverage = case.truth.observed_opaque_local(case.observations, identity)
                self.assertFalse(coverage[never].any())
                self.assertGreater(coverage.sum(), 300)

    def test_fractional_oracle_is_independent_direct_premultiplied_compositing(self):
        case = self.cases['subpixel_rotation']
        time = .137
        self.assertFalse(np.isclose(case.observations.times, time).any())
        layers = case.truth.layers_at(time)
        matrix = case.truth.local_to_screen(time)
        identity = case.truth.drawing_id_at(time)
        alpha = cv2.warpAffine(case.truth.alpha[identity], matrix[:2], (176, 128), flags=cv2.INTER_LINEAR)
        premultiplied = cv2.warpAffine(case.truth.art[identity] * case.truth.alpha[identity][..., None],
                                      matrix[:2], (176, 128), flags=cv2.INTER_LINEAR)
        independent = premultiplied + (1 - alpha[..., None]) * layers.background
        independent = layers.occluder_premultiplied + (1 - layers.occluder_alpha[..., None]) * independent
        np.testing.assert_array_equal(case.truth.render(time), independent)
        self.assertGreater(abs(matrix[1, 0]), .01)
        self.assertGreater(((alpha > 0) & (alpha < 1)).sum(), 50)
        self.assertFalse(np.array_equal(case.truth.render(time), case.truth.render(3 / 24)))

    def test_correlated_grain_changes_only_observations_and_is_deterministic(self):
        clean, noisy = self.cases['integer_exact'], self.cases['correlated_noise']
        residual = noisy.observations.frames - clean.observations.frames
        self.assertGreater(residual.std(), 1.)
        temporal = np.corrcoef(residual[:-1, :, :, 0].ravel(), residual[1:, :, :, 0].ravel())[0, 1]
        spatial = np.corrcoef(residual[:, :, :-1, 0].ravel(), residual[:, :, 1:, 0].ravel())[0, 1]
        self.assertGreater(temporal, .65)
        self.assertGreater(spatial, .4)
        for index in (0, 11, 48):
            np.testing.assert_array_equal(noisy.truth.render(index / 24), clean.truth.render(index / 24))
        np.testing.assert_array_equal(noisy.observations.visible_opaque, clean.observations.visible_opaque)
        rerun = {case.name: case for case in make_decomposition_suite()}
        for name, case in self.cases.items():
            np.testing.assert_array_equal(case.observations.frames, rerun[name].observations.frames)

    def test_invalid_support_geometry_or_observation_values_are_rejected(self):
        observations = self.cases['integer_exact'].observations
        for changes in ({'frames': observations.frames * np.nan},
                        {'times': np.zeros(49)},
                        {'visible_opaque': observations.visible_opaque.astype(np.float32)},
                        {'confirmed_transparent': observations.visible_opaque},
                        {'drawing_ids': ('a',)}, {'local_shape': (80, 0)},
                        {'support_provenance': 'automatically recovered'}):
            with self.subTest(changes=tuple(changes)):
                with self.assertRaises(ValueError):
                    replace(observations, **changes)
        matrix = observations.local_to_screen.copy()
        matrix[0, 0] = 0
        with self.assertRaises(ValueError):
            replace(observations, local_to_screen=matrix)
        for time in (-.1, 2.1, np.nan):
            with self.assertRaises(ValueError):
                self.cases['integer_exact'].truth.render(time)


if __name__ == '__main__':
    unittest.main()
