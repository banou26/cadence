"""Independent checks of supplied inputs, latent features and controlled nuisance."""
import ast
from dataclasses import fields, replace
from pathlib import Path
import unittest

import numpy as np

from eval.color_line_fixture import (ColorLineObservation, HELDOUT_IDS, LOCAL_SHAPE,
                                     SCREEN_SHAPE, SOURCE_IDS, color_line_cases,
                                     make_color_line_case)


def _local(observation, value):
    tx, ty = observation.local_to_screen[:2, 2].astype(int)
    return value[ty:ty + LOCAL_SHAPE[0], tx:tx + LOCAL_SHAPE[1]]


class ColorLineFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = make_color_line_case()

    def test_fixture_imports_no_algorithm_or_old_fixture(self):
        tree = ast.parse(Path('eval/color_line_fixture.py').read_text())
        modules = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        modules += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names]
        self.assertEqual(set(modules), {'dataclasses', 'types', 'typing', 'numpy'})

    def test_fixed_split_does_not_expose_truth_to_training(self):
        case = self.clean
        self.assertEqual(case.heldout.source_ids, HELDOUT_IDS)
        self.assertEqual(len(case.training.observations), 9)
        self.assertEqual(set(case.training.source_ids) | set(case.heldout.source_ids), set(SOURCE_IDS))
        self.assertFalse(set(case.training.source_ids) & set(case.heldout.source_ids))
        self.assertFalse(hasattr(case.training, 'truth'))
        self.assertFalse(hasattr(case.training, 'heldout'))
        self.assertEqual([f.name for f in fields(ColorLineObservation)],
                         ['source_id', 'drawing_id', 'time', 'image', 'background',
                          'local_to_screen', 'unoccluded', 'known_opaque', 'known_transparent'])
        for observation in case.training.observations + case.heldout.observations:
            self.assertIsNone(observation.known_opaque)
            self.assertIsNone(observation.known_transparent)
            self.assertEqual(observation.time, observation.source_id / 24)

    def test_observations_convert_to_production_contract_without_seeds(self):
        from cadence.inverse_drawing import CompositeObservation

        source = self.clean.training.observations[0]
        converted = CompositeObservation(**{field.name: getattr(source, field.name)
                                             for field in fields(source)})
        np.testing.assert_array_equal(converted.image, source.image)
        self.assertFalse(converted.known_opaque.any())
        self.assertFalse(converted.known_transparent.any())

    def test_integer_compositing_matches_every_clean_unoccluded_pixel(self):
        case = self.clean
        for observation in case.training.observations + case.heldout.observations:
            np.testing.assert_array_equal(observation.local_to_screen[:2, :2], np.eye(2))
            np.testing.assert_array_equal(observation.local_to_screen[:2, 2],
                                          np.rint(observation.local_to_screen[:2, 2]))
            self.assertEqual(observation.image.shape, (*SCREEN_SHAPE, 3))
            visible = _local(observation, observation.unoccluded)
            expected = case.truth.premultiplied + (1 - case.truth.alpha[..., None]) * _local(
                observation, observation.background)
            np.testing.assert_array_equal(expected[visible], _local(observation, observation.image)[visible])
            np.testing.assert_array_equal(observation.image, case.truth.clean_at_source(observation.source_id))

    def test_all_arrays_are_irreversibly_readonly_and_detached(self):
        case = self.clean
        observation = case.training.observations[0]
        arrays = [observation.image, observation.background, observation.local_to_screen,
                  observation.unoccluded, case.truth.alpha, case.truth.foreground,
                  case.truth.premultiplied, case.truth.clean_at_source(0), case.truth.grain_at_source(0)]
        arrays.extend(case.truth.regions.values())
        for array in arrays:
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(TypeError):
            case.truth.regions['new'] = np.ones(LOCAL_SHAPE, bool)
        mutable = observation.image.copy()
        cloned = replace(observation, image=mutable)
        mutable[:] = 0
        np.testing.assert_array_equal(cloned.image, observation.image)

    def test_flat_aa_and_touching_colors_have_correct_authored_material(self):
        truth = self.clean.truth
        self.assertTrue((truth.alpha[truth.regions['flat_opaque']] == 1).all())
        np.testing.assert_array_equal(np.unique(truth.alpha[truth.regions['flat_aa']]), [.25, .75])
        self.assertEqual(np.unique(truth.foreground[truth.regions['flat_material']], axis=0).shape[0], 1)
        line = truth.regions['touching_color_boundary']
        self.assertTrue((truth.alpha[line] == 1).all())
        self.assertEqual(np.unique(truth.foreground[line], axis=0).shape[0], 2)
        self.assertFalse((truth.regions['touching_left'] & truth.regions['touching_right']).any())

    def test_isolated_pixels_have_no_nearby_opaque_anchor(self):
        truth = self.clean.truth
        for name, alpha in (('isolated_opaque', 1), ('isolated_partial', .375)):
            mask = truth.regions[name]
            self.assertEqual(mask.sum(), 1)
            y, x = np.argwhere(mask)[0]
            self.assertEqual(truth.alpha[y, x], alpha)
            local = truth.alpha[y - 1:y + 2, x - 1:x + 2]
            self.assertEqual(np.count_nonzero(local), 1)

    def test_translucency_is_not_only_an_edge_and_texture_is_not_smoothed(self):
        truth = self.clean.truth
        for name, alpha, colors in (('translucent_flat', .375, 1),
                                     ('translucent_texture', .625, 18)):
            mask = truth.regions[name]
            self.assertTrue((truth.alpha[mask] == alpha).all())
            self.assertEqual(np.unique(truth.foreground[mask], axis=0).shape[0], colors)
            matching = np.any(np.all(truth.foreground[..., None, :] ==
                                     np.unique(truth.foreground[mask], axis=0), axis=-1), axis=-1)
            self.assertFalse(((truth.alpha == 1) & matching).any())
        self.assertEqual(np.count_nonzero(truth.regions['thin_partial_line']), 22)
        self.assertTrue((truth.alpha[truth.regions['thin_partial_line']] == .5).all())

    def test_similar_color_and_permanent_occlusion_remain_real_controls(self):
        case = self.clean
        visibility = np.zeros(LOCAL_SHAPE, np.int32)
        for observation in case.training.observations:
            visibility += _local(observation, observation.unoccluded)
            difference = np.abs(case.truth.foreground - _local(observation, observation.background))
            self.assertLess(difference[case.truth.regions['similar_color']].max(), 1.2)
        hidden = case.truth.regions['never_visible']
        self.assertTrue((case.truth.alpha[hidden] > 0).all())
        self.assertTrue((visibility[hidden] == 0).all())
        self.assertGreater(np.count_nonzero((visibility > 0) & (visibility < 9)), 0)

    def test_grain_controls_share_identical_art_geometry_background_and_visibility(self):
        clean = self.clean
        for mode in ('shared_bgr', 'independent_bgr'):
            case = make_color_line_case(noise=mode)
            for field in ('foreground', 'alpha', 'premultiplied'):
                np.testing.assert_array_equal(getattr(case.truth, field), getattr(clean.truth, field))
            for reference, noisy in zip(clean.training.observations, case.training.observations):
                for field in ('background', 'unoccluded', 'local_to_screen'):
                    np.testing.assert_array_equal(getattr(reference, field), getattr(noisy, field))
                np.testing.assert_array_equal(noisy.image, reference.image + case.truth.grain_at_source(noisy.source_id))
                self.assertGreater(noisy.image.min(), 0)
                self.assertLess(noisy.image.max(), 255)

    def test_grain_is_deterministic_channel_control_with_temporal_dependence(self):
        for mode in ('shared_bgr', 'independent_bgr'):
            first = make_color_line_case(noise=mode)
            repeated = make_color_line_case(noise=mode)
            grain = np.stack([first.truth.grain_at_source(i) for i in SOURCE_IDS])
            np.testing.assert_array_equal(grain[4], repeated.truth.grain_at_source(4))
            channels = grain.reshape(-1, 3)
            covariance = np.cov(channels, rowvar=False)
            self.assertTrue(np.all((np.diag(covariance) > 2.0) & (np.diag(covariance) < 2.5)))
            if mode == 'shared_bgr':
                np.testing.assert_array_equal(grain[..., 0], grain[..., 1])
                np.testing.assert_array_equal(grain[..., 0], grain[..., 2])
            else:
                self.assertLess(np.abs(covariance - np.diag(np.diag(covariance))).max(), .15)
            temporal = np.corrcoef(grain[0, ..., 0].ravel(), grain[1, ..., 0].ravel())[0, 1]
            spatial = np.corrcoef(grain[0, :, :-1, 0].ravel(), grain[0, :, 1:, 0].ravel())[0, 1]
            self.assertGreater(temporal, .25)
            self.assertLess(temporal, .5)
            self.assertGreater(spatial, .55)

    def test_weak_and_constant_backgrounds_expose_alpha_ambiguity(self):
        variations = {}
        for mode in ('varying', 'weak', 'constant'):
            case = make_color_line_case(background=mode)
            samples = np.stack([_local(o, o.background)[8, 8] for o in case.training.observations])
            variations[mode] = np.square(samples - samples.mean(axis=0)).sum()
        self.assertGreater(variations['varying'], 1000)
        self.assertGreater(variations['weak'], 0)
        self.assertLess(variations['weak'], 1)
        self.assertEqual(variations['constant'], 0)
        case = make_color_line_case(background='constant')
        observation = case.training.observations[0]
        y, x = 25, 20
        background = _local(observation, observation.background)[y, x]
        original = case.truth.premultiplied[y, x] + (1 - case.truth.alpha[y, x]) * background
        alternative_alpha = .75
        alternative_p = original - (1 - alternative_alpha) * background
        self.assertTrue(np.all((alternative_p >= 0) & (alternative_p <= 255 * alternative_alpha)))
        np.testing.assert_array_equal(alternative_p + (1 - alternative_alpha) * background, original)
        self.assertNotEqual(alternative_alpha, case.truth.alpha[y, x])

    def test_suite_is_fixed_and_invalid_controls_are_rejected(self):
        self.assertEqual(len(color_line_cases()), 6)
        for kwargs in ({'noise': 'unknown'}, {'background': 'unknown'}):
            with self.assertRaises(ValueError):
                make_color_line_case(**kwargs)
        for index in (-1, 12, True, .5):
            with self.assertRaises(ValueError):
                self.clean.truth.clean_at_source(index)
        observation = self.clean.training.observations[0]
        matrix = observation.local_to_screen.copy()
        matrix[0, 2] += .5
        with self.assertRaises(ValueError):
            replace(observation, local_to_screen=matrix)
        with self.assertRaises(ValueError):
            replace(observation, known_opaque=np.ones(SCREEN_SHAPE, bool))


if __name__ == '__main__':
    unittest.main()
