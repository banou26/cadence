"""Entry geometry and explicit single-source layer-control coverage checks."""
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
import unittest

import numpy as np

from eval.hd_drawing_fixture import _paste, make_hd_drawing_case
from eval.hd_entry_fixture import SOURCE_LAYER_PROVENANCE, make_hd_entry_case


class HDEntryFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = make_hd_entry_case(screen_shape=(216, 384))

    def test_native_source_geometry_starts_offscreen_and_enters_at_one_second(self):
        case = make_hd_entry_case()
        self.assertNotIn('truth', case.__dict__)
        self.assertEqual(case.local_shape, (680, 520))
        self.assertEqual(case.screen_shape, (1080, 1920))
        for index in case.source_ids:
            matrix = case.source_local_to_screen(index)
            np.testing.assert_array_equal(matrix[:2, :2], np.eye(2))
            np.testing.assert_array_equal(matrix[:2, 2], [-520 + 22 * index, 200])
        self.assertLess(case.source_local_to_screen(23)[0, 2], 0)
        self.assertGreaterEqual(case.source_local_to_screen(24)[0, 2], 0)
        self.assertLess(case.source_local_to_screen(24)[0, 2] + case.local_shape[1], case.screen_shape[1])
        self.assertNotIn('truth', case.__dict__)

    def test_original_fixture_hash_geometry_and_art_are_unchanged(self):
        self.assertEqual(sha256(Path('eval/hd_drawing_fixture.py').read_bytes()).hexdigest(),
                         'b1ca184d2fd21bc6f5f933d89d4b5895b2e38b4137b05c3e538811df40ceee49')
        old = make_hd_drawing_case(screen_shape=self.small.screen_shape)
        for index in old.source_ids:
            matrix = old.source_local_to_screen(index)
            np.testing.assert_array_equal(matrix[:2, 2], [40 + 4 * index, 40])
            self.assertEqual(matrix[1, 2], self.small.source_local_to_screen(index)[1, 2])
        for identity in old.drawing_ids:
            for name in ('alpha', 'premultiplied', 'thin_appendage'):
                np.testing.assert_array_equal(getattr(old.truth, name)[identity],
                                              getattr(self.small.truth, name)[identity])
        for time in (0., .625, 1.5, 2.):
            np.testing.assert_array_equal(old.truth.background_at(time), self.small.truth.background_at(time))
        for old_array, new_array in zip(old.truth._occluder, self.small.truth._occluder):
            np.testing.assert_array_equal(old_array, new_array)
        np.testing.assert_array_equal(old.truth.grain_at_source(11), self.small.truth.grain_at_source(11))

    def test_source_zero_has_no_target_pixels_or_supplied_crop(self):
        case = self.small
        layers = case.truth.layers_at(0.)
        self.assertFalse(layers.target_alpha.any())
        self.assertFalse(layers.target_premultiplied.any())
        observation = case.source_observation(0)
        expected = layers.occluder_premultiplied + (1 - layers.occluder_alpha[..., None]) * layers.background
        np.testing.assert_array_equal(observation.image, expected)
        crop = case.source_layer_crop(0)
        self.assertFalse(crop.supported.any())
        self.assertFalse(crop.premultiplied.any())
        self.assertFalse(crop.alpha.any())
        self.assertFalse(crop.observation_count.any())
        self.assertEqual(crop.report['viewport_pixels'], 0)
        self.assertIsNone(crop.report['canonical_viewport_bounds_xyxy'])

    def test_crop_is_exactly_viewport_and_unoccluded_not_full_canonical_art(self):
        case = self.small
        h, w = case.local_shape
        for index in (1, 5, 12, 24, 30, 48):
            crop = case.source_layer_crop(index)
            observation = case.source_observation(index)
            tx, ty = observation.local_to_screen[:2, 2].astype(int)
            yy, xx = np.indices(case.local_shape)
            sx, sy = xx + tx, yy + ty
            viewport = (sx >= 0) & (sx < case.screen_shape[1]) & (sy >= 0) & (sy < case.screen_shape[0])
            expected = np.zeros(case.local_shape, bool)
            expected[viewport] = observation.unoccluded[sy[viewport], sx[viewport]]
            np.testing.assert_array_equal(crop.supported, expected)
            np.testing.assert_array_equal(crop.observation_count, expected.astype(np.uint16))
            for name in ('premultiplied', 'alpha'):
                reference = getattr(case.truth, name)[observation.drawing_id]
                actual = getattr(crop, name)
                np.testing.assert_array_equal(actual[expected], reference[expected])
                self.assertFalse(actual[~expected].any())
            self.assertEqual(crop.report['viewport_pixels'], int(viewport.sum()))
            self.assertEqual(crop.report['front_occluded_pixels'], int((viewport & ~expected).sum()))
            self.assertEqual(crop.report['offscreen_pixels'], h * w - int(viewport.sum()))
            self.assertEqual(crop.report['unsupported_pixels'], int((~expected).sum()))

    def test_crop_values_are_immutable_and_do_not_claim_inverse_recovery(self):
        crop = self.small.source_layer_crop(12)
        for name in ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'):
            with self.assertRaises(ValueError):
                getattr(crop, name).setflags(write=True)
        self.assertTrue(crop.outside_known)
        self.assertEqual(crop.report['provenance'], SOURCE_LAYER_PROVENANCE)
        self.assertFalse(crop.report['solver']['converged'])
        self.assertEqual(crop.report['global_observability']['status'], 'not_assessed_supplied_rgba')
        self.assertFalse(crop.information_ratio.any())
        self.assertEqual(crop.report['source_ids'], [12])
        with self.assertRaises(ValueError):
            crop.render(np.eye(3), self.small.local_shape)

    def test_later_same_art_can_supply_new_pixels_without_changing_old_crop(self):
        early = self.small.source_layer_crop(2)
        saved = early.premultiplied.tobytes(), early.alpha.tobytes(), early.supported.tobytes()
        later = self.small.source_layer_crop(26)
        self.assertEqual(early.drawing_id, later.drawing_id)
        new_material = later.supported & ~early.supported & (later.alpha > 0)
        self.assertGreater(np.count_nonzero(new_material), 100)
        self.assertFalse(early.premultiplied[new_material].any())
        self.assertFalse(early.alpha[new_material].any())
        union = early.supported | later.supported
        self.assertGreater(union.sum(), early.supported.sum())
        self.assertEqual(saved, (early.premultiplied.tobytes(), early.alpha.tobytes(), early.supported.tobytes()))
        hidden = self.small.truth.never_observed_foreground[early.drawing_id]
        self.assertFalse(union[hidden].any())

    def test_supplied_crop_reconstructs_only_source_known_region(self):
        case = self.small
        index = 18
        crop = case.source_layer_crop(index)
        observation = case.source_observation(index)
        matrix = observation.local_to_screen
        p = _paste(crop.premultiplied, matrix, case.screen_shape)
        alpha = _paste(crop.alpha, matrix, case.screen_shape)
        supported = _paste(crop.supported, matrix, case.screen_shape)
        reconstructed = p + (1 - alpha[..., None]) * observation.background
        np.testing.assert_array_equal(reconstructed[supported], observation.image[supported])
        self.assertGreater(np.count_nonzero(crop.supported & (crop.alpha == 0)), 0)

    def test_source_observations_keep_rgb_only_contract_and_original_exposure_clock(self):
        case = self.small
        self.assertEqual(case.source_ids, tuple(range(49)))
        self.assertEqual(case.heldout_source_ids, tuple(range(1, 49, 4)))
        observation = case.source_observation(7)
        self.assertEqual([field.name for field in fields(observation)],
                         ['source_id', 'drawing_id', 'time', 'image', 'background',
                          'local_to_screen', 'unoccluded', 'known_opaque', 'known_transparent'])
        self.assertIsNone(observation.known_opaque)
        self.assertIsNone(observation.known_transparent)
        self.assertFalse(hasattr(observation, 'truth'))
        for index in case.source_ids:
            self.assertEqual(case.drawing_id_at_source(index), ('a', 'b')[(index // 6) % 2])
        for output_index in range(121):
            time = output_index / 60
            source = min(48, (output_index * 2) // 5)
            self.assertEqual(case.truth.drawing_id_at(time), case.drawing_id_at_source(source))
            sample = time * 24
            low, high = int(np.floor(sample)), min(48, int(np.floor(sample)) + 1)
            fraction = sample - low
            expected = np.rint((1 - fraction) * case.source_local_to_screen(low)[:2, 2]
                               + fraction * case.source_local_to_screen(high)[:2, 2])
            np.testing.assert_array_equal(case.truth.local_to_screen(time)[:2, 2], expected)

    def test_noisy_rgb_scene_exists_but_clean_layer_crop_is_rejected(self):
        case = make_hd_entry_case(noise_sigma=1.7, screen_shape=self.small.screen_shape)
        noisy = case.source_observation(12)
        clean = self.small.source_observation(12)
        np.testing.assert_array_equal(noisy.background, clean.background)
        np.testing.assert_array_equal(noisy.unoccluded, clean.unoccluded)
        self.assertGreater(np.std(noisy.image - clean.image), 1.)
        with self.assertRaises(ValueError):
            case.source_layer_crop(12)
        with self.assertRaises(ValueError):
            case.source_layer_crop(0)

    def test_invalid_source_and_geometry_controls_use_existing_validation(self):
        for index in (-1, 49, True, .5):
            with self.assertRaises(ValueError):
                self.small.source_layer_crop(index)
            with self.assertRaises(ValueError):
                self.small.source_local_to_screen(index)
        for arguments in ({'noise_sigma': -1}, {'screen_shape': (1080, True)},
                           {'local_shape': (10, 520)}):
            with self.assertRaises(ValueError):
                make_hd_entry_case(**arguments)


if __name__ == '__main__':
    unittest.main()
