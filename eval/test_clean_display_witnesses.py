"""Exact original replay and one-sided ambiguity claims for paint witnesses."""
from unittest import TestCase

import numpy as np

from probes.clean_display_witnesses import CleanPaintWitnesses, find_witnesses, native_paint


def search(background, image):
    return find_witnesses(background, image, clean_confirmed=True,
        clean_provenance='synthetic independently declared zero noise')


class CleanPaintWitnessTests(TestCase):
    def test_observationally_identical_paints_disagree_in_new_context(self):
        family = search(np.full((3, 3), 64, np.float32), np.full((3, 3), 80, np.float32))
        result = family.query(np.full(3, 128, np.float32))
        self.assertTrue(result['ambiguity_witnessed'])
        first, second = result['pair']
        self.assertFalse(np.array_equal(result['rgb8'][first], result['rgb8'][second]))
        self.assertFalse(result['coefficients_identified'])
        self.assertFalse(result['native_admission'])
        self.assertFalse(result['finite_search_complete'])

    def test_observed_context_has_no_display_disagreement(self):
        family = search(np.full((1, 3), 64, np.float32), np.full((1, 3), 80, np.float32))
        result = family.query(np.full(3, 64, np.float32))
        self.assertFalse(result['ambiguity_witnessed'])
        self.assertIsNone(result['pair'])
        self.assertGreater(result['witnesses'], 1)

    def test_all_observations_checked_not_only_first(self):
        bg = np.array([[64, 64, 64], [128, 128, 128]], np.float32)
        image = native_paint(np.float32(.5), np.full(3, 96, np.float32), bg)
        family = search(bg, image)
        self.assertGreaterEqual(len(family.alphas), 1)
        np.testing.assert_array_equal(family.alphas, [.5])

    def test_exact_replay_random_sources(self):
        rng = np.random.default_rng(72516)
        for _ in range(24):
            a = np.float32(rng.integers(1, 1025)/1024)
            color = rng.uniform(0, 255, 3).astype(np.float32)
            bg = rng.uniform(0, 255, (4, 3)).astype(np.float32)
            image = native_paint(a, color, bg)
            family = search(bg, image)
            for alpha, candidate in zip(family.alphas, family.colors):
                actual = np.float32(np.float32(alpha*candidate)
                    + np.float32(np.float32(1-alpha)*bg))
                np.testing.assert_array_equal(actual.view(np.uint32), image.view(np.uint32))

    def test_empty_search_is_not_infeasibility_or_uniqueness(self):
        bg = np.zeros((2, 3), np.float32)
        image = np.array([[64, 64, 64], [65, 65, 65]], np.float32)
        result = search(bg, image).query(np.zeros(3, np.float32))
        self.assertEqual(result['witnesses'], 0)
        self.assertFalse(result['ambiguity_witnessed'])
        self.assertFalse(result['finite_search_complete'])

    def test_transparent_and_opaque_endpoints_retained(self):
        bg = np.full((2, 3), 64, np.float32)
        family = search(bg, bg.copy())
        self.assertEqual(family.alphas[0], 0)
        self.assertEqual(family.alphas[-1], 1)

    def test_constructor_refuses_forged_source_witness(self):
        with self.assertRaises(ValueError):
            CleanPaintWitnesses(np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32),
                True, 'declared', np.array([.5], np.float32), np.zeros((1, 3), np.float32))

    def test_source_replay_is_raw_not_clipped(self):
        bg = np.full((1, 3), 255, np.float32)
        family = search(bg, bg.copy())
        for a, color in zip(family.alphas, family.colors):
            np.testing.assert_array_equal(native_paint(a, color, bg).view(np.uint32), bg.view(np.uint32))

    def test_inputs_and_results_are_immutable_private_copies(self):
        bg = np.full((2, 3), 64, np.float32)
        original = np.full((2, 3), 80, np.float32)
        family = search(bg, original)
        bg[:] = 0; original[:] = 0
        self.assertTrue((family.background == 64).all())
        self.assertTrue((family.image == 80).all())
        for value in (family.background, family.image, family.colors, family.alphas,
                family.query(np.zeros(3, np.float32))['raw']):
            with self.assertRaises(ValueError):
                value.setflags(write=True)

    def test_signed_zero_source_bits_not_silently_matched(self):
        image = np.full((1, 3), -0., np.float32)
        self.assertEqual(len(search(np.zeros((1, 3), np.float32), image).alphas), 0)

    def test_first_paint_addition_normalizes_negative_product_zero(self):
        for a in (np.float32(0), np.float32(-0.), np.float32(.5)):
            raw = native_paint(a, np.full(3, -0., np.float32), np.full(3, -0., np.float32))
            np.testing.assert_array_equal(raw.view(np.uint32), np.zeros(3, np.uint32))
        bg = np.full((1, 3), -0., np.float32)
        self.assertEqual(len(search(bg, bg.copy()).alphas), 0)

    def test_bad_contracts_and_query_refused(self):
        bg, image = np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32)
        for clean, provenance in ((False, 'grain'), (True, ''), (np.bool_(True), 'not literal')):
            with self.assertRaises(ValueError):
                find_witnesses(bg, image, clean_confirmed=clean, clean_provenance=provenance)
        with self.assertRaises(ValueError):
            search(bg.astype(np.float64), image)
        with self.assertRaises(ValueError):
            search(bg, image).query(np.array([np.nan, 0, 0], np.float32))
