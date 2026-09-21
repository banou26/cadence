from dataclasses import replace
import unittest

import numpy as np

from cadence.contextual_buckets import fit_contextual_buckets
from cadence.inverse_drawing import CompositeObservation
from cadence.singleton_context_overlay import query_singleton_context, overlay_singleton_context


PROVENANCE = 'independent synthetic zero-noise declaration'


def observation(image, background, *, source_id=0, identity='a', visible=None, matrix=None):
    image, background = np.asarray(image, np.float32), np.asarray(background, np.float32)
    return CompositeObservation(source_id=source_id, drawing_id=identity, time=source_id/24,
        image=image, background=background,
        unoccluded=np.ones(image.shape[:2], bool) if visible is None else visible,
        local_to_screen=np.eye(3) if matrix is None else matrix)


def evidence(originals, *, shape=None, confirmed=True, candidate_mask=None):
    return fit_contextual_buckets(originals, originals[0].image.shape[:2] if shape is None else shape,
        candidate_mask=candidate_mask, zero_noise_confirmed=confirmed,
        zero_noise_provenance=PROVENANCE if confirmed else None)


def query(value, background=None, **kwargs):
    background = np.full((*value.shape, 3), 128, np.float32) if background is None else background
    settings = dict(drawing_id=value.drawing_id, unoccluded=np.ones(background.shape[:2], bool),
        clean_confirmed=True, clean_provenance=PROVENANCE, singleton_enabled=True)
    settings.update(kwargs)
    matrix = settings.pop('matrix', np.eye(3))
    return query_singleton_context(value, background, matrix, **settings)


class SingletonContextTests(unittest.TestCase):
    def setUp(self):
        self.background = np.full((1, 2, 3), 128, np.float32)
        self.image = np.full((1, 2, 3), 96, np.float32)
        self.original = observation(self.image, self.background)
        self.evidence = evidence([self.original])

    def test_single_original_is_already_archived_but_new_query_is_explicit_opt_in(self):
        old = self.evidence.query(self.background, np.eye(3), unoccluded=np.ones((1, 2), bool))
        self.assertFalse(old.supported.any())
        self.assertTrue((self.evidence.count == 1).all())
        self.assertEqual(self.evidence.minimum_views, 2)
        disabled = query_singleton_context(self.evidence, self.background, np.eye(3),
            drawing_id='a', unoccluded=np.ones((1, 2), bool), clean_confirmed=True,
            clean_provenance=PROVENANCE)
        self.assertFalse(disabled.supported.any())
        result = query(self.evidence)
        self.assertTrue(result.supported.all())
        self.assertEqual(result.image.tobytes(), self.image.tobytes())
        self.assertEqual(result.report['singleton_pixels'], 2)
        self.assertEqual(self.evidence.minimum_views, 2)

    def test_composite_determined_without_alpha_or_transparency_inference(self):
        self.assertEqual(96+0*128, 32+(1-.5)*128)
        result = query(self.evidence)
        self.assertTrue(result.supported.all())
        self.assertFalse(result.report['reconstructed_alpha'])
        self.assertFalse(result.report['inferred_transparency'])
        self.assertFalse(hasattr(result, 'alpha'))
        self.assertFalse(query(self.evidence, np.zeros_like(self.background)).supported.any())
        camouflage = evidence([observation(self.background, self.background)])
        self.assertTrue(query(camouflage).supported.all())
        self.assertFalse(query(camouflage, np.zeros_like(self.background)).supported.any())

    def test_exact_background_bits_not_float_tolerance_or_rgb8(self):
        changed = self.background.copy()
        changed[0, 0, 1] = np.nextafter(changed[0, 0, 1], np.float32(255))
        result = query(self.evidence, changed)
        self.assertFalse(result.supported[0, 0])
        self.assertTrue(result.supported[0, 1])
        np.testing.assert_array_equal(np.rint(changed), np.rint(self.background))
        zero_bg = np.zeros((1, 1, 3), np.float32)
        value = evidence([observation(np.zeros_like(zero_bg), zero_bg)])
        zero_bg[0, 0, 0] = np.float32(-0.)
        self.assertFalse(query(value, zero_bg).supported.any())

    def test_direct_overlay_preserves_signed_zero_and_subnormal_bits(self):
        small = np.nextafter(np.float32(0), np.float32(1))
        image = np.array([[[-0., small, 255.]]], np.float32)
        background = np.zeros_like(image)
        value = evidence([observation(image, background)])
        result = overlay_singleton_context(np.full_like(image, 77), np.zeros((1, 1), bool),
            value, background, np.eye(3), drawing_id='a', unoccluded=np.ones((1, 1), bool),
            clean_confirmed=True, clean_provenance=PROVENANCE, singleton_enabled=True)
        self.assertEqual(result.image.tobytes(), image.tobytes())
        self.assertEqual(int(result.image.view(np.uint32)[0, 0, 0]), 0x80000000)
        self.assertEqual(int(result.image.view(np.uint32)[0, 0, 1]), 1)
        self.assertFalse(result.report['source_residual_added'])
        with self.assertRaises(ValueError):
            result.image[0, 0, 1] = 0

    def test_all_repeated_disagreement_rejects_bucket_not_just_first_sample(self):
        second = observation(self.image+1, self.background, source_id=1)
        third = observation(self.image, self.background, source_id=2)
        value = evidence([self.original, second, third])
        self.assertFalse(query(value).supported.any())
        clean = evidence([self.original, third])
        result = query(clean)
        self.assertTrue(result.supported.all())
        self.assertEqual(result.report['singleton_pixels'], 0)
        self.assertEqual(result.report['repeated_context_pixels'], 2)

    def test_other_background_context_does_not_invalidate_a_clean_singleton(self):
        second = observation(self.image+10, self.background+20, source_id=1)
        value = evidence([self.original, second])
        np.testing.assert_array_equal(query(value).image, self.image)
        np.testing.assert_array_equal(query(value, second.background).image, second.image)
        self.assertFalse(query(value, self.background+1).supported.any())

    def test_false_or_missing_independent_clean_confirmation_never_fills(self):
        result = query(self.evidence, clean_confirmed=False, clean_provenance=None)
        self.assertFalse(result.supported.any())
        grain = evidence([self.original], confirmed=False)
        self.assertEqual(len(grain.count), 0)
        self.assertFalse(query(grain, clean_confirmed=False, clean_provenance=None).supported.any())
        for values in ({'clean_provenance': None}, {'clean_provenance': 'different declaration'},
                {'clean_confirmed': np.bool_(True)}, {'singleton_enabled': 1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                query(self.evidence, **values)
        with self.assertRaisesRegex(ValueError, 'differs from archived'):
            query(grain)

    def test_forged_clean_flag_cannot_be_certified_from_noisy_constant_samples(self):
        noisy = np.full_like(self.image, 129)
        value = evidence([observation(noisy, self.background),
            observation(noisy, self.background, source_id=1)])
        copied = query(value)
        desired_noisy_query = np.full_like(self.image, 127)
        self.assertTrue(copied.supported.all())
        self.assertEqual(float(np.max(np.abs(copied.image-desired_noisy_query))), 2)
        self.assertIn('supplied, not proved', copied.report['limitations'][0])
        rejected = query(value, clean_confirmed=False, clean_provenance=None)
        self.assertFalse(rejected.supported.any())

    def test_distinct_artworks_cannot_share_a_lookup(self):
        other = evidence([observation(self.image+80, self.background, identity='b')])
        with self.assertRaisesRegex(ValueError, 'same supplied artwork'):
            query(self.evidence, drawing_id='b')
        np.testing.assert_array_equal(query(other).image, self.image+80)
        self.assertEqual(float(np.max(np.abs(query(self.evidence).image-query(other).image))), 80)

    def test_fractional_occlusion_requires_independent_exclusion_at_both_times(self):
        visible = np.array([[False, True]])
        source = observation(self.image, self.background, visible=visible)
        value = evidence([source])
        result = query(value)
        np.testing.assert_array_equal(result.supported, visible)
        self.assertFalse(query(self.evidence, unoccluded=np.zeros((1, 2), bool)).supported.any())
        contaminated = evidence([observation(self.image+32, self.background)])
        self.assertEqual(float(np.max(np.abs(query(contaminated).image-self.image))), 32)

    def test_offscreen_crop_never_fills_unobserved_canonical_texel(self):
        matrix = np.eye(3)
        matrix[0, 2] = -1
        source = observation(self.image, self.background, matrix=matrix)
        value = evidence([source])
        result = query(value)
        np.testing.assert_array_equal(result.supported, [[False, True]])
        moved = query(value, matrix=matrix)
        np.testing.assert_array_equal(moved.supported, [[True, False]])
        far = matrix.copy()
        far[0, 2] = 20
        self.assertFalse(query(value, matrix=far).supported.any())

    def test_original_frozen_candidate_mask_is_not_expanded(self):
        mask = np.array([[False, True]])
        value = evidence([self.original], candidate_mask=mask)
        result = query(value)
        np.testing.assert_array_equal(result.supported, mask)
        np.testing.assert_array_equal(value.candidate_mask, mask)

    def test_same_original_anchor_rgb_stays_bit_identical_when_support_is_added(self):
        result = overlay_singleton_context(self.image, np.zeros((1, 2), bool), self.evidence,
            self.background, np.eye(3), drawing_id='a', unoccluded=np.ones((1, 2), bool),
            clean_confirmed=True, clean_provenance=PROVENANCE, singleton_enabled=True)
        self.assertTrue(result.supported.all())
        self.assertEqual(result.image.tobytes(), self.original.image.tobytes())

    def test_resampling_geometry_and_malformed_inputs_fail_closed(self):
        for change in (np.array([[1, 0, .5], [0, 1, 0], [0, 0, 1]]),
                np.array([[2, 0, 0], [0, 1, 0], [0, 0, 1]])):
            with self.assertRaises(ValueError):
                query(self.evidence, matrix=change)
        with self.assertRaises(ValueError):
            query(self.evidence, self.background.astype(np.float64))
        with self.assertRaises(ValueError):
            query(self.evidence, unoccluded=np.ones((1, 2), np.float32))

    def test_prior_supported_and_grain_bytes_remain_intact_without_input_mutation(self):
        base = np.array([[[-0., 11, 12], [21, 22, 23]]], np.float32)
        known = np.array([[True, False]])
        before = base.tobytes(), known.tobytes(), {k: v.tobytes() for k, v in self.evidence.to_arrays().items()}
        settings = dict(drawing_id='a', unoccluded=np.ones((1, 2), bool),
            clean_confirmed=True, clean_provenance=PROVENANCE, singleton_enabled=True)
        result = overlay_singleton_context(base, known, self.evidence, self.background, np.eye(3), **settings)
        self.assertEqual(result.image[known].tobytes(), base[known].tobytes())
        self.assertEqual(result.image[~known].tobytes(), self.image[~known].tobytes())
        self.assertTrue(result.supported.all())
        for override in ({'singleton_enabled': False}, {'clean_confirmed': False, 'clean_provenance': None}):
            no_op = overlay_singleton_context(base, known, self.evidence, self.background, np.eye(3),
                **dict(settings, **override))
            self.assertEqual(no_op.image.tobytes(), base.tobytes())
            self.assertEqual(no_op.supported.tobytes(), known.tobytes())
            self.assertFalse(no_op.applied.any())
        self.assertEqual(before, (base.tobytes(), known.tobytes(),
            {k: v.tobytes() for k, v in self.evidence.to_arrays().items()}))

    def test_refreshed_evidence_still_requires_complete_original_replay(self):
        changed = replace(self.evidence, image=self.evidence.image+1)
        with self.assertRaisesRegex(ValueError, 'did not reproduce'):
            changed.verify_sources([self.original])
        self.evidence.verify_sources([self.original])

    def test_same_ideal_composite_but_changed_arithmetic_is_not_bit_guaranteed(self):
        p, alpha, background = map(np.float32, (15.086894989013672,
            .59663325548172, 189.3483428955078))
        source = np.float32(p+(np.float32(1)-alpha)*background)
        other_arithmetic = np.float32(float(p)+(1-float(alpha))*float(background))
        self.assertNotEqual(source.tobytes(), other_arithmetic.tobytes())
        bg = np.full((1, 1, 3), background, np.float32)
        value = evidence([observation(np.full_like(bg, source), bg)])
        copied = query(value, bg)
        self.assertEqual(copied.image[0, 0, 0].tobytes(), source.tobytes())
        self.assertNotEqual(copied.image[0, 0, 0].tobytes(), other_arithmetic.tobytes())


if __name__ == '__main__':
    unittest.main()
