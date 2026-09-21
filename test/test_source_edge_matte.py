import unittest

import cv2
import numpy as np

from source_edge_matte import REASONS, recover_matte


class SourceEdgeMatteTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def fixture(self, foreground=(35., 80., 120.), background=(220., 210., 180.), noise=False):
        shape = (27, 31)
        seed = np.zeros(shape, bool)
        seed[4:23, 6:25] = True
        alpha = seed.astype(np.float32)
        alpha[4:23, 6] = .35
        alpha[4:23, 7] = .7
        b = np.full((*shape, 3), background, np.float32)
        f = np.full_like(b, foreground)
        color = alpha[..., None] * f + (1 - alpha[..., None]) * b
        if noise:
            color += np.random.default_rng(17).uniform(-.6, .6, color.shape).astype(np.float32)
        source = np.rint(color * 257).astype(np.uint16)
        return source, b, np.ones(shape, bool), seed, alpha

    def call(self, fixture):
        return recover_matte(*fixture[:4])

    def assert_fallback(self, result, source, seed):
        unchanged = ~result.accepted
        alpha = seed.astype(np.float32)
        expected = source.astype(np.float32) / np.float32(257) * alpha[..., None]
        np.testing.assert_array_equal(result.alpha[unchanged], alpha[unchanged])
        np.testing.assert_array_equal(result.premultiplied[unchanged], expected[unchanged])

    def test_uniform_foreground_known_background_recovers_code_space_matte(self):
        fixture = self.fixture()
        result = self.call(fixture)
        self.assertTrue(result.accepted[13, 6:8].all())
        np.testing.assert_allclose(result.alpha[13, 6:8], [.35, .7], atol=2e-5)
        self.assertEqual(result.alpha.dtype, np.float32)
        self.assertEqual(result.premultiplied.dtype, np.float32)
        self.assertEqual(result.foreground_support.dtype, np.int32)
        self.assertEqual(result.accepted.dtype, bool)
        self.assertFalse((result.accepted & ~fixture[3]).any())
        self.assertTrue((result.premultiplied >= 0).all())
        self.assertTrue((result.premultiplied <= 255 * result.alpha[..., None]).all())
        self.assert_fallback(result, fixture[0], fixture[3])

    def test_source_home_identity_retains_raw_noise_not_smoothed_source(self):
        source, b, support, seed, _ = self.fixture(noise=True)
        result = recover_matte(source, b, support, seed)
        self.assertGreater(np.count_nonzero(result.accepted), 20)
        recomposed = result.premultiplied + (1 - result.alpha[..., None]) * b
        np.testing.assert_allclose(recomposed[result.accepted],
                                   (source.astype(np.float32) / np.float32(257))[result.accepted],
                                   atol=2e-5, rtol=0)
        self.assert_fallback(result, source, seed)

    def test_changing_background_uses_recovered_foreground_not_baked_old_background(self):
        source, b, support, seed, truth = self.fixture()
        result = recover_matte(source, b, support, seed)
        new_b = np.full_like(b, [10., 140., 250.])
        recomposed = result.premultiplied + (1 - result.alpha[..., None]) * new_b
        expected = truth[..., None] * np.array([35., 80., 120.]) + (1 - truth[..., None]) * new_b
        np.testing.assert_allclose(recomposed[13, 6:8], expected[13, 6:8], atol=.004, rtol=0)
        old_plate_mismatch = result.premultiplied + (1 - result.alpha[..., None]) * (b - 5.)
        raw = source.astype(np.float32) / np.float32(257)
        np.testing.assert_allclose(old_plate_mismatch[13, 6] - raw[13, 6],
                                   np.full(3, -5 * (1 - result.alpha[13, 6])), atol=2e-5)

    def test_fractional_phase_of_premultiplied_color_and_alpha_matches_bilinear_ground_truth(self):
        source, b, support, seed, truth = self.fixture()
        result = recover_matte(source, b, support, seed)
        self.assertTrue(result.accepted[13, 6:8].all())
        sampled_p = .5 * result.premultiplied[13, 6] + .5 * result.premultiplied[13, 7]
        sampled_a = .5 * result.alpha[13, 6] + .5 * result.alpha[13, 7]
        new_b = np.array([90., 50., 230.], np.float32)
        expected_a = .5 * truth[13, 6] + .5 * truth[13, 7]
        expected = expected_a * np.array([35., 80., 120.]) + (1 - expected_a) * new_b
        np.testing.assert_allclose(sampled_p + (1 - sampled_a) * new_b, expected, atol=.004, rtol=0)

    def test_unknown_background_refuses_without_using_placeholder_rgb(self):
        source, b, support, seed, _ = self.fixture()
        support[:] = False
        result = recover_matte(source, b, support, seed)
        self.assertFalse(result.accepted.any())
        self.assertEqual(result.reason[13, 6], REASONS.index('no_observed_background'))
        self.assert_fallback(result, source, seed)

    def test_thin_structure_without_eroded_core_refuses(self):
        source, b, support, seed, _ = self.fixture()
        seed[:] = False
        seed[3:24, 9:12] = True
        result = recover_matte(source, b, support, seed)
        self.assertTrue(result.candidate_band.any())
        self.assertFalse(result.accepted.any())
        self.assertGreater(result.reason_counts['insufficient_foreground_core'], 0)
        self.assert_fallback(result, source, seed)

    def test_mixed_core_does_not_choose_favorable_mode(self):
        source, b, support, seed, _ = self.fixture()
        source[13, 10] += np.uint16(20 * 257)
        result = recover_matte(source, b, support, seed)
        self.assertEqual(result.reason[13, 6], REASONS.index('mixed_foreground_core'))
        self.assert_fallback(result, source, seed)

    def test_independently_known_background_equal_core_vetoes_prior(self):
        source, b, support, seed, _ = self.fixture()
        b[13, 10] = source[13, 10].astype(np.float32) / np.float32(257)
        result = recover_matte(source, b, support, seed)
        self.assertEqual(result.reason[13, 6], REASONS.index('background_equal_core'))
        self.assert_fallback(result, source, seed)

    def test_unobserved_core_does_not_become_independent_evidence(self):
        source, b, support, seed, _ = self.fixture()
        support[:] = False
        support[:, 6:8] = True
        result = recover_matte(source, b, support, seed)
        self.assertTrue(result.accepted[13, 6])
        self.assertGreater(result.diagnostics['accepted_with_partly_unobserved_core_background'], 0)
        self.assertEqual(result.diagnostics['accepted_with_all_core_background_observed'], 0)

    def test_low_contrast_foreground_background_is_unidentifiable(self):
        fixture = self.fixture(foreground=(200., 205., 180.), background=(210., 215., 190.))
        result = self.call(fixture)
        self.assertFalse(result.accepted.any())
        self.assertEqual(result.reason[13, 6], REASONS.index('unidentifiable_foreground_background'))

    def test_background_equality_never_removes_mask_ownership(self):
        source, b, support, seed, _ = self.fixture()
        source[13, 6] = np.rint(b[13, 6] * 257).astype(np.uint16)
        result = recover_matte(source, b, support, seed)
        self.assertEqual(result.reason[13, 6], REASONS.index('source_equals_background'))
        self.assertEqual(result.alpha[13, 6], 1)
        self.assert_fallback(result, source, seed)

    def test_color_line_mismatch_refuses_nonconstant_foreground(self):
        source, b, support, seed, _ = self.fixture()
        source[13, 6, 1] += np.uint16(15 * 257)
        result = recover_matte(source, b, support, seed)
        self.assertEqual(result.reason[13, 6], REASONS.index('color_line_mismatch'))
        self.assert_fallback(result, source, seed)

    def test_raw_premultiplied_gamut_violation_is_refused_not_clipped(self):
        for foreground, delta in (((0., 100., 180.), 1), ((255., 100., 180.), 1)):
            source, b, support, seed, _ = self.fixture(foreground=foreground,
                                                       background=(200., 220., 240.))
            source[13, 6, 1] = int(source[13, 6, 1]) + delta * 257
            result = recover_matte(source, b, support, seed)
            self.assertEqual(result.reason[13, 6], REASONS.index('premultiplied_gamut_violation'))
            self.assert_fallback(result, source, seed)

    def test_crop_exterior_cannot_invent_edge_or_ownership(self):
        source, b, support, seed, _ = self.fixture()
        seed[:] = True
        result = recover_matte(source, b, support, seed)
        self.assertFalse(result.candidate_band.any())
        self.assertFalse(result.accepted.any())
        self.assert_fallback(result, source, seed)
        seed[:, -1] = False
        result = recover_matte(source, b, support, seed)
        self.assertFalse(result.candidate_band[:, :3].any())
        self.assertFalse(result.candidate_band[:, -1].any())

    def test_opaque_intermediate_ink_is_observationally_ambiguous_documented_limit(self):
        fixture = self.fixture()
        result = self.call(fixture)
        # The identical C and seed also describe opaque ink with C as its color.
        # No RGB/core method can distinguish that alternative from this matte.
        self.assertTrue(result.accepted[13, 6])
        self.assertLess(result.alpha[13, 6], 1)
        self.assertTrue(result.diagnostics['opaque_intermediate_color_is_not_identifiable_from_fractional_alpha'])
        self.assertEqual(result.diagnostics['status'], 'conditional_constant_foreground_matte_not_ownership_proof')

    def test_inputs_immutable_and_every_pixel_has_one_serializable_reason(self):
        fixture = self.fixture(noise=True)
        originals = [value.copy() for value in fixture[:4]]
        result = self.call(fixture)
        for value, before in zip(fixture[:4], originals):
            np.testing.assert_array_equal(value, before)
        self.assertEqual(sum(result.reason_counts.values()), fixture[3].size)
        self.assertEqual(result.reason_counts['accepted_conditional_matte'], int(result.accepted.sum()))
        import json
        json.dumps({'counts': result.reason_counts, 'diagnostics': result.diagnostics})

    def test_invalid_input_contracts_refuse_deliberately(self):
        source, b, support, seed, _ = self.fixture()
        for wrong in (None, source.astype(np.uint8), source[..., :2], source[:0]):
            with self.assertRaises(ValueError):
                recover_matte(wrong, b, support, seed)
        for wrong in (None, b.astype(np.float64), b[:, :-1], np.full_like(b, np.nan), np.full_like(b, -1)):
            with self.assertRaises(ValueError):
                recover_matte(source, wrong, support, seed)
        for wrong in (None, support.astype(np.uint8), support[:, :-1]):
            with self.assertRaises(ValueError):
                recover_matte(source, b, wrong, seed)
            with self.assertRaises(ValueError):
                recover_matte(source, b, support, wrong)


if __name__ == '__main__':
    unittest.main()
