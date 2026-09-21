from dataclasses import replace
import unittest

import numpy as np

from cadence.composite_identity import RESIDUAL_POLICY, overlay_composite_identity
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation


class CompositeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.bg = np.full((3, 4, 3), 64, np.float32)
        self.paint = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
        self.visible = np.ones((3, 4), bool)
        self.source = CompositeObservation(0, 'a', 0., self.paint, self.bg,
            np.eye(3), self.visible)
        self.base = np.full_like(self.paint, 128)
        self.known = np.zeros((3, 4), bool)

    def call(self, **changes):
        args = dict(base_rgb=self.base, base_supported=self.known, source=self.source,
            source_fingerprint=observation_fingerprint(self.source), output_index=1,
            source_fps=24, output_fps=60, drawing_id='a', matrix=np.eye(3),
            background=self.bg, unoccluded=self.visible, residual_policy=RESIDUAL_POLICY,
            identity_enabled=True)
        args.update(changes)
        return overlay_composite_identity(**args)

    def test_identical_intermediate_context_copies_source_not_fitted_rgb(self):
        result = self.call()
        self.assertEqual(result.image.tobytes(), self.source.image.tobytes())
        self.assertTrue(result.supported.all())
        self.assertEqual(result.report['added_intermediate_pixels'], 12)
        self.assertEqual(result.report['added_source_anchor_pixels'], 0)
        self.assertFalse(result.report['alpha_identified'])

    def test_background_identity_is_bitwise_per_pixel_including_signed_zero(self):
        bg = self.bg.copy()
        bg[0, 0, 0] = np.nextafter(bg[0, 0, 0], np.float32(65))
        bg[0, 1, 1] = 0.
        source_bg = self.bg.copy()
        source_bg[0, 1, 1] = -0.
        source = replace(self.source, background=source_bg)
        result = self.call(background=bg, source=source,
            source_fingerprint=observation_fingerprint(source))
        expected = np.ones_like(self.known)
        expected[0, :2] = False
        np.testing.assert_array_equal(result.applied, expected)

    def test_both_source_and_query_visibility_required(self):
        source_vis, query_vis = self.visible.copy(), self.visible.copy()
        source_vis[0, 0], query_vis[0, 1] = False, False
        source = replace(self.source, unoccluded=source_vis)
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source),
            unoccluded=query_vis)
        self.assertFalse(result.applied[0, :2].any())
        self.assertEqual(result.applied.sum(), 10)

    def test_different_art_or_integer_mapping_is_noop(self):
        moved = np.eye(3)
        moved[0, 2] = 1
        for changes in ({'drawing_id': 'b'}, {'matrix': moved}, {'identity_enabled': False}):
            result = self.call(**changes)
            self.assertIs(result.image, self.base)
            self.assertIs(result.supported, self.known)
            self.assertFalse(result.applied.any())

    def test_preserves_known_and_ineligible_bytes_and_all_inputs(self):
        self.known[0, 0] = True
        self.visible[0, 1] = False
        originals = [v.tobytes() for v in (self.base, self.known, self.bg, self.visible)]
        result = self.call()
        self.assertEqual(result.image[~result.applied].tobytes(), self.base[~result.applied].tobytes())
        np.testing.assert_array_equal(result.supported, self.known | result.applied)
        self.assertEqual(originals, [v.tobytes() for v in (self.base, self.known, self.bg, self.visible)])
        for value in (result.image, result.supported, result.applied):
            with self.assertRaises(ValueError):
                value.setflags(write=True)

    def test_grain_and_clipped_channels_copied_without_censoring_or_averaging(self):
        paint = self.paint.copy()
        paint[0, 0] = [0, 255, np.nextafter(np.float32(64), np.float32(65))]
        paint[0, 1] = [-0., 11.25, 17.75]
        source = replace(self.source, image=paint)
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source))
        self.assertEqual(result.image.tobytes(), source.image.tobytes())

    def test_anchor_promotes_occluded_support_without_changing_rgb(self):
        visible = np.zeros_like(self.visible)
        source = replace(self.source, unoccluded=visible)
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source),
            base_rgb=source.image, unoccluded=visible, output_index=0)
        self.assertTrue(result.supported.all())
        self.assertEqual(result.image.tobytes(), source.image.tobytes())
        self.assertEqual(result.report['added_source_anchor_pixels'], 12)
        self.assertEqual(result.report['added_intermediate_pixels'], 0)

    def test_anchor_uses_exact_rational_clock_not_source_changed_event(self):
        source = replace(self.source, source_id=1, time=1/24)
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source),
            output_index=3)
        self.assertFalse(result.report['coincident_original'])
        self.assertEqual(result.report['added_intermediate_pixels'], 12)
        source = replace(self.source, source_id=2, time=2/24)
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source),
            output_index=5, base_rgb=source.image)
        self.assertTrue(result.report['coincident_original'])
        for index in (4, 8):
            with self.assertRaises(ValueError):
                self.call(source=source, source_fingerprint=observation_fingerprint(source), output_index=index)

    def test_numpy_source_id_keeps_python_clock_flags(self):
        source = replace(self.source, source_id=np.int64(0))
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source))
        self.assertIs(type(result.report['coincident_original']), bool)

    def test_anchor_refuses_mismatched_rgb_art_background_visibility_or_transform(self):
        moved = np.eye(3)
        moved[1, 2] = 1
        for changes in ({'base_rgb': self.base}, {'drawing_id': 'b'}, {'matrix': moved},
                        {'background': self.bg+1}, {'unoccluded': ~self.visible}):
            args = dict(output_index=0, base_rgb=self.source.image)
            args.update(changes)
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.call(**args)

    def test_source_fingerprint_covers_every_source_component(self):
        changes = dict(image=self.paint+1, background=self.bg+1, unoccluded=~self.visible,
            source_id=1, drawing_id='b', time=.01, known_opaque=self.visible,
            known_transparent=self.visible, local_to_screen=np.diag([2., 2., 1.]))
        for name, value in changes.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.call(source=replace(self.source, **{name: value}))

    def test_subpixel_and_nontranslation_geometry_refused_even_when_disabled(self):
        for matrix in (np.eye(2), np.diag([2., 1., 1.]),
                       np.array([[1, 0, .5], [0, 1, 0], [0, 0, 1]]), np.full((3, 3), np.nan)):
            with self.subTest(matrix=matrix.tolist()), self.assertRaises(ValueError):
                self.call(matrix=matrix, identity_enabled=False)

    def test_invalid_clock_inputs_masks_and_policy_refused(self):
        for changes in ({'source_fps': True}, {'output_fps': 0}, {'output_index': -1},
                        {'output_index': np.int64(1)}, {'identity_enabled': 1},
                        {'residual_policy': 'fresh_noise'}, {'source_fingerprint': '0'*64},
                        {'base_rgb': self.base.astype(float)}, {'background': self.bg[:, :-1]},
                        {'base_supported': self.known.astype(int)},
                        {'background': np.full_like(self.bg, 256)},
                        {'base_rgb': np.full_like(self.base, np.nan)}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.call(**changes)

    def test_unknown_alpha_is_irrelevant_but_changed_background_is_not(self):
        for p, beta in ((48., .5), (32., .75)):
            clean = np.float32(p)+np.float32(beta)*self.bg
            observed = np.clip(clean + np.float32(1.25), 0, 255)
            source = replace(self.source, image=observed)
            result = self.call(source=source, source_fingerprint=observation_fingerprint(source))
            self.assertEqual(result.image.tobytes(), observed.tobytes())
            changed = self.call(source=source, source_fingerprint=observation_fingerprint(source),
                background=self.bg*2)
            self.assertFalse(changed.applied.any())

    def test_source_copy_does_not_claim_universal_float64_oracle_cancellation(self):
        observed = np.full_like(self.paint, np.float32(1e-30))
        source = replace(self.source, image=observed)
        result = self.call(source=source, source_fingerprint=observation_fingerprint(source))
        self.assertEqual(result.image.tobytes(), observed.tobytes())
        held_clean = np.full_like(observed, 64)
        residual = observed.astype(np.float64)-held_clean
        round_trip = (held_clean.astype(np.float64)+residual).astype(np.float32)
        self.assertTrue((round_trip == 0).all())
        self.assertFalse(np.array_equal(result.image, round_trip))


if __name__ == '__main__':
    unittest.main()
