import unittest

import numpy as np

from cadence.opaque_component_overlay import overlay_clean_opaque_prior


class OpaqueComponentOverlayTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(60, dtype=np.float32).reshape(4, 5, 3)
        self.known = np.zeros((4, 5), bool)
        self.mask = np.ones((2, 3), bool)
        self.paint = np.arange(18, dtype=np.float32).reshape(2, 3, 3)+64
        self.matrix = np.eye(3)
        self.matrix[:2, 2] = [1, 1]
        self.visible = np.ones((4, 5), bool)

    def call(self, **changes):
        args = dict(base_rgb=self.image, base_supported=self.known, proposal=self.mask,
            source_rgb=self.paint, matrix=self.matrix, unoccluded=self.visible,
            clean_confirmed=True, material_prior_enabled=True)
        args.update(changes)
        return overlay_clean_opaque_prior(**args)

    def test_only_visible_unknown_output_is_changed(self):
        self.known[1, 1] = True
        self.visible[1, 2] = False
        arrays = [self.image, self.known, self.mask, self.paint, self.visible]
        originals = [value.tobytes() for value in arrays]
        result = self.call()
        expected = np.zeros_like(self.known)
        expected[1:3, 1:4] = True
        expected[1, 1:3] = False
        np.testing.assert_array_equal(result.applied, expected)
        local = expected[1:3, 1:4]
        self.assertEqual(result.image[expected].tobytes(), self.paint[local].tobytes())
        self.assertEqual(result.image[~expected].tobytes(), self.image[~expected].tobytes())
        np.testing.assert_array_equal(result.supported, self.known | expected)
        self.assertEqual([value.tobytes() for value in arrays], originals)
        for value in (result.image, result.supported, result.applied):
            with self.assertRaises(ValueError):
                value.setflags(write=True)

    def test_clean_disabled_grain_and_already_supported_are_exact_noops(self):
        for changes in ({'clean_confirmed': False}, {'material_prior_enabled': False},
                        {'base_supported': np.ones_like(self.known)},
                        {'unoccluded': np.zeros_like(self.visible)}):
            with self.subTest(changes=list(changes)):
                result = self.call(**changes)
                self.assertIs(result.image, self.image)
                self.assertIs(result.supported, changes.get('base_supported', self.known))
                self.assertFalse(result.applied.any())

    def test_offscreen_entry_preserves_thin_canonical_detail(self):
        self.mask[:] = False
        self.mask[0, :] = True
        self.paint[~self.mask] = 0
        self.matrix[:2, 2] = [-2, 0]
        first = self.call()
        self.matrix[:2, 2] = [-1, 0]
        next_frame = self.call()
        self.assertEqual(first.applied.sum(), 1)
        self.assertEqual(next_frame.applied.sum(), 2)
        self.assertEqual(next_frame.image[0, :2].tobytes(), self.paint[0, 1:].tobytes())
        self.matrix[:2, 2] = [100, 0]
        self.assertIs(self.call().image, self.image)

    def test_single_pixel_detail_does_not_grow_mask(self):
        self.mask[:] = False
        self.mask[1, 2] = True
        self.paint[~self.mask] = 0
        result = self.call()
        self.assertEqual(result.applied.sum(), 1)
        self.assertTrue(result.applied[2, 3])

    def test_source_bits_copied_without_residual_or_blending(self):
        self.image[:] = 255
        self.paint[0, 0] = [np.nextafter(np.float32(64), np.float32(65)), -0.,
            np.nextafter(np.float32(0), np.float32(1))]
        result = self.call()
        self.assertEqual(result.image[1, 1].tobytes(), self.paint[0, 0].tobytes())
        self.assertFalse(result.report['source_residual_added'])

    def test_consistent_original_anchor_is_unchanged(self):
        self.image[1:3, 1:4] = self.paint
        self.assertEqual(self.call().image.tobytes(), self.image.tobytes())

    def test_transparent_and_fractional_camouflage_remain_wrong(self):
        self.paint[:] = 64
        result = self.call()
        for true_value, expected_error in ((128, 64), (96, 32)):
            error = np.abs(result.image[result.applied]-true_value).max()
            self.assertEqual(error, expected_error)
        self.assertTrue(result.report['prior_not_proven_opacity'])

    def test_invalid_arrays_and_flags_refused_even_when_disabled(self):
        bad_paint = self.paint.copy()
        bad_paint[0, 0] = np.nan
        for changes in ({'source_rgb': bad_paint}, {'source_rgb': self.paint.astype(float)},
                        {'proposal': self.mask.astype(int)}, {'unoccluded': self.visible[:, :-1]},
                        {'base_rgb': np.full_like(self.image, np.inf)},
                        {'source_rgb': np.full_like(self.paint, 256)},
                        {'proposal': np.zeros_like(self.mask)},
                        {'material_prior_enabled': 1}, {'clean_confirmed': np.bool_(True)}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.call(**changes)
        for offset in (.5, np.nan):
            self.matrix[0, 2] = offset
            with self.assertRaises(ValueError):
                self.call(material_prior_enabled=False)
        self.matrix = np.eye(3)
        self.matrix[0, 0] = 2
        with self.assertRaises(ValueError):
            self.call()


if __name__ == '__main__':
    unittest.main()
