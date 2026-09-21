import unittest

import numpy as np

from cadence.null_component_overlay import overlay_clean_null_prior


class NullComponentOverlayTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(60, dtype=np.float32).reshape(4, 5, 3)
        self.known = np.zeros((4, 5), bool)
        self.background = np.full_like(self.image, 128)
        self.proposal = np.ones((2, 3), bool)
        self.matrix = np.eye(3)
        self.matrix[:2, 2] = [1, 1]
        self.visible = np.ones((4, 5), bool)

    def call(self, **changes):
        args = dict(base_rgb=self.image, base_supported=self.known,
            proposal=self.proposal, background=self.background, matrix=self.matrix,
            unoccluded=self.visible, clean_confirmed=True, shape_prior_enabled=True)
        args.update(changes)
        return overlay_clean_null_prior(**args)

    def test_only_projected_unsupported_visible_pixels_change(self):
        self.known[1, 1] = True
        self.visible[1, 2] = False
        before = [value.copy() for value in (self.image, self.known, self.proposal, self.background)]
        result = self.call()
        expected = np.zeros_like(self.known)
        expected[1:3, 1:4] = True
        expected[1, 1:3] = False
        np.testing.assert_array_equal(result.applied, expected)
        np.testing.assert_array_equal(result.image[expected], self.background[expected])
        np.testing.assert_array_equal(result.image[~expected], self.image[~expected])
        np.testing.assert_array_equal(result.supported, self.known | expected)
        for value, old in zip((self.image, self.known, self.proposal, self.background), before):
            self.assertEqual(value.tobytes(), old.tobytes())
        for value in (result.image, result.supported, result.applied):
            self.assertFalse(value.flags.writeable)
        self.assertEqual(result.report['applied_pixels'], 4)

    def test_grain_or_disabled_prior_is_exact_noop(self):
        for changes in ({'clean_confirmed': False}, {'shape_prior_enabled': False}):
            with self.subTest(changes=changes):
                result = self.call(**changes)
                self.assertIs(result.image, self.image)
                self.assertIs(result.supported, self.known)
                self.assertFalse(result.applied.any())

    def test_crop_uses_visible_canonical_subset_only(self):
        self.proposal[:] = False
        self.proposal[1, 1] = True
        self.matrix[:2, 2] = [-1, -1]
        result = self.call()
        self.assertEqual(result.applied.sum(), 1)
        self.assertTrue(result.applied[0, 0])

    def test_entering_layer_can_fill_newly_visible_space(self):
        self.matrix[:2, 2] = [-2, 0]
        first = self.call()
        self.matrix[:2, 2] = [-1, 0]
        next_frame = self.call()
        self.assertEqual(first.applied.sum(), 2)
        self.assertEqual(next_frame.applied.sum(), 4)
        np.testing.assert_array_equal(next_frame.image[next_frame.applied], 128)

    def test_absent_offscreen_and_already_supported_are_noops(self):
        for changes in ({'proposal': np.zeros_like(self.proposal)},
                        {'base_supported': np.ones_like(self.known)},
                        {'unoccluded': np.zeros_like(self.visible)}):
            result = self.call(**changes)
            self.assertIs(result.image, self.image)
            self.assertFalse(result.applied.any())
        self.matrix[:2, 2] = [100, 100]
        self.assertIs(self.call().image, self.image)

    def test_no_residual_is_added_and_background_bits_are_copied(self):
        self.image[:] = 255
        self.background[1, 1] = [np.nextafter(np.float32(128), np.float32(129)), -0., 31.5]
        result = self.call()
        self.assertEqual(result.image[1, 1].tobytes(), self.background[1, 1].tobytes())

    def test_original_null_context_anchor_is_preserved(self):
        self.image[1:3, 1:4] = self.background[1:3, 1:4]
        result = self.call()
        self.assertEqual(result.image.tobytes(), self.image.tobytes())

    def test_camouflage_counterexample_remains_wrong_and_explicit(self):
        # A source-equal opaque region is not logically known transparent.
        self.image[:] = 128
        self.background[:] = 64
        result = self.call()
        self.assertEqual(float(np.abs(result.image[result.applied]-128).max()), 64)
        self.assertTrue(result.report['prior_not_proven_transparency'])
        self.assertIn('camouflage', result.report['limitation'])

    def test_invalid_boolean_flags(self):
        for name in ('clean_confirmed', 'shape_prior_enabled'):
            for value in (1, None, np.bool_(True)):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.call(**{name: value})

    def test_invalid_shapes_types_and_nonfinite_data(self):
        for changes in ({'base_rgb': self.image.astype(np.float64)},
                        {'base_supported': self.known.astype(np.uint8)},
                        {'proposal': np.ones((2, 3), np.float32)},
                        {'proposal': np.zeros((0, 3), bool)},
                        {'unoccluded': self.visible[:, :2]},
                        {'background': np.full_like(self.image, np.nan)},
                        {'background': np.full_like(self.image, 256)},
                        {'background': self.background.astype(np.float64)},
                        {'base_rgb': np.full_like(self.image, np.inf)}):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                self.call(**changes)

    def test_noninteger_or_nontranslation_transform_rejected_even_disabled(self):
        for position in ([.5, 0], [np.nan, 0]):
            matrix = self.matrix.copy()
            matrix[:2, 2] = position
            with self.assertRaises(ValueError):
                self.call(matrix=matrix, shape_prior_enabled=False)
        matrix = self.matrix.copy()
        matrix[0, 0] = 2
        with self.assertRaises(ValueError):
            self.call(matrix=matrix)


if __name__ == '__main__':
    unittest.main()
