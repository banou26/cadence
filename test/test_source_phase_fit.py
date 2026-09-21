import unittest
from unittest.mock import patch

import cv2
import numpy as np

from source_phase_fit import analysis_samples, crop_original, fit_source_phase, jitter_diagnostics, translation_errors


class SourcePhaseFitTests(unittest.TestCase):
    def fixture(self, translation=(.375, -.25), noise=0.):
        rng = np.random.default_rng(481)
        rgb = cv2.GaussianBlur(rng.uniform(20, 235, (256, 256, 3)).astype(np.float32), (3, 3), .5)
        source = np.rint(rgb * 257).astype(np.uint16)
        warp = np.array([[1, 0, translation[0]], [0, 1, translation[1]]], np.float32)
        target = cv2.warpAffine(source, warp, (256, 256), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101)
        if noise:
            target = np.clip(np.rint(target.astype(float) + rng.normal(0, noise * 257, target.shape)),
                             0, 65535).astype(np.uint16)
        alpha = np.zeros((256, 256), bool)
        alpha[8:-8, 8:-8] = True
        return source, target, alpha, np.ones(alpha.shape, bool)

    def test_known_translation_and_sampling_sign(self):
        args = self.fixture()
        result = fit_source_phase(*args)
        self.assertTrue(result['accepted'], result['reason'])
        np.testing.assert_allclose(result['selected_translation'], [.375, -.25], atol=.055)
        np.testing.assert_allclose(result['selected_sampling_phase'], -np.array(result['selected_translation']))

    def test_camera_is_not_an_optimizer_seed_or_automatic_answer(self):
        args = self.fixture()
        before = fit_source_phase(*args, camera_translation=[-.7, .7])
        after = fit_source_phase(*args, camera_translation=[.7, -.7])
        self.assertEqual(before['selected_translation'], after['selected_translation'])
        self.assertTrue(before['accepted'])

    def test_grain_changes_analysis_but_never_rgb(self):
        args = self.fixture(noise=2.)
        originals = [array.copy() for array in args]
        result = fit_source_phase(*args)
        self.assertTrue(result['accepted'], result['reason'])
        np.testing.assert_allclose(result['selected_translation'], [.375, -.25], atol=.075)
        for old, current in zip(originals, args):
            np.testing.assert_array_equal(old, current)

    def test_exact_home_stays_exact_zero_even_with_wrong_camera(self):
        source, _, alpha, visible = self.fixture()
        result = fit_source_phase(source, source, alpha, visible, is_home=True, camera_translation=[.5, -.5])
        self.assertTrue(result['accepted'])
        self.assertEqual(result['selected_translation'], [0., 0.])
        self.assertEqual(result['reason'], 'exact_source_home')

    def test_identical_nonhome_source_does_not_invent_motion(self):
        source, _, alpha, visible = self.fixture()
        result = fit_source_phase(source, source, alpha, visible)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['selected_translation'], [0., 0.])

    def test_independent_grain_without_motion_keeps_exact_zero(self):
        result = fit_source_phase(*self.fixture(translation=(0., 0.), noise=2.))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['selected_translation'], [0., 0.])

    def test_false_home_identity_is_refused(self):
        with self.assertRaises(ValueError):
            fit_source_phase(*self.fixture(), is_home=True)

    def test_flat_texture_refuses(self):
        args = list(self.fixture())
        args[0][:] = args[1][:] = 100 * 257
        result = fit_source_phase(*args)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['selected_translation'], [0., 0.])

    def test_single_orientation_is_unobservable_in_two_dimensions(self):
        source, _, alpha, visible = self.fixture()
        stripe = (120 + 70 * np.sin(np.arange(256) / 5)).astype(np.float32)
        source[:] = np.rint(stripe[None, :, None] * 257).astype(np.uint16)
        result = fit_source_phase(source, source, alpha, visible)
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'unobservable_translation_or_aperture')

    def test_larger_motion_is_not_clipped_into_a_small_accepted_shift(self):
        result = fit_source_phase(*self.fixture(translation=(1.4, 0.)))
        self.assertFalse(result['accepted'])
        self.assertEqual(result['selected_translation'], [0., 0.])

    def test_negative_or_nonfinite_correlation_cannot_certify_registration(self):
        for correlation in (-.99, float('nan')):
            with self.subTest(correlation=correlation):
                with patch('source_phase_fit.cv2.findTransformECC',
                           return_value=(correlation, np.eye(2, 3, dtype=np.float32))):
                    result = fit_source_phase(*self.fixture())
                self.assertFalse(result['accepted'])
                self.assertEqual(result['reason'], 'ecc_unreliable_or_outside_bound')

    def test_changed_drawing_is_not_accepted_as_translation(self):
        source, target, alpha, visible = self.fixture()
        target = np.roll(target, 30, axis=0).copy()
        result = fit_source_phase(source, target, alpha, visible)
        self.assertFalse(result['accepted'])

    def test_disagreeing_spatial_motion_is_not_one_translation(self):
        source, target, alpha, visible = self.fixture(translation=(.5, .5))
        opposite = cv2.warpAffine(source, np.array([[1, 0, -.5], [0, 1, -.5]], np.float32),
                                  (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        target[128:] = opposite[128:]
        result = fit_source_phase(source, target, alpha, visible)
        self.assertFalse(result['accepted'])

    def test_changed_holdout_rejects_without_becoming_fit_training(self):
        source, target, alpha, visible = self.fixture()
        before = fit_source_phase(source, target, alpha, visible)
        held = analysis_samples(source, target, alpha, visible)['masks'][1]
        target[held] = 65535 - target[held]
        after = fit_source_phase(source, target, alpha, visible)
        self.assertFalse(after['accepted'])
        np.testing.assert_allclose(before['ecc']['translation'], after['ecc']['translation'], atol=1e-5)

    def test_holdout_blocks_are_spatially_separated(self):
        data = analysis_samples(*self.fixture())
        train, held = data['masks']
        expanded = cv2.dilate(train.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        self.assertFalse((expanded & held).any())

    def test_crop_visibility_never_repeats_source_borders(self):
        frame = np.full((8, 9, 3), 123 * 257, np.uint16)
        cropped, visible = crop_original(frame, (-2, 6), (5, 6))
        self.assertEqual(int(visible.sum()), 8)
        self.assertFalse(cropped[~visible].any())
        self.assertTrue((cropped[visible] == 123 * 257).all())

    def test_translation_score_enforces_bound(self):
        data = analysis_samples(*self.fixture())
        with self.assertRaises(ValueError):
            translation_errors(*data['images'], data['points'][0], [.751, 0])

    def test_jitter_excludes_drawing_changes_and_gaps(self):
        rows = [dict(layer=1, state=0 if i < 3 else 1, frame=i, x=i, y=0,
                     selected_translation=[0., 0.]) for i in range(5)]
        result = jitter_diagnostics(rows)
        self.assertEqual(len(result['triplets']), 1)
        self.assertEqual(result['selected_mean_acceleration'], 0.)


if __name__ == '__main__':
    unittest.main()
