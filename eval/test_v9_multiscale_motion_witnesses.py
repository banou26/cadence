import unittest

import cv2
import numpy as np

from probes.probe_v9_multiscale_motion_witnesses import PatchConfig, compare_patch, image_pyramid


def translate(dx):
    matrix = np.eye(3)
    matrix[0, 2] = dx
    return dict(matrix=matrix.tolist())


class MultiscaleMotionWitnessTests(unittest.TestCase):
    def measure(self, source, target, point=(64, 64), candidates=None):
        config = PatchConfig()
        return compare_patch(image_pyramid(source, config), image_pyramid(target, config), point,
                             [translate(0), translate(7)] if candidates is None else candidates, config)

    def test_correlated_screen_grain_does_not_become_coarse_stationary_content(self):
        rng = np.random.default_rng(14)
        grain = cv2.GaussianBlur(rng.normal(0, 1.7, (128, 128)).astype(np.float32), (3, 3), .65)
        source = np.repeat((100+grain)[..., None], 3, axis=2)
        target = source.copy()
        measured = self.measure(source, target)
        self.assertEqual(measured['levels'][-1]['status'], 'low_contrast')
        self.assertIn(0, measured['levels'][0]['competitive_indices'])

    def test_real_stationary_art_stays_a_supported_family(self):
        source = np.full((128, 128, 3), 160, np.float32)
        source[50:78, 60:68] = 20
        measured = self.measure(source, source.copy())
        for level in measured['levels']:
            self.assertEqual(level['status'], 'one_local_geometry_family')
            self.assertEqual(level['competitive_indices'], [0])

    def test_moving_content_with_stationary_grain_can_reject_zero_shift(self):
        yy, xx = np.mgrid[:128, :128]
        clean = (100+15*np.sin(xx/8)+10*np.cos(yy/11)).astype(np.float32)
        shifted = np.roll(clean, 7, axis=1)
        rng = np.random.default_rng(13)
        grain = cv2.GaussianBlur(rng.normal(0, 2, clean.shape).astype(np.float32), (3, 3), .65)
        source = np.repeat((clean+grain)[..., None], 3, axis=2)
        target = np.repeat((shifted+grain)[..., None], 3, axis=2)
        measured = self.measure(source, target)
        self.assertEqual(measured['levels'][-1]['competitive_indices'], [1])
        self.assertEqual(measured['levels'][-1]['status'], 'one_local_geometry_family')

    def test_tiny_moving_thin_art_can_become_unresolved_at_coarse_scale(self):
        source = np.full((128, 128, 3), 160, np.float32)
        source[62:67, 64] = 80
        target = np.roll(source, 7, axis=1)
        measured = self.measure(source, target)
        self.assertEqual(measured['levels'][0]['competitive_indices'], [1])
        self.assertEqual(measured['levels'][0]['status'], 'one_local_geometry_family')
        self.assertEqual(measured['levels'][-1]['status'], 'low_contrast')

    def test_uniform_patch_is_ambiguous_not_stationary_material(self):
        source = np.full((128, 128, 3), 100, np.float32)
        measured = self.measure(source, source.copy())
        for level in measured['levels']:
            self.assertEqual(level['status'], 'low_contrast')
            self.assertEqual(level['competitive_indices'], [0, 1])

    def test_borders_and_invalid_competitors_remain_explicit(self):
        source = np.full((128, 128, 3), 100, np.float32)
        measured = self.measure(source, source.copy(), point=(14, 40))
        self.assertEqual(measured['levels'][-1]['status'], 'source_border')
        invalid = np.zeros((3, 3)).tolist()
        measured = self.measure(source, source.copy(), candidates=[translate(0), dict(matrix=invalid)])
        self.assertEqual(measured['levels'][0]['status'], 'incomplete_competitor_coverage')
        self.assertEqual(measured['levels'][0]['candidates'][1]['status'], 'invalid_transform')


if __name__ == '__main__':
    unittest.main()
