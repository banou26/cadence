import unittest

import numpy as np

from probes.probe_v9_chroma_motion_witnesses import compare_representations, neutral_chroma


def candidates():
    identity = np.eye(3)
    moved = np.eye(3)
    moved[0, 2] = 7
    return [dict(matrix=identity.tolist()), dict(matrix=moved.tolist())]


class ChromaMotionWitnessTests(unittest.TestCase):
    def measure(self, source, target):
        return compare_representations(source, target, (64, 64), candidates())

    def test_additive_common_channel_grain_cancels_without_spatial_blur(self):
        image = np.full((128, 128, 3), 120, np.float32)
        image[62:67, 64] = [35, 195, 110]
        rng = np.random.default_rng(617)
        grain = rng.integers(-12, 13, (128, 128, 1)).astype(np.float32)
        np.testing.assert_array_equal(neutral_chroma(image+grain), neutral_chroma(image))
        moving = np.roll(image, 7, axis=1)
        result = self.measure(image+grain, moving+grain)
        chroma = result['neutral_chroma']['levels'][0]
        self.assertEqual(chroma['status'], 'one_local_geometry_family')
        self.assertEqual(chroma['competitive_indices'], [1])
        self.assertEqual(chroma['candidates'][1]['mae'], 0.)

    def test_grayscale_moving_ink_is_unresolved_not_stationary(self):
        image = np.full((128, 128, 3), 140, np.float32)
        image[62:67, 64] = 20
        result = self.measure(image, np.roll(image, 7, axis=1))
        self.assertEqual(result['bgr']['levels'][0]['competitive_indices'], [1])
        self.assertEqual(result['neutral_chroma']['levels'][0]['status'], 'low_contrast')
        self.assertEqual(result['neutral_chroma']['levels'][0]['competitive_indices'], [0, 1])

    def test_colored_stationary_art_remains_stationary(self):
        image = np.full((128, 128, 3), 120, np.float32)
        image[52:76, 61:67] = [25, 185, 100]
        result = self.measure(image, image.copy())['neutral_chroma']['levels'][0]
        self.assertEqual(result['status'], 'one_local_geometry_family')
        self.assertEqual(result['competitive_indices'], [0])

    def test_colored_correlated_noise_is_not_removed(self):
        rng = np.random.default_rng(8)
        noise = rng.integers(-8, 9, (128, 128, 1)).astype(np.float32)*np.array([1., .5, 0.], np.float32)
        projected = neutral_chroma(120+noise)
        self.assertGreater(float(projected.std()), 1.)
        result = self.measure(120+noise, 120+noise)['neutral_chroma']['levels'][0]
        self.assertEqual(result['competitive_indices'], [0])
        self.assertEqual(result['status'], 'one_local_geometry_family')

    def test_color_aperture_remains_ambiguous_despite_high_contrast(self):
        yy = np.arange(128, dtype=np.float32)[:, None, None]
        image = np.broadcast_to(40+yy*np.array([1., .4, .2], np.float32), (128, 128, 3)).copy()
        result = self.measure(image, image.copy())['neutral_chroma']['levels'][0]
        self.assertGreater(result['source_spatial_rms'], 1.)
        self.assertEqual(result['competitive_indices'], [0, 1])
        self.assertEqual(result['status'], 'ambiguous_competing_geometry')

    def test_unequal_channel_clipping_breaks_common_mode_cancellation(self):
        image = np.full((2, 2, 3), [250, 120, 100], np.float32)
        clipped = np.clip(image+10, 0, 255)
        self.assertGreater(float(np.abs(neutral_chroma(clipped)-neutral_chroma(image)).max()), 1.)
        self.assertLess(float(neutral_chroma(image).min()), 0.)


if __name__ == '__main__':
    unittest.main()
