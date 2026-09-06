"""Independent projection algebra and color-versus-motion counterexamples."""
import unittest

import numpy as np

from probes.probe_v9_chroma_motion_witnesses import compare_representations, neutral_chroma
from probes.probe_v9_multiscale_motion_witnesses import PatchConfig, compare_patch, image_pyramid


def motions():
    moving = np.eye(3)
    moving[0, 2] = 4
    return [dict(matrix=np.eye(3).tolist()), dict(matrix=moving.tolist())]


def thin_pair(*, colored=True, noise=True):
    background = [50, 140, 50] if colored else [140, 140, 140]
    source = np.full((96, 96, 3), background, np.float32)
    target = source.copy()
    source[46:51, 48] = [70, 70, 70]
    target[46:51, 52] = [70, 70, 70]
    if noise:
        common = np.random.default_rng(2401).uniform(-12, 12, (96, 96, 1)).astype(np.float32)
        source += common
        target += common
    return source, target


class ChromaWitnessOracleTests(unittest.TestCase):
    def test_projection_matches_orthogonal_matrix_and_keeps_signed_coordinates(self):
        original = np.random.default_rng(106).uniform(40, 210, (19, 23, 3)).astype(np.float32)
        before = original.copy()
        p = np.eye(3)-np.ones((3, 3))/3
        expected = (original.astype(np.float64) @ p).astype(np.float32)
        result = neutral_chroma(original)
        np.testing.assert_allclose(result, expected, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(original, before)
        self.assertEqual(result.dtype, np.float32)
        self.assertLess(float(result.min()), 0)
        self.assertGreater(float(result.max()), 0)
        np.testing.assert_allclose(result.sum(axis=2), 0, atol=2e-5, rtol=0)

    def test_arbitrary_spatial_common_mode_cancels_without_neighbor_smoothing(self):
        rng = np.random.default_rng(527)
        original = rng.uniform(65, 180, (31, 29, 3)).astype(np.float32)
        common = rng.uniform(-20, 20, (31, 29, 1)).astype(np.float32)
        expected = neutral_chroma(original)
        np.testing.assert_allclose(neutral_chroma(original+common), expected, atol=2e-5, rtol=0)
        impulse = original.copy()
        impulse[15, 14, 0] += 10
        difference = neutral_chroma(impulse)-expected
        changed = np.any(difference != 0, axis=2)
        self.assertEqual(int(changed.sum()), 1)
        np.testing.assert_allclose(difference[15, 14], [20/3, -10/3, -10/3], atol=1e-5, rtol=0)

    def test_projection_is_idempotent_after_neutral_recentering(self):
        original = np.random.default_rng(92).uniform(80, 175, (17, 15, 3)).astype(np.float32)
        projected = neutral_chroma(original)
        np.testing.assert_allclose(neutral_chroma(projected+128), projected, atol=2e-5, rtol=0)

    def test_raw_grain_can_prefer_stationary_while_chroma_recovers_colored_single_pixel_width(self):
        source, target = thin_pair()
        result = compare_representations(source, target, (48, 48), motions())
        raw, chroma = (result[name]['levels'][0] for name in ('bgr', 'neutral_chroma'))
        self.assertEqual(raw['status'], 'one_local_geometry_family')
        self.assertEqual(raw['competitive_indices'], [0])
        self.assertEqual(chroma['status'], 'one_local_geometry_family')
        self.assertEqual(chroma['competitive_indices'], [1])
        self.assertLess(chroma['candidates'][1]['mae'], 1e-5)
        config = PatchConfig()
        coarse = compare_patch(image_pyramid(source, config), image_pyramid(target, config),
                               (48, 48), motions(), config)['levels'][-1]
        self.assertEqual(coarse['sigma'], 4.)
        self.assertEqual(coarse['status'], 'low_contrast')
        self.assertEqual(coarse['competitive_indices'], [0, 1])

    def test_grayscale_failure_stays_unresolved_even_when_raw_metric_is_misled(self):
        result = compare_representations(*thin_pair(colored=False), (48, 48), motions())
        raw, chroma = (result[name]['levels'][0] for name in ('bgr', 'neutral_chroma'))
        self.assertEqual(raw['competitive_indices'], [0])
        self.assertEqual(chroma['status'], 'low_contrast')
        self.assertEqual(chroma['competitive_indices'], [0, 1])
        self.assertEqual(chroma['source_spatial_rms'], 0.)

    def test_colored_noise_and_unequal_clipping_leave_exact_predicted_residuals(self):
        original = np.full((17, 13, 3), [100, 120, 90], np.float32)
        noise = np.random.default_rng(192).integers(-10, 11, (17, 13, 1)).astype(np.float32)
        colored = noise*np.array([1., .75, 1.25], np.float32)
        residual = neutral_chroma(original+colored)-neutral_chroma(original)
        np.testing.assert_allclose(residual, noise*np.array([0, -.25, .25]), atol=1e-5, rtol=0)
        bright = np.full((2, 3, 3), [250, 120, 60], np.float32)
        residual = neutral_chroma(np.clip(bright+20, 0, 255))-neutral_chroma(bright)
        np.testing.assert_allclose(residual, np.broadcast_to([-10, 5, 5], residual.shape), atol=1e-5, rtol=0)

    def test_border_and_uniform_color_do_not_become_motion_support(self):
        image = np.full((96, 96, 3), [60, 150, 90], np.float32)
        result = compare_representations(image, image, (48, 48), motions())
        self.assertEqual(result['neutral_chroma']['levels'][0]['status'], 'low_contrast')
        border = compare_representations(image, image, (4, 4), motions())
        self.assertEqual(border['neutral_chroma']['levels'][0]['status'], 'source_border')


if __name__ == '__main__':
    unittest.main()
