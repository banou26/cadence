"""Independent noise controls; no fixture truth or noise level enters calibration."""
import json
import unittest

import cv2
import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise


def observations(*, shared=False, sigma=1.8, temporal=.0, spatial=.0, foreground=True, gaps=None):
    rng = np.random.default_rng(819)
    shape = (192, 256)
    y, x = np.indices(shape)
    background = np.stack((60 + x * .3, 80 + y * .2, 70 + (x + y) * .2), axis=2).astype(np.float32)
    previous = np.zeros((*shape, 1 if shared else 3), np.float32)
    selected = set(range(8)) if gaps is None else set(gaps)
    for index in range(8):
        innovation = rng.normal(size=previous.shape).astype(np.float32)
        if spatial:
            innovation = cv2.GaussianBlur(innovation, (0, 0), spatial)
            if innovation.ndim == 2:
                innovation = innovation[..., None]
        innovation /= np.std(innovation, axis=(0, 1), keepdims=True)
        previous = temporal * previous + np.sqrt(1 - temporal ** 2) * innovation
        noise = np.repeat(previous, 3, axis=2) if shared else previous
        image = background + sigma * noise
        if foreground:
            image[65:120, 70:140] = np.array([210., 40., 185.]) + sigma * noise[65:120, 70:140]
            cv2.line(image, (73, 70), (135, 115), (10., 240., 25.), 2)
        if index in selected:
            yield CompositeObservation(index, 'candidate', index / 24, image, background,
                                       np.eye(3), np.ones(shape, bool))


class NoiseCalibrationTests(unittest.TestCase):
    def test_zero_noise_despite_supplied_background_gradients_and_foreground(self):
        result = calibrate_noise(observations(sigma=0.))
        self.assertTrue(result.reliable)
        self.assertEqual(result.status, 'measured_zero_centered_variance')
        np.testing.assert_array_equal(result.bgr_covariance, np.zeros((3, 3)))
        self.assertEqual(result.pooled_sigma, 0.)
        json.dumps(result.summary(), allow_nan=False)

    def test_shared_bgr_noise_is_singular_not_three_independent_measurements(self):
        result = calibrate_noise(observations(shared=True))
        self.assertTrue(result.reliable)
        np.testing.assert_allclose(result.bgr_sigma, 1.8, atol=.12)
        correlation = result.bgr_covariance / np.outer(result.bgr_sigma, result.bgr_sigma)
        np.testing.assert_allclose(correlation, 1., atol=1e-5)
        self.assertLess(np.linalg.eigvalsh(result.bgr_covariance)[1], 1e-7)
        self.assertIsNone(result.diagnostics['independent_sample_count'])

    def test_independent_channel_noise_keeps_low_cross_covariance(self):
        result = calibrate_noise(observations(shared=False))
        np.testing.assert_allclose(result.bgr_sigma, 1.8, atol=.12)
        correlation = result.bgr_covariance / np.outer(result.bgr_sigma, result.bgr_sigma)
        np.testing.assert_allclose(correlation, np.eye(3), atol=.08)

    def test_spatial_and_temporal_dependence_are_measured_at_actual_lags(self):
        result = calibrate_noise(observations(shared=True, temporal=.65, spatial=.8, gaps=[0, 2, 3, 5, 6, 7]))
        self.assertTrue(result.reliable)
        self.assertGreater(result.spatial['x'][0]['bgr_correlation'][0], .5)
        self.assertLess(result.spatial['x'][-1]['bgr_correlation'][0], .15)
        self.assertGreater(result.temporal['1']['bgr_correlation'][0], .55)
        self.assertLess(result.temporal['1']['bgr_correlation'][0], .75)
        self.assertGreater(result.temporal['2']['bgr_correlation'][0], .30)
        self.assertLess(result.temporal['2']['bgr_correlation'][0], .55)
        self.assertEqual(result.diagnostics['source_ids'], [0, 2, 3, 5, 6, 7])

    def test_fine_authored_structure_is_not_claimed_provably_separate_from_noise(self):
        y, x = np.indices((192, 256))
        background = np.full((192, 256, 3), 100., np.float32)
        authored = np.repeat((2. * ((x + y) % 2 * 2 - 1))[..., None], 3, axis=2)
        frames = [CompositeObservation(index, 'authored', index / 24, background + authored, background,
                  np.eye(3), np.ones(background.shape[:2], bool)) for index in range(3)]
        result = calibrate_noise(iter(frames))
        self.assertGreater(result.pooled_sigma, 1.9)
        self.assertEqual(result.status, 'conditional_background_null_calibration')
        self.assertTrue(any('Fine authored texture' in line for line in result.diagnostics['limitations']))
        self.assertIsNone(result.diagnostics['statistical_confidence_interval'])

    def test_constant_context_bias_is_not_reported_as_zero_residual(self):
        background = np.full((192, 256, 3), 100., np.float32)
        frames = [CompositeObservation(index, 'biased', index / 24, background + 2., background,
                  np.eye(3), np.ones(background.shape[:2], bool)) for index in range(3)]
        result = calibrate_noise(iter(frames))
        self.assertEqual(result.pooled_sigma, 0.)
        self.assertEqual(result.status, 'measured_zero_centered_variance')
        self.assertEqual(result.diagnostics['selected_tile_mean_bgr_median'], [2., 2., 2.])

    def test_mixed_zero_and_shared_tiles_preserve_median_variance(self):
        background = np.full((68, 100, 3), 100., np.float32)
        residual = np.zeros_like(background)
        for y in range(2, 66, 16):
            for x in (50, 66, 82):
                yy, xx = np.indices((16, 16))
                residual[y:y + 16, x:x + 16] = (((xx + yy) % 2) * 2 - 1)[..., None]
        frames = [CompositeObservation(index, 'mixed', index / 24, background + residual, background,
                  np.eye(3), np.ones(background.shape[:2], bool)) for index in range(3)]
        config = NoiseCalibrationConfig(tile_size=16, coarse_sigma=.5, minimum_distinct_tiles=12)
        result = calibrate_noise(iter(frames), config=config)
        expected_variance = .5 * 256 / 255
        np.testing.assert_allclose(np.diag(result.bgr_covariance), expected_variance, atol=1e-10)
        np.testing.assert_allclose(result.bgr_covariance, expected_variance, atol=1e-10)

    def test_numpy_config_scalars_serialize_as_plain_json(self):
        result = calibrate_noise(observations(), config=NoiseCalibrationConfig(tile_size=np.int64(32)))
        json.dumps(result.summary(), allow_nan=False)

    def test_no_null_region_stays_uncalibrated(self):
        background = np.full((128, 192, 3), 40., np.float32)
        frames = [CompositeObservation(index, 'covered', index / 24, background + 90, background,
                    np.eye(3), np.ones(background.shape[:2], bool)) for index in range(3)]
        result = calibrate_noise(iter(frames))
        self.assertFalse(result.reliable)
        self.assertEqual(result.status, 'no_background_null_candidates')
        self.assertIsNone(result.summary()['bgr_covariance'])
        json.dumps(result.summary(), allow_nan=False)

    def test_invalid_order_and_empty_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_noise([])
        frames = list(observations())[:2]
        with self.assertRaises(ValueError):
            calibrate_noise(frames[::-1])
        with self.assertRaises(ValueError):
            calibrate_noise([None])
        with self.assertRaises(ValueError):
            NoiseCalibrationConfig(lags=(32,))


if __name__ == '__main__':
    unittest.main()
