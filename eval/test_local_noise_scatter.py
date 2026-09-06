"""Training-only scatter controls; supplied background/null tiles are conditional."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import unittest

import cv2
import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.local_noise_scatter import estimate_local_noise_scatter
from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise


CONFIG = NoiseCalibrationConfig(tile_size=12, coarse_sigma=1.)
SOURCE_IDS = (2, 7, 11)


def observations(residuals):
    result = []
    for source_id, residual in zip(SOURCE_IDS, residuals):
        background = np.full(residual.shape, 128., np.float32)
        result.append(CompositeObservation(source_id, 'supplied-null-control', source_id / 24.,
            background + residual, background, np.eye(3), np.ones(residual.shape[:2], bool)))
    return tuple(result)


def direct_scatter(source, calibration, radius=1):
    """Independent explicit H matrix oracle, used only to verify this statistic."""
    width = 2 * radius + 1
    n = width ** 2
    centering = np.eye(n) - np.ones((n, n)) / n
    means = []
    for observation, frame in zip(source, calibration.diagnostics['frames']):
        for tile in frame['tiles']:
            y, x, size = tile['y'], tile['x'], tile['size']
            values = (observation.image[y:y + size, x:x + size].astype(np.float64)
                      - observation.background[y:y + size, x:x + size]) / 255.
            windows = []
            for row in range(size - width + 1):
                for col in range(size - width + 1):
                    window = values[row:row + width, col:col + width].reshape(n, 3)
                    windows.append(window.T @ centering @ window)
            means.append(np.mean(windows, axis=0))
    median = np.median(means, axis=0)
    median = (median + median.T) / 2
    eigenvalues, vectors = np.linalg.eigh(median)
    return (vectors * np.maximum(eigenvalues, 0)) @ vectors.T


class LocalNoiseScatterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(19271)
        cls.zero = observations(np.zeros((3, 54, 54, 3), np.float32))
        shared = rng.normal(0, 2., (3, 54, 54, 1)).astype(np.float32)
        cls.shared = observations(np.repeat(shared, 3, axis=3))
        cls.independent = observations(rng.normal(0, 2., (3, 54, 54, 3)).astype(np.float32))
        correlated = []
        for _ in SOURCE_IDS:
            field = cv2.GaussianBlur(rng.normal(size=(54, 54, 3)), (0, 0), 1.)
            field *= 2. / field.std(axis=(0, 1), keepdims=True)
            correlated.append(field.astype(np.float32))
        cls.correlated = observations(correlated)
        cls.calibrations = {name: calibrate_noise(getattr(cls, name), config=CONFIG)
                            for name in ('zero', 'shared', 'independent', 'correlated')}

    def test_explicit_centering_oracle_and_normalized_units(self):
        calibration = self.calibrations['independent']
        result = estimate_local_noise_scatter(iter(self.independent), calibration=calibration)
        np.testing.assert_allclose(result.scatter, direct_scatter(self.independent, calibration),
                                   rtol=1e-12, atol=1e-18)
        self.assertEqual(result.window_pixels, 9)
        self.assertEqual(result.source_ids, SOURCE_IDS)
        self.assertEqual(result.selected_tile_observations, calibration.diagnostics['selected_tile_observations'])
        self.assertEqual(result.window_count, result.selected_tile_observations * 100)
        self.assertIsNone(result.summary()['independent_sample_count'])

    def test_zero_noise_and_constant_context_bias_have_zero_centered_scatter(self):
        for bias in (0., 2.):
            source = observations(np.full((3, 54, 54, 3), bias, np.float32))
            calibration = calibrate_noise(source, config=CONFIG)
            self.assertTrue(calibration.reliable)
            result = estimate_local_noise_scatter(source, calibration=calibration)
            np.testing.assert_allclose(result.scatter, 0., atol=1e-30)
            if bias:
                self.assertEqual(calibration.diagnostics['selected_tile_mean_bgr_median'], [2., 2., 2.])

    def test_shared_bgr_noise_retains_rank_one_without_diagonal_floor(self):
        result = estimate_local_noise_scatter(self.shared, calibration=self.calibrations['shared'])
        self.assertGreater(result.scatter[0, 0], 0)
        np.testing.assert_allclose(result.scatter, np.full((3, 3), result.scatter[0, 0]), atol=1e-18)
        values = np.linalg.eigvalsh(result.scatter)
        self.assertLess(abs(values[0]) + abs(values[1]), values[2] * 1e-12)

    def test_independent_colors_do_not_become_shared(self):
        result = estimate_local_noise_scatter(self.independent, calibration=self.calibrations['independent'])
        expected = (9 - 1) * 2. ** 2 / 255. ** 2
        np.testing.assert_allclose(np.diag(result.scatter), expected, rtol=.15)
        off_diagonal = result.scatter - np.diag(np.diag(result.scatter))
        self.assertLess(np.abs(off_diagonal).max(), expected * .15)

    def test_correlation_aggregation_preserves_independent_colors_and_original_default(self):
        calibration = self.calibrations['independent']
        original = estimate_local_noise_scatter(self.independent, calibration=calibration)
        explicit = estimate_local_noise_scatter(self.independent, calibration=calibration, aggregation='componentwise')
        np.testing.assert_array_equal(original.scatter, explicit.scatter)
        self.assertEqual(original.summary(), explicit.summary())
        result = estimate_local_noise_scatter(self.independent, calibration=calibration, aggregation='correlation')
        expected = 8 * 2. ** 2 / 255. ** 2
        np.testing.assert_allclose(np.diag(result.scatter), expected, rtol=.15)
        self.assertLess(np.abs(result.scatter - np.diag(np.diag(result.scatter))).max(), expected * .15)
        self.assertEqual(result.summary()['aggregation'], 'correlation')
        self.assertEqual(result.window_count, original.window_count)
        self.assertEqual([tile.summary() for tile in result.tiles], [tile.summary() for tile in original.tiles])

    def test_majority_shared_minority_nonshared_tiles_do_not_lift_correlation_rank(self):
        source = []
        checker = ((np.indices((12, 12)).sum(axis=0) % 2) * 2 - 1)[..., None]
        for observation in self.shared:
            image = observation.image.copy()
            for x in (3, 15):
                image[3:15, x:x + 12] += checker * np.array([3., -2., 1.])
            source.append(replace(observation, image=image))
        calibration = calibrate_noise(source, config=CONFIG)
        old = estimate_local_noise_scatter(source, calibration=calibration)
        result = estimate_local_noise_scatter(source, calibration=calibration, aggregation='correlation')
        eigenvalues = np.array([np.linalg.eigvalsh(tile.scatter) for tile in result.tiles])
        rank_one = eigenvalues[:, 1] < eigenvalues[:, 2] * 1e-8
        self.assertGreater(rank_one.sum(), len(rank_one) / 2)
        old_values, values = np.linalg.eigvalsh(old.scatter), np.linalg.eigvalsh(result.scatter)
        self.assertGreater(old_values[1], old_values[2] * .001)
        self.assertLess(abs(values[0]) + abs(values[1]), values[2] * 1e-8)
        self.assertEqual(result.source_ids, old.source_ids)
        self.assertEqual(result.window_count, old.window_count)
        self.assertEqual([tile.summary() for tile in result.tiles], [tile.summary() for tile in old.tiles])

    def test_correlation_handles_zero_tiles_and_zero_channels_without_false_independence(self):
        checker = ((np.indices((12, 12)).sum(axis=0) % 2) * 2 - 1)[..., None]
        for vector, zero_half in (([1., 1., 1.], True), ([0., 1., 1.], False), ([0., 0., 0.], False)):
            residuals = np.zeros((3, 54, 54, 3), np.float32)
            count = 0
            for frame in residuals:
                for y in (3, 15, 27, 39):
                    for x in (3, 15, 27, 39):
                        if not zero_half or count % 2:
                            frame[y:y + 12, x:x + 12] = checker * np.asarray(vector)
                        count += 1
            source = observations(residuals)
            calibration = calibrate_noise(source, config=CONFIG)
            result = estimate_local_noise_scatter(source, calibration=calibration, aggregation='correlation')
            expected = (9 - 1 / 9) / 255. ** 2 * (.5 if zero_half else 1)
            np.testing.assert_allclose(result.scatter, expected * np.outer(vector, vector), atol=1e-18)
            self.assertEqual(result.selected_tile_observations, 48)
            json.dumps(result.summary(), allow_nan=False)

    def test_correlation_uses_actual_tiles_not_calibrated_sigma_or_covariance_shortcut(self):
        calibration = self.calibrations['shared']
        original = estimate_local_noise_scatter(self.shared, calibration=calibration, aggregation='correlation')
        altered = replace(calibration, bgr_covariance=np.eye(3), bgr_sigma=np.ones(3), pooled_sigma=1e6)
        result = estimate_local_noise_scatter(self.shared, calibration=altered, aggregation='correlation')
        np.testing.assert_array_equal(original.scatter, result.scatter)
        self.assertEqual(original.summary(), result.summary())

    def test_spatial_correlation_is_measured_not_replaced_by_independent_pixel_formula(self):
        calibration = self.calibrations['correlated']
        result = estimate_local_noise_scatter(self.correlated, calibration=calibration)
        independent_formula = 8 * calibration.bgr_covariance / 255. ** 2
        self.assertTrue(np.all(np.diag(result.scatter) < .7 * np.diag(independent_formula)))
        np.testing.assert_allclose(result.scatter, direct_scatter(self.correlated, calibration),
                                   rtol=1e-12, atol=1e-18)

    def test_poisoning_everything_outside_selected_tiles_is_invariant(self):
        calibration = self.calibrations['shared']
        poisoned = []
        for observation, frame in zip(self.shared, calibration.diagnostics['frames']):
            selected = np.zeros(observation.unoccluded.shape, bool)
            for tile in frame['tiles']:
                y, x, size = tile['y'], tile['x'], tile['size']
                selected[y:y + size, x:x + size] = True
            image, background = observation.image.copy(), observation.background.copy()
            image[~selected], background[~selected] = 250., 1.
            poisoned.append(replace(observation, image=image, background=background, unoccluded=selected))
        first = estimate_local_noise_scatter(self.shared, calibration=calibration)
        second = estimate_local_noise_scatter(poisoned, calibration=calibration)
        np.testing.assert_array_equal(first.scatter, second.scatter)
        self.assertEqual(first.summary(), second.summary())

    def test_missing_duplicate_out_of_order_extra_or_wrong_sources_are_rejected(self):
        calibration = self.calibrations['shared']
        invalid = (self.shared[:-1], self.shared[1:], self.shared + (self.shared[-1],),
                   (self.shared[0], self.shared[0], self.shared[2]), self.shared[::-1], ())
        for stream in invalid:
            with self.subTest(ids=[item.source_id for item in stream]):
                with self.assertRaisesRegex(ValueError, 'source IDs|calibration IDs'):
                    estimate_local_noise_scatter(stream, calibration=calibration)

    def test_insufficient_or_inconsistent_calibration_is_rejected(self):
        calibration = self.calibrations['shared']
        with self.assertRaisesRegex(ValueError, 'reliable'):
            estimate_local_noise_scatter(self.shared, calibration=replace(calibration, reliable=False))
        diagnostics = deepcopy(calibration.diagnostics)
        diagnostics['selected_tile_observations'] += 1
        with self.assertRaisesRegex(ValueError, 'coverage'):
            estimate_local_noise_scatter(self.shared, calibration=replace(calibration, diagnostics=diagnostics))
        for radius in (0, True, 1.5, 6):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                estimate_local_noise_scatter(self.shared, calibration=calibration, radius=radius)
        for aggregation in (None, True, 1, [], 'median', 'Correlation'):
            with self.subTest(aggregation=aggregation), self.assertRaisesRegex(ValueError, 'aggregation'):
                estimate_local_noise_scatter(self.shared, calibration=calibration, aggregation=aggregation)

    def test_changed_selected_visibility_or_bounds_are_rejected(self):
        calibration = self.calibrations['shared']
        tile = calibration.diagnostics['frames'][0]['tiles'][0]
        visible = self.shared[0].unoccluded.copy()
        visible[tile['y'], tile['x']] = False
        with self.assertRaisesRegex(ValueError, 'unoccluded'):
            estimate_local_noise_scatter((replace(self.shared[0], unoccluded=visible), *self.shared[1:]),
                                         calibration=calibration)
        diagnostics = deepcopy(calibration.diagnostics)
        diagnostics['frames'][0]['tiles'][0]['y'] = 100
        with self.assertRaisesRegex(ValueError, 'viewport'):
            estimate_local_noise_scatter(self.shared, calibration=replace(calibration, diagnostics=diagnostics))

    def test_componentwise_median_psd_projection_is_reported(self):
        residuals = np.zeros((3, 54, 54, 3), np.float32)
        checker = ((np.indices((12, 12)).sum(axis=0) % 2) * 2 - 1)[..., None]
        vectors = np.array([[1., 1., 1.], [1., 1., -1.], [1., -1., 1.]])
        count = 0
        for frame in residuals:
            for y in (3, 15, 27, 39):
                for x in (3, 15, 27, 39):
                    frame[y:y + 12, x:x + 12] = checker * vectors[count % 3]
                    count += 1
        source = observations(residuals)
        calibration = calibrate_noise(source, config=CONFIG)
        for aggregation in ('componentwise', 'correlation'):
            result = estimate_local_noise_scatter(source, calibration=calibration, aggregation=aggregation)
            self.assertLess(result.minimum_eigenvalue_before_projection, -1e-5)
            self.assertGreater(result.psd_projection_frobenius, 1e-5)
            self.assertGreaterEqual(np.linalg.eigvalsh(result.scatter).min(), -1e-18)

    def test_result_and_tile_arrays_are_immutable_and_summary_json_safe(self):
        result = estimate_local_noise_scatter(self.zero, calibration=self.calibrations['zero'], radius=np.int64(1))
        with self.assertRaises(FrozenInstanceError):
            result.radius = 2
        for array in (result.scatter, result.tiles[0].scatter):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        json.dumps(result.summary(), allow_nan=False)


if __name__ == '__main__':
    unittest.main()
