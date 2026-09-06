"""Fixed positive/negative controls for certified-null spatial conditioning."""
from dataclasses import replace
import json
import unittest

import cv2
import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.screen_grain_conditioning import ConditionedObservation, ScreenGrainConfig, fit_screen_grain
from cadence.spatial_screen_grain import (STENCIL_XY, SpatialGrainConfig, SpatialGrainPrediction,
    fit_spatial_screen_grain, merge_spatial_prediction)


CONFIG = SpatialGrainConfig(minimum_training_paths=128, maximum_training_paths=1024,
    minimum_validation_paths=128, maximum_validation_paths=1024, spatial_block_size=8, block_guard=1)


def controls(kind='correlated'):
    rng = np.random.default_rng(84627)
    shape = (48, 72, 3)
    yy, xx = np.indices(shape[:2])
    validation_blocks = ((xx//8+yy//8) % 2) != 0
    checker = np.where((xx+yy) % 2 == 0, 1., -1.)

    def spatial_noise():
        value = rng.normal(size=shape)
        if kind != 'iid':
            value = cv2.GaussianBlur(value, (0, 0), .9)
            value /= value.std(axis=(0, 1), keepdims=True)
        return value

    shared = spatial_noise()
    obs, truth = [], []
    for t in range(6):
        grain = spatial_noise() if kind == 'iid' else np.sqrt(.5)*(shared+spatial_noise())
        if kind == 'validation_ood':
            grain[validation_blocks] *= checker[validation_blocks, None]
        if kind == 'clean':
            grain[:] = 0
        background = np.full(shape, 100., np.float32)
        image = background+grain
        dx, dy = 6+8*t, 18
        image[dy:dy+12, dx:dx+10] += [20., -10., 15.]
        matrix = np.eye(3)
        matrix[:2, 2] = [dx, dy]
        obs.append(CompositeObservation(t, 'a', t/24, image.astype(np.float32), background,
            matrix, np.ones(shape[:2], bool)))
        truth.append(grain)
    return obs, np.asarray(truth)


class SpatialScreenGrainTests(unittest.TestCase):
    def fit(self, obs, config=CONFIG):
        return fit_spatial_screen_grain(lambda: iter(obs), (12, 10), precision=np.eye(3),
            original_noise_energy=3., outside_known=True, config=config)

    def test_correlated_space_time_has_validated_increment_without_smoothing_art(self):
        obs, grain = controls()
        model = self.fit(obs)
        self.assertTrue(model.spatial_accepted.any())
        self.assertEqual(model.covariance.shape, (90, 90))
        self.assertEqual(tuple(map(tuple, model.report['stencil_xy'])), STENCIL_XY)
        accepted = [q for p in model.report['patterns'] for q in p['queries'] if q['spatial_accepted']]
        for q in accepted:
            self.assertLessEqual(q['spatial_validation_energy'], .95*q['comparison_energy'])
        temporal = fit_screen_grain(lambda: iter(obs), (12, 10), precision=np.eye(3),
            original_noise_energy=3., outside_known=True, config=ScreenGrainConfig(
                minimum_training_paths=128, maximum_training_paths=1024, minimum_validation_paths=128,
                maximum_validation_paths=1024, spatial_block_size=8, block_guard=1))
        mask = model.spatial_accepted
        old_error = np.mean((grain-temporal.predictions)[mask]**2)
        new_error = np.mean((grain-model.predictions)[mask]**2)
        self.assertLess(new_error, old_error)
        self.assertFalse(model.report['temporal_comparison_is_frozen_v11'])
        self.assertFalse(model.report['inside_canvas_residuals_stored'])
        json.dumps(model.report, allow_nan=False)

    def test_iid_noise_does_not_pass_incremental_validation(self):
        obs, _ = controls('iid')
        model = self.fit(obs)
        self.assertFalse(model.spatial_accepted.any())
        self.assertFalse(model.predictions.any())
        self.assertGreater(sum(len(p['queries']) for p in model.report['patterns']), 0)

    def test_spatial_distribution_shift_in_validation_is_rejected(self):
        obs, _ = controls('validation_ood')
        model = self.fit(obs)
        self.assertFalse(model.spatial_accepted.any())
        self.assertTrue(any('stationarity' in text for text in model.report['limitations']))

    def test_changing_all_under_drawing_rgb_cannot_change_model_or_predictions(self):
        obs, _ = controls()
        before = [o.image.tobytes() for o in obs]
        first = self.fit(obs)
        altered = []
        for o in obs:
            image = o.image.copy()
            x, y = o.local_to_screen[:2, 2].astype(int)
            image[y:y+12, x:x+10] += [17., 8., -12.]
            altered.append(replace(o, image=image))
        second = self.fit(altered)
        np.testing.assert_array_equal(first.mean, second.mean)
        np.testing.assert_array_equal(first.covariance, second.covariance)
        np.testing.assert_array_equal(first.predictions, second.predictions)
        np.testing.assert_array_equal(first.spatial_accepted, second.spatial_accepted)
        self.assertEqual(before, [o.image.tobytes() for o in obs])
        self.assertFalse(first.predictions.flags.writeable)
        self.assertFalse(first.predict(obs[0]).mean.flags.writeable)
        with self.assertRaises(ValueError):
            first.covariance.setflags(write=True)
        with self.assertRaisesRegex(ValueError, 'exact original'):
            first.predict(altered[0])
        self.assertTrue(any('Covered-region-only' in text for text in first.report['limitations']))

    def test_every_actual_donor_is_outside_canvas_unoccluded_and_not_query(self):
        obs, _ = controls()
        model = self.fit(obs)
        for pattern in model.report['patterns']:
            locations = np.argwhere(model.pattern_ids == pattern['pattern_id'])
            if not len(locations):
                continue
            y, x = locations[len(locations)//2]
            for offset, source_ids in enumerate(pattern['known_source_ids_by_offset']):
                dx, dy = STENCIL_XY[offset]
                for source_id in source_ids:
                    o = obs[source_id]
                    ox, oy = o.local_to_screen[:2, 2].astype(int)
                    self.assertTrue(0 <= x+dx < 72 and 0 <= y+dy < 48)
                    self.assertFalse(ox <= x+dx < ox+10 and oy <= y+dy < oy+12)
                    self.assertTrue(o.unoccluded[y+dy, x+dx])
            center_ids = pattern['known_source_ids_by_offset'][0]
            for q in pattern['queries']:
                self.assertNotIn(q['source_id'], center_ids)

    def test_joint_moments_ridge_covariance_and_prediction_match_independent_oracle(self):
        obs, _ = controls()
        model = self.fit(obs)
        centers = []
        for y in range(1, 47):
            for x in range(1, 71):
                if not (1 <= x % 8 < 7 and 1 <= y % 8 < 7 and (x//8+y//8) % 2 == 0):
                    continue
                null = True
                for dx, dy in STENCIL_XY:
                    for o in obs:
                        ox, oy = o.local_to_screen[:2, 2].astype(int)
                        null &= not (ox <= x+dx < ox+10 and oy <= y+dy < oy+12)
                        null &= bool(o.unoccluded[y+dy, x+dx])
                if null:
                    centers.append((y, x))
        if len(centers) > CONFIG.maximum_training_paths:
            centers = [centers[i] for i in np.linspace(0, len(centers)-1, CONFIG.maximum_training_paths, dtype=int)]
        residuals = [o.image-o.background for o in obs]
        training = np.array([np.concatenate([r[y+dy, x+dx] for dx, dy in STENCIL_XY for r in residuals])
                             for y, x in centers], float).T
        mean = training.mean(axis=1)
        covariance = (training-mean[:, None])@(training-mean[:, None]).T/len(centers)
        np.testing.assert_allclose(model.mean, mean, atol=1e-14)
        np.testing.assert_allclose(model.covariance, covariance, atol=1e-13)
        checked = 0
        for pattern in model.report['patterns']:
            accepted = [q for q in pattern['queries'] if q['spatial_accepted']]
            if not accepted:
                continue
            record = accepted[0]
            t = record['source_id']
            donors = [(offset, source_id) for offset, times in enumerate(pattern['known_source_ids_by_offset']) for source_id in times]
            observed = np.array([(offset*6+source_id)*3+c for offset, source_id in donors for c in range(3)])
            query = np.arange(3*t, 3*t+3)
            a = np.linalg.solve(covariance[np.ix_(observed, observed)]+CONFIG.ridge_sigma**2*np.eye(len(observed)),
                                covariance[np.ix_(query, observed)].T).T
            h = np.eye(90)[query]
            h[:, observed] -= a
            self.assertAlmostEqual(float(np.trace(h@covariance@h.T)), record['modeled_spatial_residual_energy'], places=11)
            y, x = np.argwhere(model.spatial_accepted[t] & (model.pattern_ids == pattern['pattern_id']))[0]
            values = np.concatenate([residuals[source_id][y+STENCIL_XY[offset][1], x+STENCIL_XY[offset][0]]
                                     for offset, source_id in donors])
            expected = mean[query]+a@(values-mean[observed])
            np.testing.assert_allclose(model.predictions[t, y, x], expected.astype(np.float32), atol=1e-6)
            checked += 1
            if checked == 3:
                break
        self.assertEqual(checked, 3)

    def test_merge_retains_frozen_temporal_pixels_and_object_for_empty_acceptance(self):
        obs, _ = controls('iid')
        o = obs[0]
        rng = np.random.default_rng(127)
        old = ConditionedObservation(o, rng.normal(size=o.image.shape).astype(np.float32),
            rng.uniform(1, 2, o.image.shape[:2]), np.eye(3))
        spatial = self.fit(obs).predict(o)
        self.assertIs(merge_spatial_prediction(old, spatial), old)
        mask = np.zeros(o.image.shape[:2], bool)
        mask[18, 6] = True
        candidate = SpatialGrainPrediction(o, np.full_like(o.image, 3.), np.full(mask.shape, .2), np.eye(3), mask)
        merged = merge_spatial_prediction(old, candidate)
        np.testing.assert_array_equal(merged.mean[~mask], old.mean[~mask])
        np.testing.assert_array_equal(merged.noise_energy[~mask], old.noise_energy[~mask])
        np.testing.assert_array_equal(merged.mean[mask], candidate.mean[mask])
        self.assertFalse(merged.mean.flags.writeable)
        with self.assertRaises(ValueError):
            merge_spatial_prediction(old, replace(candidate, precision=2*np.eye(3)))

    def test_clean_and_finite_resource_guards(self):
        obs, _ = controls('clean')
        model = self.fit(obs)
        self.assertFalse(model.predictions.any())
        self.assertFalse(model.spatial_accepted.any())
        for settings in (replace(CONFIG, maximum_coordinate_dimension=10), replace(CONFIG, maximum_patterns=1),
                         replace(CONFIG, maximum_residual_bytes=1)):
            with self.assertRaises(ValueError):
                self.fit(obs, settings)
        with self.assertRaises(ValueError):
            replace(CONFIG, block_guard=0)
        with self.assertRaises(ValueError):
            fit_spatial_screen_grain(lambda: iter(obs), (12, 10), precision=np.eye(3), original_noise_energy=3.)


if __name__ == '__main__':
    unittest.main()
