from dataclasses import replace
import unittest

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.screen_grain_conditioning import ScreenGrainConfig, conditional_operator, fit_screen_grain


CONFIG = ScreenGrainConfig(minimum_training_paths=64, maximum_training_paths=2048,
    minimum_validation_paths=32, maximum_validation_paths=512, spatial_block_size=8,
    block_guard=1, minimum_other_views=3)


def controls(*, noise=True, independent=False):
    rng = np.random.default_rng(6271)
    shared = rng.normal(0, 1, (48, 72, 3))
    observations, grains = [], []
    for t in range(6):
        grain = (0 if independent else shared)+rng.normal(0, .2 if not independent else 1, (48, 72, 3))
        if not noise:
            grain = np.zeros_like(shared)
        background = np.full(shared.shape, 100, np.float32)
        image = background+grain
        x = 6+8*t
        image[18:30, x:x+10] += [20, -10, 15]
        matrix = np.eye(3)
        matrix[:2, 2] = [x, 18]
        observations.append(CompositeObservation(t, 'a', t/24, image.astype(np.float32),
            background, matrix, np.ones((48, 72), bool)))
        grains.append(grain)
    return observations, np.array(grains)


class ScreenGrainTests(unittest.TestCase):
    def fit(self, observations, **kwargs):
        return fit_screen_grain(lambda: iter(observations), (12, 10), precision=np.eye(3),
            original_noise_energy=3., outside_known=True, config=CONFIG, **kwargs)

    def test_ridge_error_covariance_matches_full_linear_transform(self):
        covariance = np.array([[2., 1.1, .8], [1.1, 3., .9], [.8, .9, 1.5]])
        a, error = conditional_operator(covariance, [0, 1], [2], .7)
        linear = np.concatenate((-a, np.eye(1)), axis=1)
        np.testing.assert_allclose(error, linear@covariance@linear.T, atol=1e-14)
        with self.assertRaises(ValueError):
            conditional_operator(covariance, [0, 1], [1], .1)

    def test_predicts_shared_screen_grain_without_reading_query_art(self):
        observations, truth = controls()
        model = self.fit(observations)
        packet = model.predict(observations[2])
        selection = np.s_[18:30, 22:32]
        original = float(np.mean(truth[2][selection]**2))
        remaining = float(np.mean((truth[2][selection]-packet.mean[selection])**2))
        self.assertLess(remaining, .15*original)
        self.assertTrue(model.report['train_validation_disjoint'])
        self.assertFalse(packet.mean.flags.writeable)
        changed = list(observations)
        altered = observations[2].image.copy()
        altered[selection] += [7., 3., -4.]
        changed[2] = replace(observations[2], image=altered)
        second = self.fit(changed)
        np.testing.assert_array_equal(second.mean, model.mean)
        np.testing.assert_array_equal(second.covariance, model.covariance)
        np.testing.assert_array_equal(second.predictions, model.predictions)
        with self.assertRaisesRegex(ValueError, 'exact original'):
            model.predict(changed[2])

    def test_query_grain_is_never_its_own_donor(self):
        observations, _ = controls()
        original = self.fit(observations)
        altered = list(observations)
        image = observations[2].image.copy()
        image[20, 26] += 25
        altered[2] = replace(observations[2], image=image)
        changed = self.fit(altered)
        np.testing.assert_array_equal(original.predictions, changed.predictions)
        self.assertEqual(original.report['predicted_queries'], changed.report['predicted_queries'])

    def test_no_noise_produces_no_correction(self):
        observations, _ = controls(noise=False)
        model = self.fit(observations)
        self.assertEqual(np.count_nonzero(model.predictions), 0)
        self.assertFalse(model.available_by_pattern.any())

    def test_unsupported_prediction_is_not_manufactured(self):
        observations, _ = controls()
        matrix = observations[0].local_to_screen
        # Every source covers the same screen region; no other-view null
        # measurement exists there even though calibration is reliable outside.
        stationary = []
        for obs in observations:
            image = obs.background.copy()
            image += 1.
            stationary.append(replace(obs, image=image, local_to_screen=matrix))
        model = self.fit(stationary)
        self.assertEqual(np.count_nonzero(model.predictions), 0)
        self.assertTrue(any(r['status'] == 'insufficient_other_null_views' for r in model.report['patterns']))

    def test_supplied_context_and_coverage_are_required(self):
        observations, _ = controls()
        with self.assertRaises(ValueError):
            fit_screen_grain(lambda: iter(observations), (12, 10), precision=np.eye(3), original_noise_energy=3.)
        invisible = [replace(obs, unoccluded=np.zeros((48, 72), bool)) for obs in observations]
        with self.assertRaisesRegex(ValueError, 'complete null trajectories'):
            self.fit(invisible)


if __name__ == '__main__':
    unittest.main()
