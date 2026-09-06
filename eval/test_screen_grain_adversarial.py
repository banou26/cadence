"""Independent nuisance-transfer checks and a covered-region stationarity failure."""
from dataclasses import replace
import unittest

import numpy as np

from cadence.screen_grain_conditioning import conditional_operator, fit_screen_grain
from eval.test_screen_grain_conditioning import CONFIG, controls


def fit(observations):
    return fit_screen_grain(lambda: iter(observations), (12, 10), precision=np.eye(3),
        original_noise_energy=3., outside_known=True, config=CONFIG)


class ScreenGrainAdversarialTests(unittest.TestCase):
    def test_independent_temporal_noise_is_rejected_by_disjoint_validation(self):
        observations, _ = controls(independent=True)
        model = fit(observations)
        evaluated = [item for row in model.report['patterns'] for item in row['query_evaluation']]
        self.assertTrue(evaluated)
        self.assertFalse(any(item['applied'] for item in evaluated))
        self.assertEqual(model.report['predicted_queries'], 0)
        self.assertFalse(model.available_by_pattern.any())
        self.assertEqual(np.count_nonzero(model.predictions), 0)

    def test_only_covered_grain_changes_leave_prediction_unchanged_but_can_reverse_its_benefit(self):
        observations, realized = controls()
        original = fit(observations)
        changed = []
        for index, observation in enumerate(observations):
            x, y = observation.local_to_screen[:2, 2].astype(int)
            selection = np.s_[y:y+12, x:x+10]
            image = observation.image.copy()
            image[selection] -= 2*realized[index][selection]
            changed.append(replace(observation, image=image))
        shifted = fit(changed)
        np.testing.assert_array_equal(shifted.covariance, original.covariance)
        np.testing.assert_array_equal(shifted.mean, original.mean)
        np.testing.assert_array_equal(shifted.predictions, original.predictions)
        self.assertEqual(shifted.report['patterns'], original.report['patterns'])
        selection = np.s_[18:30, 22:32]
        new_grain = -realized[2][selection]
        prediction = shifted.predict(changed[2]).mean[selection]
        raw = float(np.mean(new_grain**2))
        corrected = float(np.mean((new_grain-prediction)**2))
        self.assertGreater(corrected, 2*raw)
        self.assertGreater(shifted.report['predicted_queries'], 0)

    def test_prediction_uses_full_cross_channel_time_covariance(self):
        observations, _ = controls(noise=False)
        rng = np.random.default_rng(6544)
        latent = rng.normal(0, 1, observations[0].image.shape)
        prepared, realized = [], []
        for index, observation in enumerate(observations):
            grain = latent if index < 5 else latent[..., [1, 2, 0]]
            prepared.append(replace(observation, image=observation.image+grain))
            realized.append(grain)
        model = fit(prepared)
        selection = np.s_[18:30, 46:56]
        prediction = model.predict(prepared[5]).mean[selection]
        self.assertLess(float(np.max(np.abs(prediction-realized[5][selection]))), .001)
        self.assertGreater(abs(float(model.covariance[15, 1])), .8)
        self.assertTrue(model.report['full_time_channel_covariance'])

    def test_invisible_donor_and_invisible_query_cannot_contribute_pixels(self):
        observations, _ = controls()
        visible = observations[1].unoccluded.copy()
        visible[20, 26] = False
        first = list(observations)
        first[1] = replace(first[1], unoccluded=visible)
        a = fit(first)
        second = list(first)
        image = first[1].image.copy()
        image[20, 26] += 50
        second[1] = replace(first[1], image=image)
        b = fit(second)
        np.testing.assert_array_equal(a.predictions, b.predictions)
        # This screen point is in source2's target canvas, but source1 was an
        # explicitly invisible outside-canvas donor and cannot supply its RGB.
        visible = second[2].unoccluded.copy()
        visible[20, 26] = False
        second[2] = replace(second[2], unoccluded=visible)
        c = fit(second)
        np.testing.assert_array_equal(c.predict(second[2]).mean[20, 26], 0)

    def test_operator_error_covariance_includes_every_unobserved_time_channel(self):
        rng = np.random.default_rng(552)
        q = rng.normal(size=(12, 12))
        covariance = q@q.T+.2*np.eye(12)
        observed, query = np.array([0, 2, 4, 8]), np.array([1, 5, 7, 10, 11])
        operator, reported = conditional_operator(covariance, observed, query, .3)
        transform = np.zeros((len(query), len(covariance)))
        transform[np.arange(len(query)), query] = 1
        transform[:, observed] = -operator
        np.testing.assert_allclose(reported, transform@covariance@transform.T, atol=1e-12)
        with self.assertRaises(ValueError):
            conditional_operator(covariance, observed, [2], .3)


if __name__ == '__main__':
    unittest.main()
