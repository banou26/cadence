import json
import unittest

import numpy as np

from cadence.null_profile_envelope import NullEnvelopeConfig, fit_null_envelopes, null_profile_gains
from probes.probe_v13_null_profile import physical_profiles


class NullProfileEnvelopeTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(7332)
        b = rng.uniform(20, 235, (5, 12, 3))
        e = rng.normal(size=(20, 12, 3))
        matrix = rng.normal(size=(3, 3))
        w = matrix@matrix.T+np.eye(3)
        return b, e, w

    def test_batch_agrees_with_separate_original_code_fits(self):
        b, e, w = self.fixture()
        gains, report = null_profile_gains(b, e, w, config=NullEnvelopeConfig(maximum_blocks=13))
        for index, background in enumerate(b):
            expected = physical_profiles(background[None]+e, background, w)['null_profile_gain']
            np.testing.assert_allclose(gains[index], expected, rtol=1e-8, atol=1e-9)
        self.assertLess(report['maximum_direct_cost_discrepancy'], 1e-8)

    def test_train_only_caps_validation_change_cannot_tune_them(self):
        b, e, w = self.fixture()
        groups = np.arange(len(e)) % 2
        settings = NullEnvelopeConfig(minimum_group_paths=4)
        first, _ = fit_null_envelopes(b, e, groups, w, config=settings)
        e[groups == 1] += 50.
        second, report = fit_null_envelopes(b, e, groups, w, config=settings)
        np.testing.assert_array_equal(first['caps'], second['caps'])
        self.assertTrue(np.any(first['validation_gain_max'] != second['validation_gain_max']))
        self.assertFalse(report['group1_used_for_threshold'])

    def test_recipient_background_design_changes_gain(self):
        b = np.repeat(np.linspace(20, 220, 12)[:, None], 3, axis=1)
        backgrounds = np.stack((b, np.full_like(b, 120.)))
        noise = np.repeat(np.linspace(-2, 2, 12)[None, :, None], 3, axis=2)
        noise = np.concatenate((noise, -noise))
        gains, _ = null_profile_gains(backgrounds, noise, np.eye(3))
        self.assertGreater(float(np.max(np.abs(gains[0]-gains[1]))), 1.)

    def test_small_groups_abstain_with_no_covariance_rule_change(self):
        b, e, w = self.fixture()
        result, report = fit_null_envelopes(b, e, np.arange(len(e))%2, w)
        self.assertIsNone(result)
        self.assertEqual(report['status'], 'insufficient_profile_control_groups')

    def test_no_noise_has_zero_envelope(self):
        b, e, w = self.fixture()
        gains, _ = null_profile_gains(b, np.zeros_like(e), w)
        np.testing.assert_array_equal(gains, 0)

    def test_weak_art_and_null_can_be_source_identical(self):
        b = np.full((1, 12, 3), 120.)
        e = np.ones((2, 12, 3))
        gains, _ = null_profile_gains(b, e, np.eye(3))
        opaque = physical_profiles(np.full((1, 12, 3), 121.), b[0], np.eye(3))
        self.assertAlmostEqual(gains[0, 0], opaque['null_profile_gain'][0], places=9)

    def test_invalid_inputs_and_limits_rejected(self):
        b, e, w = self.fixture()
        for bad in (np.full_like(b, np.nan), b+255, b[0]):
            with self.assertRaises(ValueError):
                null_profile_gains(bad, e, w)
        with self.assertRaises(ValueError):
            null_profile_gains(b, e, w, config=NullEnvelopeConfig(maximum_members=2))
        with self.assertRaises(ValueError):
            fit_null_envelopes(b, e, np.zeros(len(e), bool), w)
        with self.assertRaises(ValueError):
            NullEnvelopeConfig(minimum_group_paths=True)

    def test_numpy_integer_config_has_serializable_report(self):
        b, e, w = self.fixture()
        settings = NullEnvelopeConfig(minimum_group_paths=np.int64(4))
        _, report = fit_null_envelopes(b, e, np.arange(len(e))%2, w, config=settings)
        json.dumps(report, allow_nan=False)
        self.assertIs(type(settings.minimum_group_paths), int)

    def test_complex_observations_and_nonfinite_computed_costs_rejected(self):
        b, e, w = self.fixture()
        with self.assertRaises(ValueError):
            null_profile_gains(b+7j, e, w)
        with np.errstate(over='ignore', invalid='ignore'):
            with self.assertRaises(ValueError):
                null_profile_gains(np.full((1, 2, 3), 120.), np.ones((1, 2, 3)), 1e308*np.eye(3))


if __name__ == '__main__':
    unittest.main()
