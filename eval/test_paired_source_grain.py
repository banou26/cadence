from dataclasses import replace
import unittest

import numpy as np

from cadence.screen_grain_conditioning import ScreenGrainConfig, conditional_operator
from probes.paired_source_grain import PairedSourceGrain


CONFIG = ScreenGrainConfig(minimum_training_paths=64, maximum_training_paths=512,
    minimum_validation_paths=32, maximum_validation_paths=512, block_guard=2)


def fixture(*, independent=False):
    rng = np.random.default_rng(7141)
    t, h, w = 8, 72, 96
    shared = rng.normal(0, 1, (h, w, 3))
    values = rng.normal(0, .15 if not independent else 1, (t, h, w, 3))
    if not independent:
        values += shared
    bits = np.full((h, w), (1 << t)-1, np.uint64)
    paths = np.array([[[20+3*i+3*p, 34] for i in range(t)] for p in range(2)], np.int64)
    for p in range(2):
        for i, (x, y) in enumerate(paths[p]):
            bits[y, x] &= ~np.uint64(1 << i)
    visible = np.ones((2, t), bool)
    ids = np.arange(t)*3+10
    translations = np.column_stack((np.arange(t)*3, np.zeros(t, np.int64)))
    return values, bits, paths, visible, ids, translations


def build(values, bits, ids, translations, **kwargs):
    return PairedSourceGrain(values, bits, source_ids=ids, translations=translations,
        precision=np.array([[1.1, .1, 0], [.1, .9, .05], [0, .05, .8]]),
        config=kwargs.pop('config', CONFIG), **kwargs)


class PairedSourceGrainTests(unittest.TestCase):
    def test_geometry_bands_and_manual_complete_null_calibration(self):
        values, bits, paths, visible, ids, shifts = fixture()
        model = build(values, bits, ids, shifts)
        self.assertEqual(model.calibration_report['band_axis'], 'y')
        self.assertEqual(model.calibration_report['bands']['training'],
            {'low_inclusive': 2, 'high_exclusive': 22})
        self.assertEqual(model.calibration_report['bands']['validation'],
            {'low_inclusive': 26, 'high_exclusive': 46})
        self.assertEqual(model.calibration_report['bands']['controls'],
            {'low_inclusive': 50, 'high_exclusive': 70})
        self.assertFalse(np.any(model.band_masks['training'] & model.band_masks['validation']))
        train = values.reshape(len(ids), -1, 3)[:, model.training_indices]
        train = train.transpose(0, 2, 1).reshape(3*len(ids), -1)
        expected_mean = train.mean(axis=1)
        centered = train-expected_mean[:, None]
        np.testing.assert_allclose(model.mean, expected_mean, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(model.covariance, centered@centered.T/train.shape[1], rtol=1e-13, atol=1e-15)
        for xy, index in ((model.training_xy, model.training_indices),
                (model.validation_xy, model.validation_indices)):
            np.testing.assert_array_equal(xy[:, 1]*bits.shape[1]+xy[:, 0], index)
            self.assertFalse(xy.flags.writeable)
            self.assertFalse(index.flags.writeable)
        other = build(values*7+9, bits, ids, shifts)
        np.testing.assert_array_equal(other.training_indices, model.training_indices)
        np.testing.assert_array_equal(other.validation_indices, model.validation_indices)
        vertical = build(values, bits, ids, shifts[:, ::-1])
        self.assertEqual(vertical.calibration_report['band_axis'], 'x')
        tied = build(values, bits, ids, np.repeat(shifts[:, :1], 2, axis=1))
        self.assertEqual(tied.calibration_report['dominant_translation_axis'], 'x')

    def test_covered_and_held_recipient_residuals_cannot_affect_predictions(self):
        values, bits, paths, visible, ids, shifts = fixture()
        held = [int(ids[2]), int(ids[3])]
        model = build(values, bits, ids, shifts)
        original = model.predict_paths(paths, visible, held_source_ids=held)
        self.assertTrue(original['all_required_available'])
        changed = values.copy()
        for t in range(len(ids)):
            changed[t][(bits & np.uint64(1 << t)) == 0] = np.nan
        for p in range(2):
            for x, y in paths[p]:
                changed[[2, 3], y, x] = 1e8
        alternate = build(changed, bits, ids, shifts)
        replay = alternate.predict_paths(paths, visible, held_source_ids=(np.uint64(i) for i in held))
        np.testing.assert_array_equal(replay['mean'], original['mean'])
        np.testing.assert_array_equal(alternate.mean, model.mean)
        np.testing.assert_array_equal(alternate.covariance, model.covariance)
        for p, t in zip(*np.nonzero(visible)):
            self.assertFalse(int(replay['donor_bits'][p, t]) & ((1 << 2) | (1 << 3) | (1 << t)))
        with self.assertRaisesRegex(ValueError, 'covered or uncertified'):
            model._read_null(np.array(2), paths[0, 2])

    def test_unavailable_donors_are_finite_zero_and_invisible_points_ignored(self):
        values, bits, paths, visible, ids, shifts = fixture()
        model = build(values, bits, ids, shifts)
        packet = model.predict_paths(paths, visible, held_source_ids=list(ids[:6]))
        self.assertFalse(packet['available'].any())
        self.assertTrue((packet['reasons'] == 2).all())
        self.assertTrue(np.isfinite(packet['mean']).all())
        self.assertEqual(np.count_nonzero(packet['mean']), 0)
        visible[:, :2] = False
        paths[:, :2] = [-900, 900]
        packet = model.predict_paths(paths, visible, held_source_ids=[])
        self.assertTrue(packet['available'][visible].all())
        self.assertFalse(packet['available'][~visible].any())
        self.assertTrue((packet['reasons'][~visible] == 0).all())

    def test_calibration_and_validation_fail_closed_separately(self):
        values, bits, paths, visible, ids, shifts = fixture()
        for band, expected in ((slice(0, 24), 'insufficient_training_paths'),
                (slice(24, 48), 'insufficient_validation_paths')):
            missing = bits.copy()
            missing[band] = 0
            poison = values.copy()
            poison[:, band] = np.nan
            model = build(poison, missing, ids, shifts)
            self.assertFalse(model.available)
            self.assertEqual(model.calibration_report['status'], expected)
            packet = model.predict_paths(paths, visible, held_source_ids=[])
            self.assertFalse(packet['available'].any())
            self.assertTrue((packet['mean'] == 0).all())
        values, bits, paths, visible, ids, shifts = fixture(independent=True)
        model = build(values, bits, ids, shifts)
        packet = model.predict_paths(paths, visible, held_source_ids=[int(ids[2])])
        self.assertTrue(model.available)
        self.assertFalse(packet['available'].any())
        self.assertTrue((packet['reasons'] == 4).all())

    def test_clean_bypass_requires_source_proof_and_only_reads_certified_nulls(self):
        values, bits, paths, visible, ids, shifts = fixture()
        values[:] = 0
        for t in range(len(ids)):
            values[t][(bits & np.uint64(1 << t)) == 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'provenance'):
            build(values, bits, ids, shifts, zero_noise_confirmed=True)
        clean = build(values, bits, ids, shifts, zero_noise_confirmed=True,
            zero_noise_provenance='source archive confirms fixture clean flag')
        packet = clean.predict_paths(paths, visible, held_source_ids=list(ids))
        self.assertTrue(packet['all_required_available'])
        self.assertTrue((packet['mean'] == 0).all())
        self.assertTrue((packet['reasons'] == 5).all())
        self.assertTrue((packet['donor_bits'] == 0).all())
        unconfirmed = build(values, bits, ids, shifts)
        self.assertFalse(unconfirmed.predict_paths(paths, visible, held_source_ids=[])['available'].any())
        values[0, 4, 4, 0] = .01
        with self.assertRaisesRegex(ValueError, 'nonzero certified-null'):
            build(values, bits, ids, shifts, zero_noise_confirmed=True, zero_noise_provenance='claimed clean')

    def test_controls_preserve_two_paths_all_donors_and_original_b_design(self):
        values, bits, paths, visible, ids, shifts = fixture()
        held = [int(ids[2]), int(ids[3])]
        model = build(values, bits, ids, shifts)
        packet = model.predict_paths(paths, visible, held_source_ids=held)
        control = model.matched_controls(paths, visible, held_source_ids=held, packet=packet)
        self.assertEqual(control['status'], 'matched_null_controls')
        self.assertEqual(control['matched_controls'], 16)
        self.assertEqual(control['candidates_tested'], 512)
        self.assertEqual(control['complete_corrected_controls'], 16)
        self.assertTrue(control['original_background_design_required'])
        self.assertIsNone(control['independent_sample_count'])
        np.testing.assert_array_equal(control['donor_bits'], packet['donor_bits'])
        for k, offset in enumerate(control['offsets_xy']):
            translated = paths+offset
            self.assertTrue(model.band_masks['controls'][translated[..., 1], translated[..., 0]].all())
            for p, t in zip(*np.nonzero(visible)):
                x, y = translated[p, t]
                np.testing.assert_array_equal(control['null_values'][k, p, t], values[t, y, x])
                donor_times = np.array([i for i in range(len(ids)) if int(packet['donor_bits'][p, t]) & (1 << i)])
                obs = (3*donor_times[:, None]+np.arange(3)).ravel()
                q = 3*t+np.arange(3)
                operator, _ = conditional_operator(model.covariance, obs, q, CONFIG.ridge_sigma)
                expected = model.mean[q]+operator@(values[donor_times, y, x].ravel()-model.mean[obs])
                np.testing.assert_array_equal(control['mean'][k, p, t], expected)
        np.testing.assert_array_equal(control['innovation'], control['null_values']-control['mean'])
        repeat = model.matched_controls(paths, visible, held_source_ids=held, packet=packet)
        np.testing.assert_array_equal(repeat['offsets_xy'], control['offsets_xy'])
        np.testing.assert_array_equal(repeat['innovation'], control['innovation'])

    def test_control_absence_and_oversize_footprint_are_explicit(self):
        values, bits, paths, visible, ids, shifts = fixture()
        missing = bits.copy()
        missing[48:] = 0
        model = build(values, missing, ids, shifts)
        packet = model.matched_controls(paths, visible, held_source_ids=[])
        self.assertEqual(packet['status'], 'no_match_among_bounded_candidates')
        self.assertEqual(len(packet['offsets_xy']), 0)
        self.assertEqual(packet['complete_corrected_controls'], 0)
        paths[1, :, 1] = 64
        packet = model.matched_controls(paths, visible, held_source_ids=[])
        self.assertEqual(packet['status'], 'required_footprint_does_not_fit_control_band')
        self.assertEqual(packet['candidates_tested'], 0)
        packet = model.matched_controls(paths, np.zeros_like(visible), held_source_ids=[])
        self.assertEqual(packet['status'], 'no_required_observations')

    def test_paired_covariance_contains_cross_terms_and_rejects_cross_spatial_claims(self):
        values, bits, paths, visible, ids, shifts = fixture()
        model = build(values, bits, ids, shifts)
        packet = model.predict_paths(paths, visible, held_source_ids=[int(ids[2])])
        first, second = (0, 2), (1, 1)
        result = model.paired_innovation_model(packet, first=first, second=second)
        self.assertTrue(result['available'])
        linear = []
        for p, t in (first, second):
            donor_times = np.array([i for i in range(len(ids)) if int(packet['donor_bits'][p, t]) & (1 << i)])
            obs = (3*donor_times[:, None]+np.arange(3)).ravel()
            q = 3*t+np.arange(3)
            operator, _ = conditional_operator(model.covariance, obs, q, CONFIG.ridge_sigma)
            l = np.zeros((3, 3*len(ids)))
            l[:, q] = np.eye(3)
            l[:, obs] -= operator
            linear.append(l)
        difference = linear[0]-linear[1]
        expected = difference@model.covariance@difference.T
        np.testing.assert_allclose(result['covariance'], expected, rtol=1e-13, atol=1e-15)
        marginal_sum = sum(l@model.covariance@l.T for l in linear)
        self.assertGreater(np.max(np.abs(expected-marginal_sum)), 1e-4)
        other = model.paired_innovation_model(packet, first=(0, 0), second=(1, 0))
        self.assertFalse(other['available'])
        self.assertEqual(other['reason'], 'cross_spatial_covariance_not_modeled')

    def test_input_and_packet_contracts_cannot_expand_donors(self):
        values, bits, paths, visible, ids, shifts = fixture()
        model = build(values, bits, ids, shifts)
        packet = model.predict_paths(paths, visible, held_source_ids=[int(ids[2])])
        bad = dict(packet, donor_bits=packet['donor_bits'].copy())
        bad['donor_bits'][0, 1] |= np.uint64(1 << 0)
        with self.assertRaisesRegex(ValueError, 'original restricted fold'):
            model.matched_controls(paths, visible, held_source_ids=[int(ids[2])], packet=bad)
        bad = dict(packet, available=packet['available'].copy())
        bad['available'][0, 1] = False
        with self.assertRaisesRegex(ValueError, 'original restricted fold'):
            model.paired_innovation_model(bad, first=(0, 2), second=(1, 1))
        bits[:] = 0
        np.testing.assert_array_equal(model.predict_paths(paths, visible,
            held_source_ids=[int(ids[2])])['mean'], packet['mean'])
        with self.assertRaises(ValueError):
            model.predict_paths(paths, visible, held_source_ids=[True])
        with self.assertRaises(ValueError):
            model.predict_paths(paths.astype(float), visible, held_source_ids=[])
        with self.assertRaises(ValueError):
            build(values, bits, ids, shifts+.5)
        with self.assertRaises(ValueError):
            build(values, bits, ids, shifts, config=replace(CONFIG, maximum_residual_bytes=1))


if __name__ == '__main__':
    unittest.main()
