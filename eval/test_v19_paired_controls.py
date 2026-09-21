"""Independent leakage, availability and model-limit controls for paired sources."""
from copy import deepcopy
import unittest

import numpy as np

from probes.paired_source_diagnostic import analyze_paired_sources, compute_held_exclusion


W = np.array([[1.4, .2, .1], [.2, 1.1, .1], [.1, .1, .5]])


def _packet(query=None, donor=None):
    query = [32, 80, 120, 160, 200, 224, 96] if query is None else query
    donor = [40, 88, 128, 168, 208, 232, 104] if donor is None else donor
    b = np.asarray([query, donor], np.float64)[None, ..., None]*np.ones((1, 1, 1, 3))
    alpha = np.array([.625, .75])
    p = alpha[:, None]*np.array([[60., 100., 140.], [100., 150., 180.]])
    image = p[None, :, None]+(1-alpha)[None, :, None, None]*b
    return dict(background=b, corrected=image, visible=np.ones(b.shape[:3], bool),
        precision=W.copy(), source_ids=np.arange(len(query)), drawing_ids=['a']*len(query),
        source_indices=np.array([0]), target_indices=np.array([1]))


def _held(packet):
    return compute_held_exclusion(packet['background'], packet['visible'],
        **{key: packet[key] for key in
           ('source_ids', 'drawing_ids', 'source_indices', 'target_indices')})


def _row(packet):
    return analyze_paired_sources(**packet)['points'][0]


def _grain_fixture():
    count, height, width = 9, 64, 64
    field = np.random.default_rng(190913).normal(size=(height, width, 3)).astype(np.float32)
    residuals = np.broadcast_to(field, (count, height, width, 3)).copy()
    bits = np.full((height, width), (1 << count)-1, np.uint64)
    paths = np.zeros((2, count, 2), np.int64)
    paths[:, :, 0] = 8+2*np.arange(count)[None, :]+2*np.arange(2)[:, None]
    paths[:, :, 1] = 24
    for side in range(2):
        for time, (x, y) in enumerate(paths[side]):
            bits[y, x] &= np.uint64(((1 << count)-1) ^ (1 << time))
    return dict(residuals=residuals, known_bits=bits, source_ids=np.arange(count),
        translations=np.column_stack((2*np.arange(count), np.zeros(count, np.int64))),
        precision=W.copy()), paths, np.ones((2, count), bool)


def _grain_model(data, **kwargs):
    from probes.paired_source_grain import PairedSourceGrain
    return PairedSourceGrain(**data, **kwargs)


class PairedSourceIndependentControls(unittest.TestCase):
    def test_clean_fractional_fixed_screen_pair_uses_distinct_canonical_texels(self):
        packet = _packet()
        row = _row(packet)
        self.assertEqual(row['status'], 'available')
        self.assertEqual(set(row['combinations']), {'OO', 'FO', 'OF', 'FF'})
        alpha = (.625, .75)
        p = np.array([[37.5, 62.5, 87.5], [75., 112.5, 135.]])
        self.assertFalse(np.array_equal(p[0], p[1]))
        for side, index, endpoint in (('query', 0, 1), ('donor', 1, 0)):
            fit = row['sides'][side]['fits']['profile']
            self.assertAlmostEqual(fit['alpha'], alpha[index], places=10)
            np.testing.assert_allclose(fit['premultiplied_bgr'], p[index], atol=1e-8, rtol=0)
            expected = p[index]+(1-alpha[index])*packet['background'][0, index, endpoint]
            np.testing.assert_allclose(fit['endpoint_prediction_bgr'], expected, atol=1e-8, rtol=0)
        self.assertLess(row['combinations']['FF']['paired_sse'], 1e-12)
        self.assertGreater(row['combinations']['OO']['paired_sse'], 1.)
        self.assertNotIn('winner', row)

    def test_joint_union_withholds_both_target_contexts_from_both_fits(self):
        packet = _packet(query=[32, 80, 120, 160, 80, 224, 96],
                         donor=[40, 88, 128, 168, 208, 88, 104])
        held = _held(packet)
        expected = np.array([[False, True, False, False, True, True, False]])
        np.testing.assert_array_equal(held['held_excluded'], expected)
        self.assertTrue(held['source_evidence_available'][0])
        first = _row(packet)
        self.assertEqual(first['status'], 'available')
        changed = deepcopy(packet)
        changed['corrected'][0, :, expected[0], :] += np.array([17., -11., 9.])
        second = _row(changed)
        self.assertEqual(second['status'], 'available')
        for side in ('query', 'donor'):
            for model in ('opaque', 'profile'):
                for key in ('alpha', 'premultiplied_bgr', 'training_sse', 'endpoint_prediction_bgr'):
                    self.assertEqual(first['sides'][side]['fits'][model][key],
                                     second['sides'][side]['fits'][model][key])
        self.assertGreater(second['combinations']['FF']['paired_sse'],
                           first['combinations']['FF']['paired_sse']+1.)

    def test_union_can_remove_excitation_even_when_each_context_alone_does_not(self):
        packet = _packet(query=[50, 80, 120, 80, 140, 50, 50],
                         donor=[30, 90, 90, 150, 90, 180, 210])
        held = _held(packet)['held_excluded'][0]
        np.testing.assert_array_equal(np.flatnonzero(held), [1, 2, 3, 4])
        for side in range(2):
            b = packet['background'][0, side]
            own_context = np.all(b == b[1], axis=-1)
            self.assertGreater(len(np.unique(b[~own_context], axis=0)), 1)
        self.assertEqual(len(np.unique(packet['background'][0, 0, ~held], axis=0)), 1)
        row = _row(packet)
        self.assertEqual(row['status'], 'unavailable')
        self.assertTrue(row['unavailable_reasons'])
        self.assertFalse(row['combinations'])

    def test_missing_donor_target_visibility_cannot_invent_its_context(self):
        packet = _packet()
        packet['visible'][0, 1, 1] = False
        held = _held(packet)
        self.assertFalse(held['source_evidence_available'][0])
        row = _row(packet)
        self.assertEqual(row['status'], 'unavailable')
        self.assertFalse(row['combinations'])

    def test_auxiliary_target_correction_is_not_needed_to_identify_background_context(self):
        packet = _packet()
        packet['correction_available'] = np.ones(packet['visible'].shape, bool)
        packet['correction_available'][0, 1, 1] = False
        first = _row(packet)
        self.assertEqual(first['status'], 'available')
        self.assertIsNone(first['sides']['donor']['fits']['profile']['held_sse'])
        packet['corrected'][0, 1, 1] += 128.
        second = _row(packet)
        self.assertEqual(first['combinations'], second['combinations'])
        self.assertEqual(first['sides']['donor']['fits']['profile']['premultiplied_bgr'],
                         second['sides']['donor']['fits']['profile']['premultiplied_bgr'])

    def test_required_training_and_fixed_screen_endpoint_corrections_fail_closed(self):
        for side, time in ((0, 1), (1, 0), (0, 2), (1, 2)):
            with self.subTest(side=side, time=time):
                packet = _packet()
                packet['correction_available'] = np.ones(packet['visible'].shape, bool)
                packet['correction_available'][0, side, time] = False
                row = _row(packet)
                self.assertEqual(row['status'], 'unavailable')
                self.assertTrue(row['unavailable_reasons'])
                self.assertFalse(row['combinations'])

    def test_background_correlated_grain_can_make_wrong_fractional_pair_predict_better(self):
        packet = _packet(query=[122, 126, 130, 134, 124, 132, 136],
                         donor=[124, 128, 132, 136, 126, 134, 138])
        opaque = np.array([[100., 120., 140.], [80., 110., 150.]])
        transmission = np.array([.25, .125])
        grain = transmission[None, :, None, None]*(packet['background']-128.)
        packet['corrected'] = opaque[None, :, None]+grain
        alternate_p = opaque-transmission[:, None]*128.
        np.testing.assert_array_equal(packet['corrected'],
            alternate_p[None, :, None]+transmission[None, :, None, None]*packet['background'])
        self.assertLessEqual(float(np.abs(grain).max()), 2.)
        row = _row(packet)
        self.assertEqual(row['status'], 'available')
        self.assertLess(row['combinations']['FF']['paired_sse'], 1e-12)
        self.assertGreater(-row['combinations']['FF']['difference_from_OO'],
                           row['combinations']['FF']['difference_arithmetic_allowance'])
        for side, index in (('query', 0), ('donor', 1)):
            self.assertAlmostEqual(row['sides'][side]['fits']['profile']['alpha'], 1-transmission[index], places=9)
            # The paired source score cannot distinguish these two source worlds.
            dark_prediction = np.asarray(row['sides'][side]['fits']['profile']['premultiplied_bgr'])
            self.assertGreater(float(np.abs(dark_prediction-opaque[index]).max()), 15.99)

    def test_preserving_original_background_design_preserves_joint_exclusion_for_null_controls(self):
        packet = _packet(query=[32, 80, 120, 160, 80, 224, 96],
                         donor=[40, 88, 128, 168, 208, 88, 104])
        expected = _held(packet)
        innovations = np.array([1., -.5, .75, -1.25, .25, 1.5, -.75])[None, None, :, None]
        for alpha in (1., .5):
            control = deepcopy(packet)
            control['corrected'] = 128*alpha+(1-alpha)*packet['background']+innovations
            np.testing.assert_array_equal(_held(control)['held_excluded'], expected['held_excluded'])
            row = _row(control)
            self.assertEqual(row['status'], 'available')


class PairedGrainIndependentControls(unittest.TestCase):
    def test_guarded_bands_are_disjoint_and_do_not_depend_on_residual_values(self):
        data, paths, visible = _grain_fixture()
        model = _grain_model(data)
        altered = deepcopy(data)
        altered['residuals'] += 7.
        other = _grain_model(altered)
        self.assertEqual(set(model.band_masks), {'training', 'validation', 'controls'})
        masks = list(model.band_masks.values())
        self.assertFalse(any(np.any(masks[a] & masks[b])
                             for a in range(3) for b in range(a+1, 3)))
        for name in model.band_masks:
            np.testing.assert_array_equal(model.band_masks[name], other.band_masks[name])
        for name, points in (('training', model.training_xy), ('validation', model.validation_xy)):
            self.assertGreater(len(points), 0)
            x, y = points.T
            self.assertTrue(model.band_masks[name][y, x].all())
            self.assertTrue((data['known_bits'][y, x] == (1 << len(data['source_ids']))-1).all())
        self.assertTrue(model.predict_paths(paths, visible, held_source_ids=[1, 4])['available'].all())

    def test_covered_and_held_donor_values_cannot_leak_into_predictions(self):
        data, paths, visible = _grain_fixture()
        first = _grain_model(data).predict_paths(paths, visible, held_source_ids=[1, 4])
        self.assertTrue(first['available'].all())
        held_bits = (1 << 1) | (1 << 4)
        self.assertFalse(np.any(first['donor_bits'] & np.uint64(held_bits)))
        for side in range(2):
            for time in range(len(data['source_ids'])):
                self.assertEqual(int(first['donor_bits'][side, time]) & (1 << time), 0)
        altered = deepcopy(data)
        for time in range(len(data['source_ids'])):
            covered = (altered['known_bits'] & np.uint64(1 << time)) == 0
            altered['residuals'][time, covered] = np.array([9000., -8000., 7000.])
        for x, y in np.unique(paths.reshape(-1, 2), axis=0):
            altered['residuals'][[1, 4], y, x] = np.array([5000., -4000., 3000.])
        second = _grain_model(altered).predict_paths(paths, visible, held_source_ids=[1, 4])
        for field in ('mean', 'available', 'donor_bits'):
            np.testing.assert_array_equal(first[field], second[field])

    def test_insufficient_actual_donors_produce_unavailable_zero_placeholder(self):
        data, paths, visible = _grain_fixture()
        for x, y in np.unique(paths.reshape(-1, 2), axis=0):
            data['known_bits'][y, x] = 0
        packet = _grain_model(data).predict_paths(paths, visible, held_source_ids=[1, 4])
        self.assertFalse(packet['available'].any())
        np.testing.assert_array_equal(packet['mean'], 0.)
        np.testing.assert_array_equal(packet['donor_bits'], 0)

    def test_missing_complete_null_bands_do_not_fall_back_to_archived_or_zero_grain(self):
        data, paths, visible = _grain_fixture()
        data['known_bits'][:] = 0
        packet = _grain_model(data).predict_paths(paths, visible, held_source_ids=[1, 4])
        self.assertFalse(packet['available'].any())
        np.testing.assert_array_equal(packet['mean'], 0.)

    def test_clean_bypass_requires_confirmation_and_checks_only_certified_null_values(self):
        data, paths, visible = _grain_fixture()
        data['residuals'][:] = 0.
        for time in range(len(data['source_ids'])):
            covered = (data['known_bits'] & np.uint64(1 << time)) == 0
            data['residuals'][time, covered] = 123.
        unconfirmed = _grain_model(data).predict_paths(paths, visible, held_source_ids=[1, 4])
        self.assertFalse(unconfirmed['available'].any())
        confirmed = _grain_model(data, zero_noise_confirmed=True,
            zero_noise_provenance='independently declared synthetic zero-noise control')
        packet = confirmed.predict_paths(paths, visible, held_source_ids=[1, 4])
        self.assertTrue(packet['available'].all())
        np.testing.assert_array_equal(packet['mean'], 0.)

    def test_shifted_controls_ignore_extra_null_times_but_keep_recipient_values(self):
        data, paths, visible = _grain_fixture()
        model = _grain_model(data)
        packet = model.predict_paths(paths, visible, held_source_ids=[1, 4])
        controls = model.matched_controls(paths, visible, held_source_ids=[1, 4], packet=packet)
        self.assertGreater(len(controls['offsets_xy']), 0)
        self.assertTrue(controls['available'].all())
        np.testing.assert_array_equal(controls['donor_bits'], packet['donor_bits'])
        self.assertTrue(controls['original_background_design_required'])
        for offset in controls['offsets_xy']:
            shifted = paths+offset
            x, y = shifted[visible].T
            self.assertTrue(model.band_masks['controls'][y, x].all())

        altered = deepcopy(data)
        # u(3) and v(2) share this screen position; source2 is covered at the
        # original position but is a null sample at the shifted control.
        x, y = paths[0, 3]+controls['offsets_xy'][0]
        self.assertEqual(int(packet['donor_bits'][0, 3]) & (1 << 2), 0)
        self.assertNotEqual(int(data['known_bits'][y, x]) & (1 << 2), 0)
        altered['residuals'][2, y, x] += 1e6
        other = _grain_model(altered)
        second_packet = other.predict_paths(paths, visible, held_source_ids=[1, 4])
        second = other.matched_controls(paths, visible, held_source_ids=[1, 4], packet=second_packet)
        np.testing.assert_array_equal(controls['offsets_xy'], second['offsets_xy'])
        np.testing.assert_array_equal(controls['mean'][0], second['mean'][0])
        self.assertFalse(np.array_equal(controls['null_values'][0], second['null_values'][0]))

    def test_matched_controls_reject_packet_with_augmented_recipient_donor_mask(self):
        data, paths, visible = _grain_fixture()
        model = _grain_model(data)
        packet = model.predict_paths(paths, visible, held_source_ids=[1, 4])
        self.assertEqual(int(packet['donor_bits'][0, 3]) & (1 << 2), 0)
        packet['donor_bits'][0, 3] |= np.uint64(1 << 2)
        with self.assertRaises(ValueError):
            model.matched_controls(paths, visible, held_source_ids=[1, 4], packet=packet)

    def test_whole_two_path_footprint_must_fit_control_band(self):
        data, paths, visible = _grain_fixture()
        paths[:, :, 1] = np.linspace(0, 63, len(data['source_ids']), dtype=np.int64)
        model = _grain_model(data)
        controls = model.matched_controls(paths, visible, held_source_ids=[1, 4])
        self.assertEqual(len(controls['offsets_xy']), 0)
        self.assertEqual(controls['matched_controls'], 0)
        self.assertEqual(controls['status'], 'required_footprint_does_not_fit_control_band')

    def test_joint_innovation_covariance_uses_same_screen_cross_time_terms(self):
        data, paths, visible = _grain_fixture()
        model = _grain_model(data)
        packet = model.predict_paths(paths, visible, held_source_ids=[1, 4])
        np.testing.assert_array_equal(paths[0, 1], paths[1, 0])
        result = model.paired_innovation_model(packet, first=(0, 1), second=(1, 0))
        self.assertTrue(result['available'])
        # Every temporal null observation is the same field in this fixture.
        # Both endpoints use the same donors; their innovation difference is zero.
        np.testing.assert_allclose(result['covariance'], 0., atol=1e-12, rtol=0)
        self.assertLess(result['weighted_energy'], 1e-12)
        other = model.paired_innovation_model(packet, first=(0, 2), second=(1, 0))
        self.assertFalse(other['available'])
        self.assertEqual(other['reason'], 'cross_spatial_covariance_not_modeled')


if __name__ == '__main__':
    unittest.main()
