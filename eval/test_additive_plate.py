"""Known photometric controls distinguish additive and SCREEN-blended light."""
import unittest
from copy import deepcopy

import numpy as np

from probes.probe_additive_plate import (
    additive_fit, combine_component_evidence, component_light_support, effect_candidates, smooth_fit_inputs,
    validate_bindings, verify_native_baseline,
)
from tools.layered import output16


class AdditivePlateTests(unittest.TestCase):
    def setUp(self):
        self.backgrounds = np.random.default_rng(614).uniform(15, 90, (3, 16, 24, 3)).astype(np.float32)
        self.scope = np.ones((16, 24), bool)

    def test_true_additive_light_prefers_q_one(self):
        images = self.backgrounds + np.array([15, 25, 45], np.float32)
        fit = additive_fit(images, self.backgrounds, self.scope)
        self.assertLess(fit['q1_mae'], 1e-5)
        self.assertGreater(fit['screen_blend_mae'], 2)
        self.assertGreater(fit['q0_mae'], 10)

    def test_true_screen_blend_recovers_channelwise_transmission(self):
        glow = np.array([30, 80, 150], np.float32)
        q = 1 - glow / 255
        images = glow + self.backgrounds * q
        fit = additive_fit(images, self.backgrounds, self.scope)
        self.assertLess(fit['screen_blend_mae'], 1e-5)
        self.assertGreater(fit['q1_mae'], 5)
        np.testing.assert_allclose(fit['screen_blend_q_mean_bgr'], q, atol=1e-5)

    def test_flat_plate_does_not_identify_transmission(self):
        backgrounds = np.full_like(self.backgrounds, 50)
        fit = additive_fit(backgrounds + 25, backgrounds, self.scope)
        self.assertEqual(fit['identified_pixels'], 0)
        self.assertNotIn('screen_blend_mae', fit)

    def test_positive_residual_never_enables_unknown_or_opaque_pixels(self):
        background = np.full((40, 48, 3), 30, np.float32)
        source = background + 25
        known = np.ones((40, 48), bool)
        known[4:8, 4:8] = False
        opaque = np.zeros_like(known)
        opaque[15:25, 18:28] = True
        effect, _ = effect_candidates(source, background, known, opaque)
        self.assertFalse(effect[~known].any())
        self.assertFalse(effect[opaque].any())
        self.assertTrue(effect[30, 35])

    def test_unknown_placeholders_cannot_change_supported_photometric_fit(self):
        validity = np.ones(self.backgrounds.shape[:3], bool)
        validity[0, 6:8, 9:11] = False
        images = self.backgrounds + 25
        changed = self.backgrounds.copy()
        changed[~validity] = -9000
        first = smooth_fit_inputs(images, self.backgrounds, validity, self.scope)
        second = smooth_fit_inputs(images, changed, validity, self.scope)
        np.testing.assert_array_equal(first[2], second[2])
        self.assertGreater(first[2].sum(), 0)
        np.testing.assert_array_equal(first[1][:, first[2]], second[1][:, second[2]])
        self.assertEqual(additive_fit(*first[:2], first[2]), additive_fit(*second[:2], second[2]))

    def _component_fixture(self):
        backgrounds = np.random.default_rng(615).uniform(15, 90, (3, 48, 64, 3)).astype(np.float32)
        return backgrounds, np.ones(backgrounds.shape[:3], bool), np.ones(backgrounds.shape[1:3], bool)

    def test_component_gate_accepts_known_additive_light(self):
        backgrounds, validity, scope = self._component_fixture()
        images = backgrounds + np.array([15, 25, 45], np.float32)
        accepted, codes, reports = component_light_support(images, backgrounds, validity, scope)
        self.assertTrue(accepted.all())
        self.assertTrue((codes == 1).all())
        self.assertTrue(reports[0]['accepted'])
        self.assertLess(reports[0]['selected_mae'], 1e-4)

    def test_component_gate_accepts_known_channelwise_screen_light(self):
        backgrounds, validity, scope = self._component_fixture()
        glow = np.array([30, 80, 150], np.float32)
        images = glow + backgrounds * (1 - glow / 255)
        accepted, codes, reports = component_light_support(images, backgrounds, validity, scope)
        self.assertTrue(accepted.all())
        self.assertTrue((codes == 2).all())
        self.assertLess(reports[0]['selected_mae'], 1e-4)

    def test_component_gate_rejects_missed_bright_opaque_cel(self):
        backgrounds, validity, scope = self._component_fixture()
        images = np.full_like(backgrounds, 180)
        proposed, _ = effect_candidates(images[0], backgrounds[0], validity[0], np.zeros_like(scope))
        self.assertTrue(proposed.all())
        accepted, codes, reports = component_light_support(images, backgrounds, validity, proposed)
        self.assertFalse(accepted.any())
        self.assertFalse(codes.any())
        self.assertFalse(reports[0]['accepted'])
        self.assertEqual(reports[0]['fit']['q0_mae'], 0)

    def test_component_gate_abstains_without_background_variation(self):
        backgrounds, validity, scope = self._component_fixture()
        backgrounds[:] = 50
        accepted, codes, reports = component_light_support(backgrounds + 25, backgrounds, validity, scope)
        self.assertFalse(accepted.any())
        self.assertFalse(codes.any())
        self.assertIsNone(reports[0]['selected_mae'])

    def test_component_gate_does_not_extrapolate_a_tiny_observed_subset(self):
        backgrounds, validity, scope = self._component_fixture()
        validity[:] = False
        validity[:, 10:38, 20:44] = True
        accepted, _, reports = component_light_support(backgrounds + 25, backgrounds, validity, scope)
        self.assertGreaterEqual(reports[0]['fit']['identified_pixels'], 128)
        self.assertLess(reports[0]['informative_coverage'], .5)
        self.assertFalse(accepted.any())
        self.assertEqual(reports[0]['reason'], 'insufficient informative component coverage')

    def test_component_gate_is_invariant_to_unknown_placeholders(self):
        backgrounds, validity, scope = self._component_fixture()
        validity[:, 20:24, 30:34] = False
        changed = backgrounds.copy()
        changed[~validity] = -9000
        first = component_light_support(backgrounds + 25, backgrounds, validity, scope)
        second = component_light_support(backgrounds + 25, changed, validity, scope)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[2], second[2])
        self.assertFalse(first[0][~validity[0]].any())

    def _pair_evidence(self, images, backgrounds, validity, scope):
        return [dict(source_pair=[0, neighbor], components=component_light_support(
            images[[0, index]], backgrounds[[0, index]], validity[[0, index]], scope)[2])
            for index, neighbor in ((1, -1), (2, 1))]

    def test_reliable_hold_pair_vetoes_an_accepted_light_pair(self):
        backgrounds, validity, scope = self._component_fixture()
        images = backgrounds + 25
        images[2] = images[0]
        evidence = self._pair_evidence(images, backgrounds, validity, scope)
        self.assertTrue(evidence[0]['components'][0]['accepted'])
        codes, decisions = combine_component_evidence(scope, evidence)
        self.assertFalse(codes.any())
        self.assertFalse(decisions[0]['accepted'])
        self.assertEqual(decisions[0]['hold_veto_pairs'], [[0, 1]])
        self.assertEqual(decisions[0]['accepted_pair_count'], 1)

    def test_high_residual_redraw_does_not_masquerade_as_reliable_hold(self):
        backgrounds, validity, scope = self._component_fixture()
        images = backgrounds + 25
        images[2] += 55
        evidence = self._pair_evidence(images, backgrounds, validity, scope)
        self.assertFalse(evidence[1]['components'][0]['accepted'])
        codes, decisions = combine_component_evidence(scope, evidence)
        self.assertTrue((codes == 1).all())
        self.assertEqual(decisions[0]['hold_veto_pairs'], [])

    def test_changing_light_with_all_pairs_rejected_abstains(self):
        backgrounds, validity, scope = self._component_fixture()
        images = backgrounds + 25
        images[1] += 55
        images[2] += 75
        codes, decisions = combine_component_evidence(
            scope, self._pair_evidence(images, backgrounds, validity, scope))
        self.assertFalse(codes.any())
        self.assertEqual(decisions[0]['accepted_pair_count'], 0)
        self.assertEqual(decisions[0]['hold_veto_pairs'], [])

    def test_differing_accepted_models_choose_lowest_mae_without_blending(self):
        backgrounds, validity, scope = self._component_fixture()
        backgrounds[0], backgrounds[1], backgrounds[2] = 40, 80, 60
        images = np.empty_like(backgrounds)
        images[0] = 100
        images[1] = 140.5
        images[2] = 100 + (155 / 215) * 20
        evidence = self._pair_evidence(images, backgrounds, validity, scope)
        self.assertTrue(all(row['components'][0]['accepted'] for row in evidence))
        codes, decisions = combine_component_evidence(scope, evidence)
        self.assertTrue((codes == 2).all())
        self.assertEqual(decisions[0]['selected_source_pair'], [0, 1])
        self.assertEqual(decisions[0]['accepted_models'], ['additive', 'screen-blend'])

    def test_insufficient_hold_coverage_cannot_veto_a_supported_light_fit(self):
        backgrounds, validity, scope = self._component_fixture()
        images = backgrounds + 25
        images[2] = images[0]
        validity[2] = False
        validity[2, 10:38, 20:44] = True
        evidence = self._pair_evidence(images, backgrounds, validity, scope)
        self.assertGreaterEqual(evidence[1]['components'][0]['fit']['identified_pixels'], 128)
        codes, decisions = combine_component_evidence(scope, evidence)
        self.assertTrue((codes == 1).all())
        self.assertEqual(decisions[0]['hold_veto_pairs'], [])

    def test_arbitration_rejects_transferred_or_nonadjacent_evidence(self):
        backgrounds, validity, scope = self._component_fixture()
        evidence = self._pair_evidence(backgrounds + 25, backgrounds, validity, scope)
        transferred = deepcopy(evidence)
        transferred[1]['source_pair'] = [1, 2]
        with self.assertRaisesRegex(ValueError, 'same reference'):
            combine_component_evidence(scope, transferred)
        evidence[1]['source_pair'] = [0, 2]
        with self.assertRaisesRegex(ValueError, 'actual adjacent'):
            combine_component_evidence(scope, evidence)

    def _binding_fixture(self):
        manifest = [dict(name=f'f{i:05d}.png', pixel_sha256=str(i)) for i in range(3)]
        plate = dict(status='diagnostic-complete-no-render',
                     artifact_sha256={'observed-plate.npz': 'plate'}, source_manifest=manifest,
                     camera_sha256='camera')
        baseline = dict(status='complete', source_manifest=deepcopy(manifest),
                        candidate_provenance=dict(analysis_sha256='camera'),
                        candidate_npz_sha256='opaque', operation='union-screen',
                        candidate_context=[0, 3], frame_reports=[dict(output_index=2,
                        sample_kind='interpolated', time=.5, frame=0)])
        return plate, manifest, baseline

    def test_exact_producer_source_camera_and_time_bindings_pass(self):
        plate, manifest, baseline = self._binding_fixture()
        result = validate_bindings(plate, 'plate', manifest, baseline,
                                   analysis_hash='camera', opaque_hash='opaque', time=.5)
        self.assertTrue(result['plate_producer_artifact_verified'])

    def test_wrong_plate_artifact_is_rejected(self):
        plate, manifest, baseline = self._binding_fixture()
        with self.assertRaisesRegex(ValueError, 'plate artifact hash'):
            validate_bindings(plate, 'changed', manifest, baseline,
                              analysis_hash='camera', opaque_hash='opaque', time=.5)

    def test_wrong_baseline_time_is_rejected(self):
        plate, manifest, baseline = self._binding_fixture()
        baseline['frame_reports'][0]['time'] = .8
        with self.assertRaisesRegex(ValueError, 'baseline output time'):
            validate_bindings(plate, 'plate', manifest, baseline,
                              analysis_hash='camera', opaque_hash='opaque', time=.5)

    def test_wrong_source_or_camera_is_rejected(self):
        plate, manifest, baseline = self._binding_fixture()
        for changed, message in [('source', 'source manifest'), ('camera', 'camera-analysis')]:
            candidate = deepcopy(baseline)
            if changed == 'source':
                candidate['source_manifest'][0]['pixel_sha256'] = 'wrong'
            else:
                candidate['candidate_provenance']['analysis_sha256'] = 'wrong'
            with self.assertRaisesRegex(ValueError, message):
                validate_bindings(plate, 'plate', manifest, candidate,
                                  analysis_hash='camera', opaque_hash='opaque', time=.5)

    def test_baseline_byte_corruption_is_rejected_after_metadata_validation(self):
        replay = self.backgrounds[0]
        reference = output16(replay)
        verify_native_baseline(reference, replay)
        reference = reference.copy()
        reference[0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, 'baseline image bytes'):
            verify_native_baseline(reference, replay)


if __name__ == '__main__':
    unittest.main()
