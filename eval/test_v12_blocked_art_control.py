"""Source-only blocked prediction controls, including persistent-noise failure."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.inverse_drawing import CompositeObservation
from eval.test_occupancy_graph import fitted
from probes.probe_v12_blocked_art_control import BlockedProfileConfig, validate_blocked_profiles


def prepare(observations, *, energy=3., means=None):
    baseline, calibration = fitted(observations)
    precision = np.asarray(baseline.report['covariance_metric']['precision'])
    def packets():
        for i, obs in enumerate(observations):
            yield SimpleNamespace(original=obs, mean=np.zeros_like(obs.image) if means is None else means[i],
                noise_energy=np.full(obs.image.shape[:2], energy), precision=precision)
    conditioned = fit_conditioned_drawing(packets, baseline, calibration)
    return packets, conditioned


def control(alpha, color, *, noise=None, narrow=False, visibility=None):
    alpha, color = np.asarray(alpha), np.asarray(color)
    observations = []
    for i, t in enumerate(np.linspace(-1, 1, 12)):
        # Every time block has background excitation; no fold depends on labels.
        bg = np.broadcast_to(np.array([100., 140., 80.])+t*(np.full(3, 1.5)
            if narrow else np.array([55., -50., 60.])), (*alpha.shape, 3)).copy()
        image = alpha[..., None]*color+(1-alpha[..., None])*bg
        if noise is not None:
            image += noise[i]
        visible = np.ones(alpha.shape, bool) if visibility is None else visibility[i]
        observations.append(CompositeObservation(i, 'art-a', i/24, image, bg, np.eye(3), visible))
    return observations


class BlockedArtControlTests(unittest.TestCase):
    def test_high_contrast_opaque_one_pixel_ink_and_fractional_are_art_not_null(self):
        alpha = np.array([[0., 1., 0.], [0., .35, 0.]])
        observations = control(alpha, np.array([20., 40., 220.]))
        packets, conditioned = prepare(observations)
        before = conditioned.drawing.alpha.tobytes(), conditioned.drawing.premultiplied.tobytes()
        result = validate_blocked_profiles(packets, conditioned)
        self.assertEqual(result.diagnostics['status'][0, 1], 2)
        self.assertEqual(result.diagnostics['status'][1, 1], 2)
        np.testing.assert_allclose(result.diagnostics['training_alpha'][:, 2, 1, 1], .35, atol=1e-6)
        self.assertTrue(np.all(result.diagnostics['status'][alpha == 0] == 4))
        self.assertEqual(before, (conditioned.drawing.alpha.tobytes(), conditioned.drawing.premultiplied.tobytes()))
        self.assertFalse(result.report['drawing_modified'])
        json.dumps(result.report, allow_nan=False)

    def test_heldout_scores_match_original_corrected_rgb_equations(self):
        observations = control(np.array([[.4, 1.]]), np.array([30., 60., 200.]),
            noise=np.random.default_rng(771).normal(0, .3, (12, 1, 2, 1)))
        means = [np.full(obs.image.shape, .1*(i % 3)) for i, obs in enumerate(observations)]
        packets, conditioned = prepare(observations, means=means)
        result = validate_blocked_profiles(packets, conditioned)
        w = conditioned.stats['precision']
        for fold, ids in enumerate(result.report['fold_source_ids']):
            for model in range(3):
                p = result.diagnostics['training_premultiplied'][fold, model]
                a = result.diagnostics['training_alpha'][fold, model]
                residual = np.asarray([observations[i].image.astype(float)-means[i]
                    -p-(1-a[..., None])*observations[i].background for i in ids])
                expected = np.einsum('thwi,ij,thwj->hw', residual, w, residual)
                np.testing.assert_allclose(result.diagnostics['heldout_sse'][fold, model], expected, rtol=1e-10, atol=1e-8)

    def test_heldout_rgb_changes_do_not_change_corresponding_training_fit(self):
        observations = control(np.array([[.4]]), np.array([30., 60., 200.]))
        first = validate_blocked_profiles(*prepare(observations))
        changed = [replace(obs, image=obs.image+1.5) if obs.source_id < 4 else obs for obs in observations]
        second = validate_blocked_profiles(*prepare(changed))
        np.testing.assert_array_equal(first.diagnostics['training_alpha'][0], second.diagnostics['training_alpha'][0])
        np.testing.assert_array_equal(first.diagnostics['training_premultiplied'][0], second.diagnostics['training_premultiplied'][0])
        self.assertGreater(float(np.max(np.abs(first.diagnostics['heldout_sse'][0]-second.diagnostics['heldout_sse'][0]))), 1)

    def test_fixed_independent_noise_reports_disagreement_not_a_universal_gate(self):
        alpha = np.zeros((8, 8))
        noise = np.random.default_rng(20260907).normal(0, 1.7, (12, 8, 8, 1))
        result = validate_blocked_profiles(*prepare(control(alpha, np.zeros(3), noise=noise, narrow=True), energy=3*1.7**2))
        counts = result.report['status_counts']
        self.assertGreater(counts['null_predicts_better_all_folds'], 0)
        self.assertGreater(counts['fold_disagreement'], 0)
        self.assertLess(counts['null_predicts_better_all_folds'], alpha.size)
        self.assertFalse(result.report['independent_folds'])

    def test_persistent_nuisance_and_camouflaged_art_are_observationally_indistinguishable(self):
        observations = control(np.zeros((1, 1)), np.zeros(3), narrow=True)
        # Transparent art plus persistent structured residual, OR an opaque
        # [110,150,90] drawing with no residual. Estimator receives identical RGB.
        observations = [replace(obs, image=np.array([[[110., 150., 90.]]])) for obs in observations]
        result = validate_blocked_profiles(*prepare(observations))
        self.assertEqual(result.diagnostics['status'][0, 0], 2)
        self.assertTrue(np.all(result.diagnostics['training_alpha'][:, 2, 0, 0] > .999))
        transparent_query = np.array([20., 30., 40.])
        opaque_query = result.diagnostics['training_premultiplied'][0, 2, 0, 0]
        self.assertGreater(np.max(np.abs(transparent_query-opaque_query)), 100)
        self.assertFalse(result.diagnostics['full_input_original_cap_admissible'][0, 0, 0])

    def test_true_partial_with_unseen_palette_remains_unresolved_on_observed_contexts(self):
        # A weak true drawing can be indistinguishable from transparent art plus
        # nuisance. The withheld NEW background is not represented by time folds.
        observations = control(np.zeros((1, 1)), np.zeros(3), narrow=True)
        shifts = np.repeat(np.array([1., -.5, -.5]), 4)
        observations = [replace(obs, image=obs.image+shifts[i]) for i, obs in enumerate(observations)]
        result = validate_blocked_profiles(*prepare(observations, energy=3.))
        # Record votes rather than asserting that the diagnostic certifies null.
        self.assertNotEqual(result.diagnostics['status'][0, 0], 2)
        self.assertTrue(any('Unseen palettes' in line for line in result.report['limitations']))
        true_alpha, true_p = .1, .1*np.array([100., 140., 80.])
        source_nuisance = np.asarray([obs.image-(true_p+(1-true_alpha)*obs.background) for obs in observations])
        self.assertLess(np.max(np.abs(source_nuisance)), 2)
        query = np.array([240., 20., 240.])
        self.assertGreater(np.max(np.abs(true_p+(1-true_alpha)*query-query)), 15)

    def test_occlusion_and_missing_training_excitation_abstain_without_resplitting(self):
        visibility = np.ones((12, 1, 2), bool)
        visibility[:4, 0, 0] = False
        observations = control(np.ones((1, 2)), np.array([20., 40., 220.]), visibility=visibility)
        result = validate_blocked_profiles(*prepare(observations))
        self.assertEqual(result.diagnostics['status'][0, 0], 0)
        self.assertEqual(result.report['fold_source_ids'], [list(range(4)), list(range(4, 8)), list(range(8, 12))])
        self.assertTrue(np.all(result.diagnostics['holdout_count'][0, 0, 0] == 0))
        flat_train = [replace(obs, background=np.full_like(obs.background, 100.)) if i >= 4 else obs
            for i, obs in enumerate(observations)]
        result = validate_blocked_profiles(*prepare(flat_train))
        self.assertEqual(result.diagnostics['status'][0, 1], 0)
        self.assertEqual(result.diagnostics['training_background_excitation'][0, 0, 1], 0)

    def test_original_binding_configuration_and_resource_limits(self):
        observations = control(np.ones((1, 1)), np.array([20., 40., 220.]))
        packets, conditioned = prepare(observations)
        def altered():
            for packet in packets():
                packet.mean = np.ones_like(packet.mean)
                yield packet
        with self.assertRaisesRegex(ValueError, 'replayed conditioning'):
            validate_blocked_profiles(altered, conditioned)
        with self.assertRaises(ValueError):
            validate_blocked_profiles(packets, conditioned, BlockedProfileConfig(maximum_sources=3))
        for value in (0, True, 1.5):
            with self.assertRaises(ValueError):
                BlockedProfileConfig(minimum_holdout_views=value)
        result = validate_blocked_profiles(packets, conditioned, BlockedProfileConfig(minimum_train_views=np.int64(4), comparison_energy_factor=np.float32(.05)))
        json.dumps(result.report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
