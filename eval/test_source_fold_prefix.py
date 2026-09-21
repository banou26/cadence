"""Real small-scene fits exercise training-only nuisance and graph refitting."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.noise_calibration import calibrate_noise
from cadence.screen_grain_conditioning import fit_screen_grain
from eval.test_v15_scene_pipeline import SourceFacade
from probes import source_fold_prefix as prefix
from probes.source_fold_view import FoldSourceView


class GuardedScene(SourceFacade):
    def __init__(self, *, held=(), grain=True):
        super().__init__(grain=grain)
        self.held, self.reads = set(held), []

    def source_observation(self, source_id):
        if source_id in self.held:
            raise AssertionError('withheld original accessed by training')
        self.reads.append(source_id)
        return super().source_observation(source_id)


class SourceFoldPrefixTests(unittest.TestCase):
    def test_real_prefix_refits_every_stage_without_held_reads(self):
        case = GuardedScene(held=(1, 6))
        fold = FoldSourceView(case, (1, 6))
        result = prefix.fit_source_fold_prefix(fold)
        self.assertEqual(result.report['status'], 'complete_fresh_training_prefix')
        self.assertEqual(set(case.reads), {0, 2, 3, 4, 5, 7})
        self.assertEqual(result.temporal.source_ids, fold.source_ids)
        self.assertEqual(tuple(result.calibration.diagnostics['source_ids']), fold.source_ids)
        self.assertTrue(result.report['precision_refit_in_fold'])
        self.assertTrue(result.report['temporal_refit_in_fold'])
        self.assertFalse(result.report['held_source_observations_read'])
        self.assertFalse(result.report['withheld_grain_predictions'])
        self.assertTrue(result.report['outside_known_canvas_assumed'])
        self.assertFalse(result.report['outside_known_canvas_verified_here'])
        for identity, drawing in result.stages['original_gls'].items():
            self.assertTrue(set(drawing.report['source_ids']).issubset(set(fold.source_ids)))
            for stage in ('conditioned_gls', 'occupancy'):
                other = result.stages[stage][identity]
                for name in ('supported', 'observation_count', 'information_ratio'):
                    self.assertEqual(getattr(drawing, name).tobytes(), getattr(other, name).tobytes())
            coverage = result.report['fitted'][identity]['conditioning_coverage']
            self.assertEqual(coverage['training_visible_pixel_occurrences'], int(drawing.observation_count.sum()))
            self.assertEqual(coverage['training_visible_pixel_occurrences'],
                coverage['validated_nuisance_pixel_occurrences'] + coverage['unavailable_nuisance_pixel_occurrences'])
        self.assertEqual(sum(row['conditioning_coverage']['validated_nuisance_pixel_occurrences']
            for row in result.report['fitted'].values()), result.temporal.report['predicted_queries'])
        json.dumps(result.report, allow_nan=False)

    def test_matches_explicit_fresh_numerical_pipeline_not_archived_metric(self):
        case = GuardedScene(held=(2, 5))
        fold = FoldSourceView(case, (2, 5))
        result = prefix.fit_source_fold_prefix(fold)
        observations = list(fold())
        calibration = calibrate_noise(iter(observations))
        originals = {identity: fit_covariance_integer_drawing(
            (obs for obs in observations if obs.drawing_id == identity), fold.local_shape,
            noise_calibration=calibration, outside_known=True) for identity in fold.drawing_ids}
        precision = np.asarray(originals['front'].report['covariance_metric']['precision'])
        temporal = fit_screen_grain(lambda: iter(observations), fold.local_shape,
            precision=precision, original_noise_energy=float(np.trace(precision @ calibration.bgr_covariance)),
            outside_known=True)
        np.testing.assert_array_equal(result.calibration.bgr_covariance, calibration.bgr_covariance)
        np.testing.assert_array_equal(result.temporal.covariance, temporal.covariance)
        np.testing.assert_array_equal(result.temporal.predictions, temporal.predictions)
        for identity, original in originals.items():
            actual = fit_conditioned_drawing(
                lambda: (temporal.predict(obs) for obs in observations if obs.drawing_id == identity),
                original, calibration)
            for name, expected in (('original_gls', original), ('conditioned_gls', actual.baseline),
                                   ('occupancy', actual.drawing)):
                for field in ('alpha', 'premultiplied', 'supported'):
                    np.testing.assert_array_equal(getattr(result.stages[name][identity], field), getattr(expected, field))

    def test_clean_fold_preserves_original_arrays(self):
        fold = FoldSourceView(GuardedScene(held=(0, 7), grain=False), (0, 7))
        result = prefix.fit_source_fold_prefix(fold)
        self.assertEqual(result.calibration.pooled_sigma, 0)
        for identity, original in result.stages['original_gls'].items():
            self.assertIs(result.stages['conditioned_gls'][identity], original)
            self.assertIs(result.stages['occupancy'][identity], original)
            coverage = result.report['fitted'][identity]['conditioning_coverage']
            self.assertEqual(coverage['validated_nuisance_pixel_occurrences'], 0)
            self.assertGreater(coverage['unavailable_nuisance_pixel_occurrences'], 0)

    def test_missing_artwork_and_too_few_frames_stay_explicit(self):
        case = GuardedScene(held=(0, 1, 2, 3))
        result = prefix.fit_source_fold_prefix(FoldSourceView(case, case.held))
        self.assertEqual(result.report['missing_drawing_ids'], ['front'])
        self.assertEqual(set(result.stages['occupancy']), {'turned'})
        for held in (tuple(range(7)), tuple(range(8))):
            case = GuardedScene(held=held)
            result = prefix.fit_source_fold_prefix(FoldSourceView(case, held))
            self.assertEqual(result.report['status'], 'insufficient_training_sources')
            self.assertIsNone(result.calibration)
            self.assertEqual(result.report['available_stages'], [])

    def test_insufficient_noise_calibration_is_not_a_full_data_fallback(self):
        class Invisible(GuardedScene):
            def source_observation(self, source_id):
                obs = super().source_observation(source_id)
                return replace(obs, unoccluded=np.zeros(self.screen_shape, bool))
        result = prefix.fit_source_fold_prefix(FoldSourceView(Invisible(held=(1,)), (1,)))
        self.assertEqual(result.report['status'], 'insufficient_fold_noise_calibration')
        self.assertFalse(result.calibration.reliable)
        self.assertEqual(result.report['available_stages'], [])

    def test_insufficient_temporal_nulls_keep_only_original_stage(self):
        grain = prefix.ScreenGrainConfig(minimum_training_paths=100_000, maximum_training_paths=100_000)
        result = prefix.fit_source_fold_prefix(FoldSourceView(GuardedScene(held=(1,)), (1,)), grain=grain)
        self.assertEqual(result.report['status'], 'original_only_insufficient_fold_null_trajectories')
        self.assertEqual(result.report['available_stages'], ['original_gls'])
        self.assertIsNone(result.temporal)
        self.assertFalse(result.report['temporal_refit_in_fold'])

    def test_training_mutation_is_not_swallowed_as_insufficient_data(self):
        case = GuardedScene(held=(2,))
        fold = FoldSourceView(case, (2,))
        original = prefix.calibrate_noise
        def changing(observations, **kwargs):
            result = original(observations, **kwargs)
            case.changed = True
            return result
        with patch.object(prefix, 'calibrate_noise', changing), self.assertRaises(ValueError):
            prefix.fit_source_fold_prefix(fold)

    def test_bad_configs_and_unexpected_temporal_errors_propagate(self):
        fold = FoldSourceView(GuardedScene(held=(0,)), (0,))
        with self.assertRaises(ValueError):
            prefix.fit_source_fold_prefix(fold, noise={})
        with patch.object(prefix, 'fit_screen_grain', side_effect=ValueError('unexpected numerical failure')):
            with self.assertRaisesRegex(ValueError, 'unexpected numerical failure'):
                prefix.fit_source_fold_prefix(fold)


if __name__ == '__main__':
    unittest.main()
