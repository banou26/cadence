"""Tiny analytic controls for raw held-out original contrast scoring."""
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import Mock

import numpy as np

from cadence.covariance_integer_drawing import CovarianceIntegerConfig, _precision
from cadence.inverse_drawing import CompositeObservation, InverseDrawing, _readonly
from cadence.noise_calibration import NoiseCalibration
from probes.source_fold_prefix import SourceFoldPrefix
from probes.source_fold_scoring import STAGES, score_fold_pair
from probes.v15_scene_pipeline import observation_hash


def prefix(*, missing=(), covariance=None):
    covariance = np.eye(3) if covariance is None else np.asarray(covariance, np.float64)
    calibration = NoiseCalibration(covariance, np.sqrt(np.diag(covariance)), 1.,
        True, 'synthetic_training_calibration', {}, {}, {'source_ids': [0, 2, 4]})
    config = CovarianceIntegerConfig()
    precision, metric = _precision(calibration, config)
    alpha = np.array([[.5, 1.], [0., .25]], np.float32)
    color = np.array([[[20., 30., 40.], [70., 80., 90.]],
        [[0., 0., 0.], [10., 20., 30.]]], np.float32)
    drawing = InverseDrawing('a', _readonly(color), _readonly(alpha),
        _readonly(np.ones((2, 2), bool)), _readonly(np.full((2, 2), 3)),
        _readonly(np.ones((2, 2), np.float32)), True,
        {'covariance_metric': metric, 'source_ids': [0, 2, 4]})
    stages = {stage: {} if 'a' in missing else {'a': drawing} for stage in STAGES}
    report = dict(schema='fresh_source_fold_prefix_v1', status='complete_fresh_training_prefix',
        training_source_ids=[0, 2, 4], excluded_source_ids=[1, 3],
        drawing_ids=[] if missing else ['a'], missing_drawing_ids=list(missing),
        local_shape=[2, 2], screen_shape=[4, 5], precision_refit_in_fold=True,
        precision=precision.tolist(), config={'covariance': asdict(config)})
    temporal = Mock()
    temporal.predict.side_effect = AssertionError('scoring must not predict withheld grain')
    return SourceFoldPrefix(stages, calibration, temporal, {}, report)


def observation(source_id, *, position=(1, 1), image=(100., 110., 120.),
                background=(80., 90., 100.), visible=True, identity='a'):
    matrix = np.eye(3)
    matrix[:2, 2] = position
    return CompositeObservation(source_id, identity, source_id/24,
        np.broadcast_to(image, (4, 5, 3)), np.broadcast_to(background, (4, 5, 3)),
        matrix, np.full((4, 5), visible, bool))


class SourceFoldScoringTests(unittest.TestCase):
    def test_same_screen_pixel_maps_to_distinct_canonical_texels(self):
        result = prefix()
        q = observation(3, position=(1, 1), image=(80, 90, 100))
        h = observation(1, position=(0, 1), image=(75, 80, 85))
        scored = score_fold_pair(result, q, h, (1, 1))
        self.assertEqual(scored['endpoints']['query']['canonical_xy'], [0, 0])
        self.assertEqual(scored['endpoints']['held']['canonical_xy'], [1, 0])
        for row in scored['stages'].values():
            self.assertTrue(row['available'])
            self.assertEqual(row['predicted_query_bgr'], [60., 75., 90.])
            self.assertEqual(row['predicted_held_bgr'], [70., 80., 90.])
            self.assertEqual(row['residual_bgr'], [-15., -15., -15.])
            self.assertAlmostEqual(row['quadratic_error'], 675.)
        result.temporal.predict.assert_not_called()
        json.dumps(scored, allow_nan=False)

    def test_translated_exterior_uses_raw_background_not_clamped_canonical(self):
        q = observation(3, position=(-3, 1), background=(150, 140, 130))
        h = observation(1, position=(1, 1))
        scored = score_fold_pair(prefix(), q, h, (1, 1))
        self.assertTrue(scored['endpoints']['query']['outside_canvas'])
        self.assertEqual(scored['stages']['original_gls']['predicted_query_bgr'], [150., 140., 130.])
        self.assertEqual(scored['stages']['original_gls']['residual_bgr'], [90., 65., 40.])

    def test_common_correlated_grain_cancels_but_different_grain_does_not(self):
        result = prefix()
        q = observation(3, image=(64, 81, 98))
        h = observation(1, position=(0, 1), image=(74, 86, 98))
        zero = score_fold_pair(result, q, h, (1, 1))
        self.assertEqual(zero['stages']['original_gls']['quadratic_error'], 0.)
        q = observation(3, image=(65, 83, 101))
        changed = score_fold_pair(result, q, h, (1, 1))
        self.assertEqual(changed['stages']['original_gls']['residual_bgr'], [-1., -2., -3.])
        self.assertAlmostEqual(changed['stages']['original_gls']['quadratic_error'], 14.)
        self.assertFalse(changed['threshold_applied'])
        self.assertFalse(changed['winner_selected'])

    def test_fresh_non_diagonal_precision_is_used_for_every_stage(self):
        result = prefix(covariance=[[3, 1, .5], [1, 2, .4], [.5, .4, 1]])
        scored = score_fold_pair(result, observation(3), observation(1, position=(0, 1)), (1, 1))
        w = np.array(result.report['precision'])
        residual = np.array([-10., -5., 0.])
        for row in scored['stages'].values():
            self.assertAlmostEqual(row['quadratic_error'], float(residual @ w @ residual))

    def test_occlusion_and_censorship_preserve_all_unavailable_reasons(self):
        scored = score_fold_pair(prefix(), observation(3, visible=False, image=(0, 80, 90)),
            observation(1, image=(10, 255, 20)), (1, 1))
        self.assertEqual(scored['status'], 'unavailable')
        for row in scored['stages'].values():
            self.assertEqual(row['unavailable_reasons'], ['query_occluded', 'query_censored', 'held_censored'])
            self.assertIsNone(row['quadratic_error'])

    def test_interior_lost_support_and_uncertified_exterior_are_unavailable(self):
        result = prefix()
        drawing = result.stages['occupancy']['a']
        result.stages['occupancy']['a'] = replace(drawing, supported=np.zeros((2, 2), bool))
        scored = score_fold_pair(result, observation(3), observation(1), (1, 1))
        self.assertEqual(scored['stages']['occupancy']['unavailable_reasons'], ['query_unsupported', 'held_unsupported'])
        self.assertEqual(scored['available_stages'], 2)
        result.stages['occupancy']['a'] = replace(drawing, outside_known=False)
        scored = score_fold_pair(result, observation(3, position=(4, 3)), observation(1), (1, 1))
        self.assertEqual(scored['stages']['occupancy']['unavailable_reasons'], ['query_exterior_uncertified'])

    def test_missing_art_and_conditioning_stage_are_not_substituted(self):
        result = prefix()
        result.stages.pop('conditioned_gls')
        scored = score_fold_pair(result, observation(3), observation(1), (1, 1))
        self.assertEqual(scored['stages']['conditioned_gls']['unavailable_reasons'], ['missing_stage'])
        missing = score_fold_pair(prefix(missing=('a',)), observation(3), observation(1), (1, 1))
        for row in missing['stages'].values():
            self.assertIn('missing_artwork', row['unavailable_reasons'])
            self.assertFalse(row['available'])

    def test_insufficient_prefix_keeps_missing_precision_explicit(self):
        result = prefix(missing=('a',))
        result = replace(result, calibration=None)
        result.report.update(status='insufficient_training_sources', precision_refit_in_fold=False)
        result.report.pop('precision')
        scored = score_fold_pair(result, observation(3), observation(1), (1, 1))
        self.assertIsNone(scored['precision'])
        for row in scored['stages'].values():
            self.assertIn('missing_precision', row['unavailable_reasons'])

    def test_trained_unknown_same_id_and_cross_art_endpoints_are_rejected(self):
        for q, h in ((observation(0), observation(1)), (observation(5), observation(1)),
                     (observation(1), observation(1)), (observation(3, identity='b'), observation(1))):
            with self.subTest(q=q.source_id, h=h.source_id, art=q.drawing_id):
                with self.assertRaises(ValueError):
                    score_fold_pair(prefix(), q, h, (1, 1))

    def test_bad_pixel_shape_and_fractional_poses_are_rejected(self):
        for xy in ((-1, 1), (5, 1), (1.0, 1), (True, 1), (1,), None):
            with self.subTest(xy=xy), self.assertRaises(ValueError):
                score_fold_pair(prefix(), observation(3), observation(1), xy)
        with self.assertRaises(ValueError):
            score_fold_pair(prefix(), observation(3, position=(1.5, 1)), observation(1), (1, 1))

    def test_metric_or_calibration_roster_mismatch_cannot_be_scored(self):
        for mode in ('recorded', 'stage', 'calibration', 'not_fresh'):
            result = prefix()
            if mode == 'recorded':
                result.report['precision'][0][0] += .1
            elif mode == 'stage':
                drawing = result.stages['occupancy']['a']
                result.stages['occupancy']['a'] = replace(drawing, report={'covariance_metric': {'precision': (2*np.eye(3)).tolist()}})
            elif mode == 'calibration':
                result.calibration.diagnostics['source_ids'].append(1)
            else:
                result.report['precision_refit_in_fold'] = False
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                score_fold_pair(result, observation(3), observation(1), (1, 1))

    def test_originals_and_fit_arrays_remain_byte_exact_with_separate_bindings(self):
        result = prefix()
        q, h = observation(3), observation(1)
        hashes = observation_hash(q), observation_hash(h)
        drawing = result.stages['original_gls']['a']
        before = tuple(getattr(drawing, k).tobytes() for k in ('alpha', 'premultiplied', 'supported'))
        scored = score_fold_pair(result, q, h, (1, 1))
        self.assertEqual(hashes, (observation_hash(q), observation_hash(h)))
        self.assertEqual(scored['source_observation_hashes'], dict(query=hashes[0], held=hashes[1]))
        self.assertEqual(before, tuple(getattr(drawing, k).tobytes() for k in ('alpha', 'premultiplied', 'supported')))
        self.assertFalse(scored['source_context_grouping_verified_here'])
        self.assertFalse(scored['upstream_source_bindings_verified_here'])
        self.assertFalse(scored['physical_premultiplication_verified_here'])
        self.assertEqual(scored['residual_definition'], 'predicted_difference - observed_difference')


if __name__ == '__main__':
    unittest.main()
