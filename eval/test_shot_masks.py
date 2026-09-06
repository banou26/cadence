"""Regression tests for shot-wide ownership selection and honest abstention."""
import unittest
from unittest.mock import patch

import numpy as np

from cadence.shot_masks import audit_shot_tracks, measure_shot_pair, select_shot_proposals
from probes.expand_shot_proposals import repeated_witness_scores


class ShotMaskTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((3, 64, 96, 3), np.float32)
        self.camera = np.repeat(np.eye(3)[None], 3, axis=0)
        self.score = np.full((64, 96), 2, np.float32)
        self.mask = np.zeros((64, 96), bool)
        self.mask[8:56, 8:88] = True

    def select(self, proposals):
        return select_shot_proposals(self.frames, self.camera, 1, proposals, self.score)

    @patch('cadence.shot_masks.measure_object_pair', return_value={'hold_space': 'screen'})
    def test_motion_supported_whole_contour_does_not_need_stability(self, measure):
        chosen, rows = self.select([(self.mask, {'stability': .1})])
        self.assertEqual(chosen, [0])
        self.assertEqual(rows[0]['reason'], 'observed_screen_pair')
        self.assertEqual(measure.call_count, 2)

    @patch('cadence.shot_masks.measure_object_pair')
    def test_world_pair_vetoes_identity_hypothesis(self, measure):
        measure.side_effect = [{'hold_space': 'world'}, {'hold_space': 'screen'}]
        chosen, rows = self.select([(self.mask, {})])
        self.assertEqual(chosen, [])
        self.assertEqual(rows[0]['reason'], 'observed_world_pair')

    @patch('cadence.shot_masks.measure_object_pair', return_value={'hold_space': 'unknown'})
    def test_unknown_is_not_an_accepted_screen_object(self, measure):
        chosen, rows = self.select([(self.mask, {})])
        self.assertEqual(chosen, [])
        self.assertEqual(rows[0]['reason'], 'no_observed_screen_pair')

    @patch('cadence.shot_masks.measure_object_pair', return_value={'hold_space': 'screen'})
    def test_redundant_part_does_not_create_another_object(self, measure):
        part = self.mask.copy()
        part[:, 48:] = False
        chosen, rows = self.select([(part, {}), (self.mask, {})])
        self.assertEqual(chosen, [1])
        self.assertEqual(rows[0]['selection_reason'], 'redundant_object_or_part')

    def test_non_boolean_mask_rejected(self):
        with self.assertRaises(ValueError):
            self.select([(self.mask.astype(np.uint8), {})])

    @patch('cadence.shot_masks.measure_object_pair')
    def test_insufficient_sampled_detail_retried_natively(self, measure):
        frame = np.zeros((64, 960, 3), np.float32)
        mask = np.ones(frame.shape[:2], bool)
        measure.side_effect = [dict(hold_space='unknown', reason='insufficient_texture'),
                               dict(hold_space='screen', reason='consistent_pair')]
        result = measure_shot_pair(frame, frame, mask, mask, np.eye(3))
        self.assertEqual(result['hold_space'], 'screen')
        self.assertEqual(measure.call_args.kwargs['max_width'], 960)
        self.assertEqual(result['bounded_resolution_attempt']['hold_space'], 'unknown')

    @patch('cadence.shot_masks.measure_object_pair')
    def test_mixed_motion_not_retried_until_a_model_passes(self, measure):
        frame = np.zeros((64, 960, 3), np.float32)
        mask = np.ones(frame.shape[:2], bool)
        measure.return_value = dict(hold_space='unknown', reason='mixed_local_motion')
        result = measure_shot_pair(frame, frame, mask, mask, np.eye(3))
        self.assertEqual(result['hold_space'], 'unknown')
        self.assertEqual(measure.call_count, 1)

    @patch('cadence.shot_masks.measure_object_pair')
    def test_redraw_support_not_carried_to_unobserved_pair(self, measure):
        measure.side_effect = [{'hold_space': 'unknown'}, {'hold_space': 'screen'}]
        tracks = np.repeat(self.mask[None, None], 3, axis=1)
        candidate, supported, unknown, report = audit_shot_tracks(
            self.frames, self.camera, tracks, [self.score] * 3)
        self.assertTrue(candidate[0, 10, 10])
        self.assertFalse(supported[0].any())
        self.assertTrue(unknown[0, 10, 10])
        self.assertTrue(supported[1, 10, 10])
        self.assertTrue(unknown[1, 0, 0])
        self.assertEqual(report['objects'][0]['pair_supported_sources'], [1, 2])
        self.assertGreater(report['uncovered_strong_screen_pixels'][1], 0)

    @patch('cadence.shot_masks.measure_object_pair', return_value={'hold_space': 'unknown'})
    def test_empty_proposals_do_not_certify_neutral_background(self, measure):
        tracks = np.zeros((0, 3, 64, 96), bool)
        candidate, supported, unknown, report = audit_shot_tracks(
            self.frames, self.camera, tracks, [self.score] * 3)
        self.assertFalse(candidate.any())
        self.assertFalse(supported.any())
        self.assertTrue(unknown.all())
        self.assertIn('not certified world', report['neutral_unproposed_pixels'])

    def test_repeated_witnesses_find_held_layer_without_redraw_votes(self):
        rng = np.random.default_rng(8)
        background = rng.uniform(10, 80, (64, 96, 3)).astype(np.float32)
        foreground = rng.uniform(140, 250, (32, 32, 3)).astype(np.float32)
        frames = np.stack([np.roll(background, 5 * i, axis=1) for i in range(4)])
        for frame in frames:
            frame[16:48, 24:56] = foreground
        frames[0, 16:48, 24:56] = 255 - foreground
        camera = np.repeat(np.eye(3)[None], 4, axis=0)
        camera[:, 0, 2] = np.arange(4) * 5
        scores, _ = repeated_witness_scores(frames, camera, width=96)
        self.assertGreater((scores[1, 20:44, 28:52] > 0).mean(), .8)
        self.assertLess((scores[0, 20:44, 28:52] > 0).mean(), .02)
        self.assertGreater((scores[1, 4:12, 24:64] < 0).mean(), .5)


if __name__ == '__main__':
    unittest.main()
