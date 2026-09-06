"""Independent controls for semantic evaluation data boundaries and strict tails."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadence.camera import CameraPath
from probes import eval_semantic as evaluation


class SemanticEvaluationTests(unittest.TestCase):
    def test_real_model_boundary_receives_only_even_source_images(self):
        frames = np.stack([np.full((8, 12, 3), i, np.float32) for i in range(10)])
        class StopAfterBoundary(Exception):
            pass
        def inspect(source, args, out):
            np.testing.assert_array_equal(source, frames[::2])
            self.assertEqual(len(source), 5)
            raise StopAfterBoundary
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(out=Path(directory), shot='unused', width=640, limit=100)
            with patch.object(evaluation, 'load_frames', return_value=(frames, [1, 1])), \
                 patch.object(evaluation, 'source_models', side_effect=inspect), \
                 patch.object(evaluation, '_reference_camera') as reference:
                with self.assertRaises(StopAfterBoundary):
                    evaluation.run_real(args, {})
                reference.assert_not_called()

    def test_model_arms_share_source_only_camera_and_no_semantic_fallback(self):
        source = np.stack([np.full((8, 12, 3), i * 2, np.float32) for i in range(3)])
        camera = CameraPath.from_positions([[0, 0]] * 3)
        masks = np.zeros(source.shape[:3], bool)
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(checkpoint='unused', config='unused', repo='unused', max_prompts=24)
            with patch.object(evaluation, 'estimate_camera', return_value=camera) as estimate, \
                 patch.object(evaluation, 'segment_screen', return_value=(masks, [])) as classical, \
                 patch.object(evaluation, 'infer_screen_masks', return_value=(masks, [])) as semantic, \
                 patch.object(evaluation, 'LayeredRenderer') as renderer:
                evaluation.source_models(source, args, Path(directory))
            self.assertIs(estimate.call_args.args[0], source)
            self.assertIs(classical.call_args.args[0], source)
            self.assertIs(semantic.call_args.args[0], source)
            self.assertIs(semantic.call_args.args[1], camera)
            self.assertEqual(semantic.call_args.kwargs['fallback'], 'none')
            self.assertNotIn('base_masks', semantic.call_args.kwargs)
            self.assertNotIn('frame_indices', semantic.call_args.kwargs)
            for call in renderer.call_args_list:
                self.assertIs(call.args[0], source)
                self.assertIs(call.args[1], camera)
                self.assertIsNone(call.kwargs['donor_world_masks'])

    def test_evidence_donors_use_each_source_callback_and_not_semantic_absence(self):
        source = np.zeros((3, 8, 12, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0]] * 3)
        masks = np.zeros(source.shape[:3], bool)
        score = np.array([[-2, -1, -.5], [0, 1, 3]], np.float32)
        def infer(frames, path, *args, **kwargs):
            self.assertIs(frames, source)
            self.assertIs(path, camera)
            for index in range(3):
                kwargs['evidence_callback'](index, score)
            return masks, []
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(checkpoint='unused', config='unused', repo='unused', max_prompts=24,
                             donor_policy='evidence')
            with patch.object(evaluation, 'estimate_camera', return_value=camera), \
                 patch.object(evaluation, 'segment_screen', return_value=(masks, [])), \
                 patch.object(evaluation, 'infer_screen_masks', side_effect=infer), \
                 patch.object(evaluation, 'LayeredRenderer') as renderer:
                evaluation.source_models(source, args, Path(directory))
            self.assertIsNone(renderer.call_args_list[0].kwargs['donor_world_masks'])
            actual = renderer.call_args_list[1].kwargs['donor_world_masks']
            expected = np.repeat(np.repeat(score <= -1, 4, axis=0), 4, axis=1)
            np.testing.assert_array_equal(actual, np.repeat(expected[None], 3, axis=0))
            self.assertFalse(actual[:, 4:].any())

    def test_missing_donor_callback_is_not_silently_treated_as_no_observation(self):
        source = np.zeros((3, 8, 12, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0]] * 3)
        masks = np.zeros(source.shape[:3], bool)
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(checkpoint='unused', config='unused', repo='unused', max_prompts=24,
                             donor_policy='evidence')
            with patch.object(evaluation, 'estimate_camera', return_value=camera), \
                 patch.object(evaluation, 'segment_screen', return_value=(masks, [])), \
                 patch.object(evaluation, 'infer_screen_masks', return_value=(masks, [])):
                with self.assertRaisesRegex(RuntimeError, 'omitted source donor evidence'):
                    evaluation.source_models(source, args, Path(directory))

    def test_strict_statistics_retain_known_tails_and_zero_errors(self):
        truth = np.zeros((2, 2, 3), np.float32)
        prediction = np.repeat(np.array([[3, 10], [25, 30]], np.float32)[:, :, None], 3, axis=2)
        regions = dict(raw_full_frame=np.ones((2, 2), bool), source_confirmed=np.ones((2, 2), bool))
        row = evaluation.score_row(7, truth, dict(classical=truth, sam_large=prediction), regions)
        pooled = evaluation.aggregate([row])
        stats = pooled['sam_large']['raw_full_frame']
        self.assertEqual(stats['pixels'], 4)
        self.assertEqual(stats['mae'], 17)
        self.assertEqual([stats['over_%d_pixels' % value] for value in (3, 10, 25)], [3, 2, 1])
        self.assertEqual(stats['maximum_pixel_mae'], 30)
        self.assertEqual(stats['worst_frames'][0]['index'], 7)
        self.assertEqual(pooled['classical']['raw_full_frame']['mae'], 0)
        self.assertEqual(row['blobs']['sam_large']['source_confirmed']['over_10']['pixels'], 2)
        changes = evaluation.tail_changes([row])
        self.assertEqual(changes['raw_full_frame']['over_10'], dict(new_pixels=2, removed_pixels=0))


if __name__ == '__main__':
    unittest.main()
