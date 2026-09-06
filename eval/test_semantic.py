"""Independent mask/evidence controls without importing SAM 2 or model weights."""
import unittest
from unittest.mock import patch

import numpy as np

from cadence.camera import CameraPath
from cadence.semantic import classify_proposal, filter_world_components, infer_screen_masks, select_proposals


class MockPredictor:
    def __init__(self, proposals):
        self.proposals = proposals
        self.images = []
        self.prompts = []

    def set_image(self, image):
        self.images.append(image.copy())

    def predict(self, **kwargs):
        self.prompts.append(kwargs)
        return np.where(self.proposals, 4.0, -4.0), np.linspace(.5, .99, len(self.proposals)), None


class SemanticTests(unittest.TestCase):
    def test_raw_proposal_callback_is_readonly_and_precedes_component_filter(self):
        frames = np.zeros((3, 32, 48, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]])
        score = np.zeros((32, 48), np.float32)
        score[8:24, 8:24] = 3
        score[27, 40] = -3
        proposal = score != 0
        seen = []

        def callback(frame, index, logits, metadata):
            self.assertFalse(logits.flags.writeable)
            self.assertGreater(logits[27, 40], metadata['mask_threshold'])
            self.assertEqual(metadata['component_filter']['removed_pixels'], 1)
            seen.append((frame, index))

        with patch('cadence.semantic._evidence', return_value=(score, {}, score)):
            masks, _ = infer_screen_masks(frames, camera, 'unused',
                predictor=MockPredictor(proposal[None]), max_prompts=1, frame_indices=[1],
                proposal_callback=callback)
        self.assertEqual(seen, [(1, 0)])
        self.assertFalse(masks[0, 27, 40])
        self.assertTrue(masks[0, 8:24, 8:24].all())

    def test_disconnected_world_parts_cannot_borrow_main_object_support(self):
        frames = np.zeros((3, 64, 80, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]])
        score = np.zeros((64, 80), np.float32)
        score[20:55, 40:70] = 3
        score[8, 8], score[9, 9] = -3.744, -2.690
        score[10, 25] = 3
        score[14, 30] = -.5
        proposal = score != 0
        proposal[15, 15] = True
        with patch('cadence.semantic._evidence', return_value=(score, {}, score)):
            masks, rows = infer_screen_masks(frames, camera, 'unused', predictor=MockPredictor(proposal[None]),
                                             max_prompts=1, frame_indices=[1])
        self.assertFalse(masks[0, 8, 8])
        self.assertFalse(masks[0, 9, 9])
        self.assertTrue(masks[0, 10, 25])
        self.assertTrue(masks[0, 15, 15])
        self.assertTrue(masks[0, 14, 30])
        self.assertTrue(masks[0, 20:55, 40:70].all())
        row = rows[0]['proposals'][0]['component_filter']
        self.assertEqual(row['removed_components'], 1)
        self.assertEqual(row['removed_pixels'], 2)
        self.assertEqual(row['removed'][0]['bounds'], [8, 8, 2, 2])

    def test_component_veto_preserves_tiny_positive_neutral_and_mixed_parts(self):
        score = np.zeros((24, 24), np.float32)
        score[2, 2] = 3
        score[8, 8] = -.5
        score[14, 14], score[14, 15] = 3, -1
        score[20, 20], score[21, 21] = -3, -2
        mask = score != 0
        mask[5, 5] = True
        original = mask.copy()
        result, rows = filter_world_components(mask, score)
        self.assertTrue(result[2, 2])
        self.assertTrue(result[5, 5])
        self.assertTrue(result[8, 8])
        self.assertTrue(result[14, 14:16].all())
        self.assertFalse(result[20, 20])
        self.assertFalse(result[21, 21])
        np.testing.assert_array_equal(mask, original)
        self.assertEqual(rows['kept_unresolved_components'], 2)

    def test_component_veto_keeps_native_odd_phase_world_stroke_visible(self):
        score = np.zeros((16, 16), np.float32)
        score[1:5, 1:5] = 3
        score[:, 10] = -3
        mask = np.zeros((32, 32), bool)
        mask[2:10, 2:10] = True
        mask[:, 21] = True
        result, rows = filter_world_components(mask, score)
        self.assertTrue(result[2:10, 2:10].all())
        self.assertFalse(result[:, 21].any())
        self.assertEqual(rows['removed_pixels'], 32)

    def test_evidence_callback_includes_no_prompt_frames_in_requested_order(self):
        frames = np.zeros((3, 40, 60, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0]] * 3)
        observed = []
        def callback(index, score):
            observed.append((index, score.shape, score.copy()))
            self.assertFalse(score.flags.writeable)
            with self.assertRaises(ValueError):
                score[0, 0] = 7
        masks, _ = infer_screen_masks(frames, camera, 'absent.pt', max_width=30,
                                      frame_indices=[2, 0], evidence_callback=callback)
        self.assertEqual([item[:2] for item in observed], [(2, (20, 30)), (0, (20, 30))])
        self.assertTrue(all(not item[2].any() for item in observed))
        self.assertFalse(masks.any())

    def test_world_held_character_and_mixed_object_are_rejected(self):
        mask = np.zeros((80, 100), bool)
        mask[10:70, 20:80] = True
        score = np.zeros(mask.shape, np.float32)
        score[20:60, 30:70] = -3
        self.assertFalse(classify_proposal(mask, score, .99)['accepted'])
        score[10:20, 20:30] = 5
        row = classify_proposal(mask, score, .99)
        self.assertEqual(row['reason'], 'conflicting_world_evidence')
        score[:] = 0
        score[15:65, 25:75] = 3
        self.assertTrue(classify_proposal(mask, score, .3)['accepted'])

    def test_whole_object_beats_high_quality_head_and_duplicate(self):
        whole = np.zeros((80, 100), bool)
        whole[10:70, 20:80] = True
        head = np.zeros_like(whole)
        head[10:30, 20:80] = True
        score = np.zeros(whole.shape, np.float32)
        score[whole] = 3
        proposals = [(head, .99, {}), (whole, .05, {}), (whole.copy(), .04, {})]
        selected, rows = select_proposals(proposals, score)
        self.assertEqual(selected, [1])
        self.assertFalse(rows[0]['selected'])
        self.assertEqual(rows[0]['selection_reason'], 'redundant_object_or_part')

    def test_no_evidence_skips_model_and_does_not_inherit_base_false_positives(self):
        frames = np.zeros((3, 40, 60, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0]] * 3)
        with patch('cadence.semantic._load_predictor', side_effect=AssertionError('model must stay lazy')):
            masks, rows = infer_screen_masks(frames, camera, 'absent.pt', base_masks=np.ones((3, 40, 60), bool))
        self.assertFalse(masks.any())
        self.assertTrue(all(row['status'] == 'no_screen_evidence' for row in rows))

    def test_localized_and_unstable_neutral_expansions_are_rejected(self):
        score = np.zeros((80, 100), np.float32)
        score[30:60, 30:60] = 3
        all_image = np.ones(score.shape, bool)
        good = np.zeros(score.shape, bool)
        good[20:70, 20:70] = True
        candidates = [(all_image, .01, dict(stability=.95)),
                      (all_image, .99, dict(stability=.40)), (good, .50, dict(stability=.90))]
        selected, rows = select_proposals(candidates, score)
        self.assertEqual(selected, [2])
        self.assertEqual(rows[0]['reason'], 'localized_screen_evidence')
        self.assertEqual(rows[1]['reason'], 'unstable_model_contour')

    def test_thin_native_world_conflict_survives_analysis_downsampling(self):
        score = np.zeros((16, 16), np.float32)
        score[1:5, 1:5] = 3
        score[:, 10] = -3
        native = np.zeros((32, 32), bool)
        native[2:10, 2:10] = True
        native[:, 21] = True
        selected, rows = select_proposals([(native, .99, {})], score)
        self.assertEqual(selected, [])
        self.assertGreater(rows[0]['strong_world_pixels'], 0)

    def test_proposal_excluding_its_positive_prompt_is_not_selected(self):
        score = np.ones((16, 16), np.float32) * 3
        selected, rows = select_proposals([(np.ones(score.shape, bool), .99,
                                            dict(prompt_inside=False, stability=.99))], score)
        self.assertEqual(selected, [])
        self.assertEqual(rows[0]['reason'], 'positive_prompt_excluded')

    def test_local_effect_cannot_pin_a_remote_neutral_background(self):
        score = np.zeros((80, 120), np.float32)
        score[:, :15] = 4
        row = classify_proposal(np.ones(score.shape, bool), score, .99)
        self.assertEqual(row['reason'], 'localized_screen_evidence')
        self.assertLess(row['spatial_support'], .5)
        # A neutral object interior is permitted when its observed perimeter
        # establishes screen motion across the object's spatial extent.
        score[:] = 0
        score[:4] = score[-4:] = 4
        score[:, :4] = score[:, -4:] = 4
        self.assertTrue(classify_proposal(np.ones(score.shape, bool), score, .5)['accepted'])

    def test_native_geometry_and_embedding_reuse_with_source_only_scoring(self):
        frames = np.zeros((3, 80, 120, 3), np.float32)
        frames[:] = [11, 22, 33]
        camera = CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]])
        score = np.zeros((40, 60), np.float32)
        score[5:15, 10:20] = 3
        score[25:35, 40:50] = 3
        native = np.repeat(np.repeat(score > 0, 2, axis=0), 2, axis=1)
        predictor = MockPredictor(native[None])
        with patch('cadence.semantic._evidence', return_value=(score, {}, np.zeros_like(score))) as evidence:
            masks, rows = infer_screen_masks(frames, camera, 'unused', predictor=predictor,
                                             max_width=60, max_prompts=3, frame_indices=[1],
                                             base_masks=np.ones((3, 80, 120), bool))
        self.assertEqual(masks.shape, (1, 80, 120))
        np.testing.assert_array_equal(masks[0], native)
        self.assertEqual(len(predictor.images), 1)
        self.assertEqual(len(predictor.prompts), 3)
        np.testing.assert_array_equal(predictor.images[0][0, 0], [33, 22, 11])
        self.assertEqual(evidence.call_args.args[0].shape, (3, 40, 60, 3))
        self.assertEqual(evidence.call_args.args[2], 1)
        for prompt in predictor.prompts:
            self.assertTrue(prompt['normalize_coords'])
            self.assertTrue(prompt['multimask_output'])
            self.assertEqual(prompt['point_labels'][0], 1)
            x, y = np.floor((prompt['point_coords'][0] + .5) / 2).astype(int)
            self.assertGreaterEqual(score[y, x], 1)
        self.assertEqual(rows[0]['fallback_pixels'], 0)

    def test_explicit_motion_fallback_replaces_matched_base_component(self):
        frames = np.zeros((3, 80, 120, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]])
        score = np.zeros((80, 120), np.float32)
        score[10:30, 10:30] = 3
        score[50:70, 80:100] = 3
        base = np.zeros((3, 80, 120), bool)
        base[:, 5:35, 5:35] = True
        base[:, 50:70, 80:100] = True
        base[:, 50:70, 5:25] = True
        proposal = np.zeros((1, 80, 120), bool)
        proposal[:, 10:30, 10:30] = True
        with patch('cadence.semantic._evidence', return_value=(score, {}, score)):
            masks, rows = infer_screen_masks(frames, camera, 'unused', predictor=MockPredictor(proposal),
                                             base_masks=base, max_prompts=2, fallback='motion', frame_indices=[1])
        self.assertFalse(masks[0, 6, 6])
        self.assertTrue(masks[0, 60, 90])
        self.assertFalse(masks[0, 60, 10])
        self.assertEqual(rows[0]['fallback_pixels'], 400)

    def test_fallback_preserves_other_object_joined_by_a_coarse_bridge(self):
        frames = np.zeros((3, 32, 64, 3), np.float32)
        camera = CameraPath.from_positions([[0, 0], [-2, 0], [-4, 0]])
        score = np.zeros((32, 64), np.float32)
        score[8:24, 4:20] = 3
        score[8:24, 40:56] = 3
        base = np.repeat((score > 0)[None], 3, axis=0)
        base[:, 15, 20:40] = True
        proposal = np.zeros((1, 32, 64), bool)
        proposal[:, 8:24, 4:20] = True
        with patch('cadence.semantic._evidence', return_value=(score, {}, score)):
            masks, _ = infer_screen_masks(frames, camera, 'unused', predictor=MockPredictor(proposal),
                                          base_masks=base, max_prompts=2, fallback='motion', frame_indices=[1])
        self.assertEqual(int(masks[0, 8:24, 40:56].sum()), 256)


if __name__ == '__main__':
    unittest.main()
