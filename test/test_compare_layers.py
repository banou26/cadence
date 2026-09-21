"""Tiny native saved-layer comparisons; actual ffmpeg tests use only3 small frames."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).parent.resolve()))
try:
    SPEC = importlib.util.spec_from_file_location('native_compare_layers', Path(__file__).with_name('compare_layers.py'))
    compare = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(compare)
finally:
    sys.path.pop(0)


class MetricTests(unittest.TestCase):
    def test_strict_crossings_healed_separate_from_new_and_means(self):
        original = np.zeros((2, 2, 3), np.float32)
        before = np.repeat(np.array([[10, 30], [31, 20]], np.float32)[..., None], 3, axis=2)
        after = np.repeat(np.array([[11, 30], [20, 31]], np.float32)[..., None], 3, axis=2)
        result = compare.metrics(original, before, after)
        self.assertEqual(result['before_mean_max_channel_error'], 22.75)
        self.assertEqual(result['after_mean_max_channel_error'], 23)
        self.assertEqual(result['changed_composite_pixels'], 3)
        self.assertEqual(result['new_bad_over10'], 1)
        self.assertEqual(result['healed_over10'], 0)
        self.assertEqual(result['new_bad_over30'], 1)
        self.assertEqual(result['healed_over30'], 1)
        self.assertEqual(result['positive_error_increase_sum'], 12)

    def test_display_order_aspect_and_original_odd_height_still(self):
        images = [np.full((3, 4, 3), color, np.float32) for color in (10, 100, 220)]
        preview = compare.comparison_frame(images, 64)
        self.assertEqual(preview.shape, (80, 192, 3))
        for column, color in enumerate((10, 100, 220)):
            self.assertTrue(np.all(preview[32:, column*64:(column+1)*64] == color))
        self.assertEqual(compare.comparison_frame(images, 4, exact_height=3).shape, (35, 12, 3))

    def test_unknown_is_counted_but_not_scored_or_called_healed(self):
        original = np.zeros((2, 3, 3), np.float32)
        before, after = np.full_like(original, 20), np.full_like(original, 250)
        before_alpha = np.array([[1, 0, 1], [1, .5, 1]], np.float32)
        after_alpha = np.array([[1, 1, 0], [1, 1, .5]], np.float32)
        after[0, 0], after[1, 0] = 10, 31
        row = compare.metrics(original, before, after, before_alpha, after_alpha)
        self.assertEqual(row['pixels'], 6)
        self.assertEqual(row['compared_pixels'], 2)
        self.assertEqual(row['before_unknown_pixels'], 2)
        self.assertEqual(row['after_unknown_pixels'], 2)
        self.assertEqual(row['newly_unknown_pixels'], 2)
        self.assertEqual(row['newly_observed_pixels'], 2)
        self.assertEqual(row['before_error_sum'], 40)
        self.assertEqual(row['after_error_sum'], 41)
        self.assertEqual(row['after_mean_max_channel_error'], 20.5)
        self.assertEqual(row['healed_over10'], 1)
        self.assertEqual(row['new_bad_over30'], 1)
        self.assertEqual(row['changed_composite_pixels'], 6)

    def test_no_common_observation_is_unavailable_not_zero_error(self):
        original = np.zeros((1, 2, 3), np.float32)
        row = compare.metrics(original, original, original, np.ones((1, 2)), np.zeros((1, 2)))
        self.assertEqual(row['pixels'], 2)
        self.assertEqual(row['compared_pixels'], 0)
        self.assertEqual(row['changed_composite_pixels'], 2)
        self.assertEqual(row['after_unknown_pixels'], 2)
        self.assertEqual(row['new_bad_over30'], 0)
        for field in ('before_mean_max_channel_error', 'after_mean_max_channel_error',
                      'before_max_error', 'after_max_error', 'maximum_error_increase',
                      'newly_observed_error_sum', 'newly_observed_mean_max_channel_error', 'newly_observed_max_error'):
            self.assertIsNone(row[field])
        self.assertEqual(row['newly_observed_over10'], 0)
        self.assertEqual(row['newly_observed_over30'], 0)
        with self.assertRaisesRegex(ValueError, 'opacity'):
            compare.metrics(original, original, original, np.ones((1, 2)), np.full((1, 2), 1.1))

    def test_newly_observed_right_and_wrong_pixels_scored_separately(self):
        original = np.zeros((1, 6, 3), np.float32)
        after = np.repeat(np.array([[0, 10, 30, 31, 100, 200]], np.float32)[..., None], 3, axis=2)
        before_alpha = np.array([[0, .5, 0, .5, 1, 0]], np.float32)
        after_alpha = np.array([[1, 1, 1, 1, 1, .5]], np.float32)
        row = compare.metrics(original, original, after, before_alpha, after_alpha)
        self.assertEqual(row['newly_observed_pixels'], 4)
        self.assertEqual(row['newly_observed_error_sum'], 71)
        self.assertEqual(row['newly_observed_mean_max_channel_error'], 17.75)
        self.assertEqual(row['newly_observed_max_error'], 31)
        self.assertEqual(row['newly_observed_over10'], 2)
        self.assertEqual(row['newly_observed_over30'], 1)
        self.assertEqual(row['compared_pixels'], 1)
        self.assertEqual(row['after_error_sum'], 100)
        self.assertEqual(row['new_bad_over30'], 1)
        self.assertEqual(row['healed_over10'], 0)
        self.assertEqual(row['healed_over30'], 0)


class NativeComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.shot, self.before, self.after, self.output = [self.root/name for name in ('clip', 'before', 'after', 'compare')]
        self.shot.mkdir()
        self.before.mkdir()
        (self.before/'layer-1').mkdir()
        original = np.full((3, 4, 3), 100*257, np.uint16)
        for frame in range(3):
            cv2.imwrite(str(self.shot/f'f{frame:05d}.png'), original)
        cv2.imwrite(str(self.before/'plate.png'), original)
        state = np.full((1, 3, 4), 100*257, np.uint16)
        state[..., 3] = [0, 32768, 65535]
        cv2.imwrite(str(self.before/'layer-1/state-000.png'), state)
        cv2.imwrite(str(self.before/'layer-1/state-001.png'), state)
        self.scene = dict(shot='clip', frames=3, size=[4, 3],
            plate=dict(file='plate.png', at=[[0., 0.]]*3), layers=[dict(layer=1, states=2,
                placements=[dict(frame=i, state=0, x=-1, y=0) for i in (0, 2)])])
        (self.before/'layers.json').write_text(json.dumps(self.scene))
        shutil.copytree(self.before, self.after)
        candidate = original.copy()
        candidate[0, 0] = 150*257
        candidate[0, 1] = 200*257
        candidate[2, 3] = 40*257
        cv2.imwrite(str(self.after/'plate.png'), candidate)

    def run_case(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return compare.run(self.shot, self.before, self.after, self.output, panel_width=64, **kwargs)

    def test_real_tiny_encoder_clock_full_frame_metrics_soft_alpha_and_worst_still(self):
        threads = cv2.getNumThreads()
        result = self.run_case()
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertEqual(result['frame_count'], 3)
        self.assertEqual([row['frame'] for row in result['frames']], [0, 1, 2])
        self.assertEqual(result['totals']['pixels'], 36)
        self.assertEqual(result['totals']['compared_pixels'], 36)
        self.assertEqual(result['totals']['before_unknown_pixels'], 0)
        self.assertEqual(result['totals']['after_unknown_pixels'], 0)
        self.assertEqual(result['totals']['before_max_error'], 0)
        self.assertEqual(result['totals']['new_bad_over10'], 7)
        self.assertEqual(result['totals']['new_bad_over30'], 5)
        self.assertEqual(result['totals']['healed_over30'], 0)
        self.assertEqual(result['totals']['changed_composite_pixels'], 7)
        self.assertEqual(result['worst_new_damage']['frame'], 1)
        self.assertTrue(result['worst_new_damage']['has_new_threshold_crossings'])
        self.assertEqual(result['movie']['fps'], 24)
        self.assertEqual(result['movie']['frames'], 3)
        self.assertEqual(result['movie']['duration'], '1/8')
        self.assertEqual(result['movie']['width'], 192)
        self.assertTrue(result['movie']['clock_verified'])
        self.assertFalse(result['scope']['retimed'])
        self.assertEqual(result['labels'][2], 'FILLED PLATE (GUESS)')
        self.assertEqual(result['plate_changed_pixels'], 3)
        self.assertTrue(Path(result['plate_overview']).is_file())
        self.assertIsNone(result['plate_detail'])
        still = cv2.imread(result['worst_new_damage']['path'])
        self.assertEqual(still.shape, (35, 12, 3))
        self.assertTrue(np.all(still[32:, :8] == 100))
        np.testing.assert_array_equal(still[32, 8], [150]*3)
        compare.verify(result['input_bindings'])
        compare.verify(result['output_bindings'])

    def test_identical_plate_means_no_new_damage_and_earliest_fallback(self):
        shutil.copyfile(self.before/'plate.png', self.after/'plate.png')
        result = self.run_case()
        self.assertEqual(result['totals']['changed_composite_pixels'], 0)
        self.assertEqual(result['totals']['after_error_sum'], 0)
        self.assertEqual(result['worst_new_damage']['frame'], 0)
        self.assertFalse(result['worst_new_damage']['has_new_threshold_crossings'])

    def test_rgba_unknown_plate_alpha_over_counts_checkerboard_and_labels(self):
        plate = np.full((3, 4, 4), 65535, np.uint16)
        plate[..., :3] = 100*257
        for y, x in ((0, 0), (0, 1), (2, 3)):
            plate[y, x, :3], plate[y, x, 3] = 65535, 0
        cv2.imwrite(str(self.after/'plate.png'), plate)
        source_bytes = (self.after/'plate.png').read_bytes()
        result = self.run_case()
        self.assertEqual(result['labels'][2], 'CLAUDE + UNKNOWN MASK')
        self.assertEqual(result['plate_changed_pixels'], 3)
        self.assertEqual(result['plate_opacity_changed_pixels'], 3)
        self.assertEqual(result['totals']['pixels'], 36)
        self.assertEqual(result['totals']['compared_pixels'], 29)
        self.assertEqual(result['totals']['before_unknown_pixels'], 0)
        self.assertEqual(result['totals']['after_unknown_pixels'], 7)
        self.assertEqual(result['totals']['newly_unknown_pixels'], 7)
        self.assertEqual(result['plate_detail']['mask_source'], 'plate alpha')
        self.assertTrue(Path(result['plate_detail']['path']).is_file())
        self.assertEqual(result['totals']['after_error_sum'], 0)
        self.assertEqual(result['totals']['healed_over30'], 0)
        self.assertEqual([row['compared_pixels'] for row in result['frames']], [10, 9, 10])
        still = cv2.imread(result['worst_new_damage']['path'])
        np.testing.assert_array_equal(still[32, 8], [130]*3)
        np.testing.assert_array_equal(still[32, 9], [100]*3)
        np.testing.assert_array_equal(still[34, 11], [160]*3)
        overview = cv2.imread(result['plate_overview'])
        np.testing.assert_array_equal(overview[68, 0], [160]*3)
        self.assertEqual((self.after/'plate.png').read_bytes(), source_bytes)

    def test_fully_unknown_trial_has_explicit_empty_error_denominator(self):
        self.scene['layers'] = []
        for directory in (self.before, self.after):
            (directory/'layers.json').write_text(json.dumps(self.scene))
        cv2.imwrite(str(self.after/'plate.png'), np.zeros((3, 4, 4), np.uint16))
        result = self.run_case()
        self.assertEqual(result['totals']['pixels'], 36)
        self.assertEqual(result['totals']['compared_pixels'], 0)
        self.assertEqual(result['totals']['after_unknown_pixels'], 36)
        self.assertIsNone(result['totals']['after_mean_max_channel_error'])
        self.assertIsNone(result['totals']['after_max_error'])
        self.assertIsNone(result['totals']['before_max_error'])
        self.assertEqual(result['totals']['changed_composite_pixels'], 36)
        self.assertIsNone(result['totals']['newly_observed_error_sum'])
        self.assertIsNone(result['totals']['newly_observed_mean_max_channel_error'])
        self.assertIsNone(result['totals']['newly_observed_max_error'])

    def test_recovered_source_metrics_and_explicit_label_override(self):
        plate = np.full((3, 4, 4), 65535, np.uint16)
        plate[..., :3] = 100*257
        for y, x in ((0, 0), (0, 1), (2, 3)):
            plate[y, x, 3] = 0
        cv2.imwrite(str(self.before/'plate.png'), plate)
        labels = []
        render = compare.comparison_frame
        def observe(*args, **kwargs):
            labels.append(kwargs.get('labels'))
            return render(*args, **kwargs)
        with patch.object(compare, 'comparison_frame', side_effect=observe):
            result = self.run_case(after_label='RECOVERED FROM SOURCE')
        totals = result['totals']
        expected = 2*(50*(1-32768/65535)+60)+210
        self.assertEqual(totals['newly_observed_pixels'], 7)
        self.assertAlmostEqual(totals['newly_observed_error_sum'], expected, places=4)
        self.assertAlmostEqual(totals['newly_observed_mean_max_channel_error'], expected/7, places=4)
        self.assertEqual(totals['newly_observed_max_error'], 100)
        self.assertEqual(totals['newly_observed_over10'], 7)
        self.assertEqual(totals['newly_observed_over30'], 5)
        self.assertEqual(totals['after_error_sum'], 0)
        self.assertEqual(totals['healed_over30'], 0)
        self.assertEqual(result['labels'][2], 'RECOVERED FROM SOURCE')
        self.assertEqual(result['labels'][1], 'REFERENCE LAYERS')
        self.assertIn(('REFERENCE PLATE',), labels)
        self.assertFalse(any('CLAUDE BASELINE PLATE' in item for item in labels))
        self.assertTrue(any(item == ('RECOVERED FROM SOURCE',) for item in labels))
        self.assertTrue(any(len(item) == 3 and item[-1] == 'RECOVERED FROM SOURCE' for item in labels))

    def test_label_override_requires_nonempty_single_line(self):
        for label in ('', ' \t', 'wrong\nlabel', 3):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, 'after label'):
                self.run_case(after_label=label)
        self.assertFalse(self.output.exists())

    def test_newly_observed_aggregate_survives_empty_frames_before_and_after(self):
        plate = np.full((3, 4, 4), 65535, np.uint16)
        plate[..., :3] = 100*257
        plate[0, 1, 3] = 0
        cv2.imwrite(str(self.before/'plate.png'), plate)
        result = self.run_case()
        self.assertEqual([row['newly_observed_pixels'] for row in result['frames']], [0, 1, 0])
        self.assertEqual([row['newly_observed_error_sum'] for row in result['frames']], [None, 100, None])
        self.assertEqual(result['totals']['newly_observed_pixels'], 1)
        self.assertEqual(result['totals']['newly_observed_error_sum'], 100)
        self.assertEqual(result['totals']['newly_observed_mean_max_channel_error'], 100)
        self.assertEqual(result['totals']['newly_observed_max_error'], 100)
        self.assertEqual(result['totals']['newly_observed_over30'], 1)

    def test_fractional_sampling_has_no_hidden_rgb_halo(self):
        plate = np.zeros((3, 4, 4), np.uint16)
        plate[..., :3] = [0, 0, 65535]
        plate[:, 0] = [65535, 0, 0, 65535]
        cv2.imwrite(str(self.after/'plate.png'), plate)
        color, opacity = compare.read_plate(self.after/'plate.png')
        sampled, alpha = compare.sample_plate(color, opacity, .5, 0, 1, 1)
        np.testing.assert_array_equal(sampled[0, 0], [127.5, 0, 0])
        self.assertEqual(alpha[0, 0], .5)
        np.testing.assert_array_equal(compare.checkerboard(sampled, alpha)[0, 0], [207.5, 80, 80])

    def test_plate_overview_and_bound_mask_detail_show_change_hidden_by_opaque_state(self):
        plate = cv2.imread(str(self.before/'plate.png'), cv2.IMREAD_UNCHANGED)
        plate[0, 1] = 200*257
        cv2.imwrite(str(self.after/'plate.png'), plate)
        self.scene['layers'][0]['placements'] = [dict(frame=i, state=0, x=-1, y=0) for i in range(3)]
        for directory in (self.before, self.after):
            (directory/'layers.json').write_text(json.dumps(self.scene))
        mask = np.zeros((3, 4), np.uint8)
        mask[0, 1] = 255
        mask_path = self.after/'plate-unknown-mask.png'
        cv2.imwrite(str(mask_path), mask)
        result = self.run_case()
        self.assertEqual(result['plate_changed_pixels'], 1)
        self.assertEqual(result['totals']['changed_composite_pixels'], 0)
        self.assertEqual(result['totals']['new_bad_over10'], 0)
        self.assertEqual(result['plate_detail']['bounds_xyxy'], [0, 0, 4, 3])
        self.assertEqual(result['input_bindings'][str(mask_path)], compare.digest(mask_path))
        detail = cv2.imread(result['plate_detail']['path'])
        self.assertFalse(np.array_equal(detail[32:, :4], detail[32:, 4:]))
        compare.verify(result['output_bindings'])

    def test_artwork_and_pose_changes_are_refused_before_encoding(self):
        state = cv2.imread(str(self.after/'layer-1/state-000.png'), cv2.IMREAD_UNCHANGED)
        state[0, 0, 0] += 1
        cv2.imwrite(str(self.after/'layer-1/state-000.png'), state)
        with self.assertRaisesRegex(ValueError, 'artwork'):
            self.run_case()
        self.assertFalse(self.output.exists())
        shutil.copyfile(self.before/'layer-1/state-000.png', self.after/'layer-1/state-000.png')
        self.scene['plate']['at'][0] = [.5, 0]
        (self.after/'layers.json').write_text(json.dumps(self.scene))
        with self.assertRaisesRegex(ValueError, 'only the plate'):
            self.run_case()

    def test_missing_source_and_invalid_placement_are_refused(self):
        source = self.shot/'f00002.png'
        saved = source.read_bytes()
        source.unlink()
        with self.assertRaisesRegex(ValueError, 'roster'):
            self.run_case()
        source.write_bytes(saved)
        self.scene['layers'][0]['placements'][0]['state'] = 7
        (self.before/'layers.json').write_text(json.dumps(self.scene))
        with self.assertRaisesRegex(ValueError, 'placement'):
            self.run_case()

    def test_default_rejects_changed_placements_and_state_roster(self):
        for change in ('placement', 'roster'):
            scene = json.loads(json.dumps(self.scene))
            if change == 'placement':
                scene['layers'][0]['placements'][0]['x'] = 1
            else:
                scene['layers'][0]['states'] = 1
            (self.after/'layers.json').write_text(json.dumps(scene))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'only the plate'):
                self.run_case()
        self.assertFalse(self.output.exists())

    def test_opt_in_uses_each_arms_artwork_placements_camera_and_canvas(self):
        scene = json.loads(json.dumps(self.scene))
        scene['plate']['at'] = [[1, 0], [2, 1], [0, 0]]
        scene['layers'][0]['states'] = 1
        scene['layers'][0]['placements'] = [dict(frame=0, state=0, x=-1, y=1),
                                           dict(frame=1, state=0, x=2, y=2)]
        (self.after/'layers.json').write_text(json.dumps(scene))
        y, x = np.indices((5, 6))
        plate = np.repeat((10*y+5*x)[..., None], 3, axis=2).astype(np.uint16)*257
        cv2.imwrite(str(self.after/'plate.png'), plate)
        state = np.array([[[200*257]*3+[32768], [220*257]*3+[65535]]], np.uint16)
        cv2.imwrite(str(self.after/'layer-1/state-000.png'), state)
        captures = []
        original_metrics = compare.metrics
        def observe(original, before, after, *args):
            captures.append((before.copy(), after.copy()))
            return original_metrics(original, before, after, *args)
        with patch.object(compare, 'metrics', side_effect=observe):
            report = self.run_case(allow_artwork_changes=True)
        for frame, ((before, after), (px, py)) in enumerate(zip(captures, scene['plate']['at'])):
            np.testing.assert_array_equal(before, np.full((3, 4, 3), 100, np.float32))
            expected = plate[py:py+3, px:px+4].astype(np.float32)/257
            if frame == 0:
                expected[1, 0] = 220
            elif frame == 1:
                alpha = np.float32(32768)/np.float32(65535)
                expected[2, 2] = np.float32(200)*alpha+expected[2, 2]*(1-alpha)
                expected[2, 3] = 220
            np.testing.assert_array_equal(after, expected)
        self.assertEqual(report['status'], 'complete_native_layer_comparison')
        self.assertEqual(report['comparison_mode'], 'independent_layers')
        self.assertTrue(report['artwork_changed'])
        self.assertTrue(report['placements_changed'])
        self.assertTrue(report['camera_poses_changed'])
        self.assertFalse(report['scope']['only_plate_allowed_to_differ'])
        self.assertFalse(report['scope']['artwork_and_placements_unchanged'])
        self.assertFalse(report['plate_pixel_comparison_available'])
        self.assertIsNone(report['plate_changed_pixels'])
        self.assertIsNone(report['plate_opacity_changed_pixels'])
        self.assertIsNone(report['plate_detail'])
        self.assertEqual(report['labels'][2], 'CANDIDATE LAYERS')
        self.assertIn(str(self.after/'layer-1/state-000.png'), report['input_bindings'])
        compare.verify(report['input_bindings'])
        compare.verify(report['output_bindings'])

    def test_opt_in_alpha_repair_is_newly_observed_not_healed(self):
        before = json.loads(json.dumps(self.scene))
        before['layers'] = []
        (self.before/'layers.json').write_text(json.dumps(before))
        after = json.loads(json.dumps(self.scene))
        after['layers'][0]['states'] = 1
        after['layers'][0]['placements'] = [dict(frame=i, state=0, x=0, y=0) for i in range(3)]
        (self.after/'layers.json').write_text(json.dumps(after))
        for directory in (self.before, self.after):
            cv2.imwrite(str(directory/'plate.png'), np.zeros((3, 4, 4), np.uint16))
        cv2.imwrite(str(self.after/'layer-1/state-000.png'), np.array([[[25700, 25700, 25700, 65535]]], np.uint16))
        report = self.run_case(allow_artwork_changes=True)
        self.assertEqual(report['totals']['newly_observed_pixels'], 3)
        self.assertEqual(report['totals']['newly_observed_error_sum'], 0)
        self.assertEqual(report['totals']['after_unknown_pixels'], 33)
        self.assertEqual(report['totals']['compared_pixels'], 0)
        self.assertEqual(report['totals']['healed_over30'], 0)

    def test_opt_in_still_rejects_other_shot_size_or_frame_count(self):
        for field, value in (('shot', 'other'), ('size', [6, 3]), ('frames', 4)):
            scene = json.loads(json.dumps(self.scene))
            scene[field] = value
            if field == 'frames':
                scene['plate']['at'].append([0, 0])
            (self.after/'layers.json').write_text(json.dumps(scene))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'shot, frame count, and screen size'):
                self.run_case(allow_artwork_changes=True)
        self.assertFalse(self.output.exists())

    def test_opt_in_validates_even_unused_after_state_before_encoding(self):
        cv2.imwrite(str(self.after/'layer-1/state-001.png'), np.zeros((1, 3, 4), np.uint8))
        with patch.object(compare, 'encode') as encoder, self.assertRaisesRegex(ValueError, 'uint16'):
            self.run_case(allow_artwork_changes=True)
        encoder.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_opt_in_late_after_artwork_mutation_refuses_completion(self):
        original_metrics = compare.metrics
        mutated = False
        def mutate(*args):
            nonlocal mutated
            row = original_metrics(*args)
            if not mutated:
                path = self.after/'layer-1/state-001.png'
                state = cv2.imread(str(path), -1)
                state[0, 0, 0] += 1
                cv2.imwrite(str(path), state)
                mutated = True
            return row
        with patch.object(compare, 'metrics', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed input'):
            self.run_case(allow_artwork_changes=True)
        self.assertFalse((self.output/'comparison-report.json').exists())

    def test_hide_baseline_only_changes_video_not_metrics_or_still(self):
        report = self.run_case(hide_baseline=True, after_label='LATEST LAYERS')
        self.assertEqual(report['movie']['width'], 128)
        self.assertEqual(report['movie']['height'], 80)
        self.assertEqual(report['video_labels'], ['ORIGINAL', 'LATEST LAYERS'])
        self.assertEqual(report['labels'], ['ORIGINAL', 'REFERENCE LAYERS', 'LATEST LAYERS'])
        self.assertEqual(report['totals']['new_bad_over30'], 5)
        self.assertEqual(report['totals']['before_max_error'], 0)
        self.assertEqual(cv2.imread(report['worst_new_damage']['path']).shape, (35, 12, 3))

    def test_opt_in_and_video_flags_require_booleans(self):
        for options in ({'allow_artwork_changes': 1}, {'hide_baseline': 'yes'}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'boolean'):
                self.run_case(**options)

    def test_late_source_mutation_refuses_complete_report(self):
        original = compare.metrics
        changed = False
        def mutate(*args):
            nonlocal changed
            result = original(*args)
            if not changed:
                image = cv2.imread(str(self.shot/'f00002.png'), cv2.IMREAD_UNCHANGED)
                cv2.imwrite(str(self.shot/'f00002.png'), image+1)
                changed = True
            return result
        with patch.object(compare, 'metrics', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed input'):
            self.run_case()
        self.assertFalse((self.output/'comparison-report.json').exists())

    def test_generator_failure_reaps_encoder_and_restores_threads(self):
        cv2.imwrite(str(self.shot/'f00001.png'), np.zeros((3, 4, 3), np.uint8))
        original, processes = compare.subprocess.Popen, []
        def launch(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process
        threads = cv2.getNumThreads()
        with patch.object(compare.subprocess, 'Popen', side_effect=launch), self.assertRaisesRegex(ValueError, 'uint16'):
            self.run_case()
        self.assertEqual(len(processes), 1)
        self.assertTrue(all(process.poll() is not None for process in processes))
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertFalse((self.output/'comparison-report.json').exists())

    def test_existing_output_is_reused_without_touching_unrelated_files(self):
        self.output.mkdir()
        unrelated = self.output/'experiment.txt'
        unrelated.write_text('keep this')
        first = self.run_case()
        second = self.run_case()
        self.assertEqual(first['totals'], second['totals'])
        self.assertEqual(unrelated.read_text(), 'keep this')
        self.assertEqual(Path(second['movie']['path']).name, 'comparison.mp4')
        self.assertTrue((self.output/'comparison-report.json').is_file())
        self.assertFalse(any(p.name.startswith('.comparison-') for p in self.output.iterdir()))
        self.output = self.after/'comparison'
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.run_case()

    def test_exact_candidate_review_directory_is_reusable(self):
        self.output = self.after/'review'
        result = self.run_case()
        self.assertEqual(Path(result['movie']['path']).parent, self.output)
        compare.verify(result['input_bindings'])
        self.run_case()

    def test_default_output_reuses_layer_directory_and_preserves_inputs(self):
        bound = {str(path): compare.digest(path) for path in self.after.rglob('*') if path.is_file()}
        with redirect_stdout(io.StringIO()):
            first = compare.run(self.shot, self.before, self.after, panel_width=64)
            second = compare.run(self.shot, self.before, self.after, panel_width=64)
        self.assertEqual(Path(first['movie']['path']), self.after/'comparison.mp4')
        self.assertEqual(first['totals'], second['totals'])
        compare.verify(bound)
        self.assertFalse((self.after/'review').exists())
        self.assertFalse(self.output.exists())

    def test_current_layers_reference_is_not_labeled_as_historical_baseline(self):
        with redirect_stdout(io.StringIO()):
            result = compare.run(self.shot, self.after, self.after, panel_width=64, hide_baseline=True)
        self.assertEqual(result['video_labels'], ['ORIGINAL', 'LATEST LAYERS'])
        self.assertFalse(result['scope']['historical_baseline'])
        self.assertEqual(result['labels'][1], 'REFERENCE LAYERS')
        self.assertNotIn('CLAUDE BASELINE', result['labels'])
        self.assertGreater(result['totals']['after_error_sum'], 0)
        self.assertEqual(result['totals']['after_error_sum'], result['totals']['before_error_sum'])

    def test_flat_state_files_are_placement_equivalent_to_legacy_layout(self):
        layer = self.scene['layers'][0]
        layer['files'] = [f'layer-1-state-{i:03d}.png' for i in range(layer['states'])]
        for i, name in enumerate(layer['files']):
            (self.after/'layer-1'/f'state-{i:03d}.png').rename(self.after/name)
        (self.after/'layer-1').rmdir()
        (self.after/'layers.json').write_text(json.dumps(self.scene))
        result = self.run_case()
        self.assertFalse(result['artwork_changed'])
        self.assertFalse(result['placements_changed'])
        self.assertEqual(result['totals']['new_bad_over30'], 5)
        self.assertIn(str(self.after/'layer-1-state-000.png'), result['input_bindings'])

    def test_output_name_collision_with_plate_or_state_is_refused(self):
        for kind in ('plate', 'state'):
            with self.subTest(kind=kind):
                scene = json.loads(json.dumps(self.scene))
                target = self.after/'plate-before-after.png'
                if kind == 'plate':
                    shutil.copyfile(self.after/'plate.png', target)
                    scene['plate']['file'] = target.name
                else:
                    shutil.copyfile(self.after/'layer-1/state-000.png', target)
                    scene['layers'][0]['files'] = [target.name, 'layer-1/state-001.png']
                (self.after/'layers.json').write_text(json.dumps(scene))
                saved = target.read_bytes()
                with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'overlaps an input'):
                    compare.run(self.shot, self.before, self.after, panel_width=64)
                self.assertEqual(target.read_bytes(), saved)
                self.assertFalse((self.after/'comparison.mp4').exists())

    def test_linked_output_is_refused_without_modifying_target(self):
        self.output.mkdir()
        target = self.root/'unrelated.txt'
        target.write_text('keep linked data')
        destination = self.output/'comparison-report.json'
        for link in ('symbolic', 'hard'):
            with self.subTest(link=link):
                if link == 'symbolic':
                    destination.symlink_to(target)
                else:
                    destination.hardlink_to(target)
                with self.assertRaisesRegex(ValueError, 'link'):
                    self.run_case()
                self.assertEqual(target.read_text(), 'keep linked data')
                destination.unlink()

    def test_failed_rerun_removes_stale_complete_report_but_preserves_movie(self):
        first = self.run_case()
        movie = Path(first['movie']['path'])
        saved = movie.read_bytes()
        cv2.imwrite(str(self.shot/'f00001.png'), np.zeros((3, 4, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, 'uint16'):
            self.run_case()
        self.assertFalse((self.output/'comparison-report.json').exists())
        self.assertEqual(movie.read_bytes(), saved)
        self.assertFalse(any(p.name.startswith('.comparison-') for p in self.output.iterdir()))

    def test_named_manifests_share_directory_and_bind_selected_plate_and_states(self):
        scene = json.loads(json.dumps(self.scene))
        scene['plate']['file'] = 'foreground-plate.png'
        scene['layers'][0]['files'] = ['foreground-state-000.png', 'foreground-state-001.png']
        shutil.copyfile(self.before/'plate.png', self.after/scene['plate']['file'])
        for index, name in enumerate(scene['layers'][0]['files']):
            state = cv2.imread(str(self.after/'layer-1'/f'state-{index:03d}.png'), -1)
            state[0, 0, 0] += 1
            cv2.imwrite(str(self.after/name), state)
        selected = self.after/'foreground-layers.json'
        selected.write_text(json.dumps(scene))
        # This belongs to the default plate, not the named candidate.
        cv2.imwrite(str(self.after/'plate-unknown-mask.png'), np.ones((9, 9), np.uint8))
        bound = {str(path): compare.digest(path) for path in self.after.rglob('*') if path.is_file()}
        with redirect_stdout(io.StringIO()):
            first = compare.run(self.shot, self.after, self.after, panel_width=64,
                after_manifest=selected.name, allow_artwork_changes=True)
            second = compare.run(self.shot, self.after, self.after, panel_width=64,
                after_manifest=selected.name, allow_artwork_changes=True)
        self.assertEqual(first['totals'], second['totals'])
        self.assertEqual(first['after_manifest'], str(selected))
        self.assertEqual(first['before_manifest'], str(self.after/'layers.json'))
        self.assertTrue(first['artwork_changed'])
        self.assertEqual(first['totals']['after_error_sum'], 0)
        self.assertGreater(first['totals']['before_error_sum'], 0)
        self.assertIn(str(selected), first['input_bindings'])
        self.assertIn(str(self.after/'foreground-state-000.png'), first['input_bindings'])
        self.assertIn(str(self.after/'foreground-plate.png'), first['input_bindings'])
        self.assertNotIn(str(self.after/'plate-unknown-mask.png'), first['input_bindings'])
        self.assertEqual(first['scope']['reference'], 'separate manifests in the same layer directory')
        self.assertTrue(first['scope']['historical_baseline'])
        self.assertEqual(first['labels'][2], 'CANDIDATE LAYERS')
        compare.verify(bound)
        self.assertEqual(Path(first['movie']['path']), self.after/'comparison.mp4')

    def test_named_reference_uses_exact_selected_manifest(self):
        selected = self.after/'foreground-layers.json'
        selected.write_text(json.dumps(self.scene))
        with redirect_stdout(io.StringIO()):
            report = compare.run(self.shot, self.after, self.after, panel_width=64,
                before_manifest=selected.name, after_manifest=selected.name)
        self.assertFalse(report['scope']['historical_baseline'])
        self.assertEqual(report['labels'][2], 'LATEST LAYERS')
        self.assertIn(str(selected), report['input_bindings'])
        self.assertNotIn(str(self.after/'layers.json'), report['input_bindings'])

    def test_manifest_filename_escape_and_symlink_are_refused_before_encoding(self):
        for name in ('../layers.json', 'nested/layers.json', str(self.after/'layers.json'),
                     'layers.txt', '', None, 3):
            with self.subTest(name=name), patch.object(compare, 'encode') as encoder:
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    self.run_case(after_manifest=name)
                encoder.assert_not_called()
        selected = self.after/'linked-layers.json'
        selected.symlink_to(self.before/'layers.json')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.run_case(after_manifest=selected.name)
        self.assertFalse(self.output.exists())

    def test_selected_manifest_cannot_be_overwritten_by_review_report(self):
        selected = self.after/'comparison-report.json'
        selected.write_text(json.dumps(self.scene))
        saved = selected.read_bytes()
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'overlaps an input'):
            compare.run(self.shot, self.before, self.after, panel_width=64,
                after_manifest=selected.name)
        self.assertEqual(selected.read_bytes(), saved)
        self.assertFalse((self.after/'comparison.mp4').exists())

    def test_selected_manifest_mutation_refuses_completion(self):
        selected = self.after/'foreground-layers.json'
        selected.write_text(json.dumps(self.scene))
        original = compare.metrics
        changed = False
        def mutate(*args):
            nonlocal changed
            row = original(*args)
            if not changed:
                selected.write_text(selected.read_text()+'\n')
                changed = True
            return row
        with patch.object(compare, 'metrics', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed input'):
            self.run_case(after_manifest=selected.name)
        self.assertFalse((self.output/'comparison-report.json').exists())


if __name__ == '__main__':
    unittest.main()
