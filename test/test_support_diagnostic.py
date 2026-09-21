"""Tiny native-array and saved-PNG controls, independent of evaluation fixtures."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.resolve()))
try:
    SPEC = importlib.util.spec_from_file_location('native_support_diagnostic',
                                                Path(__file__).with_name('support_diagnostic.py'))
    diagnostic = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(diagnostic)
finally:
    sys.path.pop(0)
cv2.setNumThreads(1)


class NumericTests(unittest.TestCase):
    def test_whole_sample_counts_exclude_partial_and_outside_borders(self):
        seen = diagnostic.plate_seen(np.array([[.5, .5], [1., 1.]]), (3, 3), (5, 5))
        expected = np.zeros((5, 5), np.int32)
        expected[1:3, 1:3] += 1
        expected[1:4, 1:4] += 1
        np.testing.assert_array_equal(seen, expected)
        np.testing.assert_array_equal(
            diagnostic.plate_seen(np.array([[-1., -1.]]), (3, 3), (3, 3)),
            [[1, 1, 0], [1, 1, 0], [0, 0, 0]])

    def test_screen_label_uses_all_taps_and_does_not_replicate_support(self):
        seen = np.full((2, 2), 20, np.int32)
        seen[1, 1] = 19
        high, support = diagnostic.screen_support(seen, [1/32, 1/32], (2, 2))
        self.assertFalse(high[0, 0])  # The ineligible tap has only 1/1024 weight.
        self.assertTrue(support[0, 0])
        self.assertFalse(support[1, 1])
        seen.fill(20)
        high, support = diagnostic.screen_support(seen, [-.5, 0], (2, 3))
        np.testing.assert_array_equal(high, [[False, True, False]] * 2)
        np.testing.assert_array_equal(support, high)

    def test_soft_alpha_negative_placement_and_opaque_support_repair(self):
        image = np.full((2, 2, 3), 10, np.float32)
        opacity = np.ones((2, 2), np.float32)
        painted, support = np.zeros((2, 2), np.float32), np.zeros((2, 2), bool)
        state = np.full((2, 3, 4), 100 * 257, np.uint16)
        state[..., 3] = 32768
        state[1, 2, 3] = 65535
        original = state.copy()
        diagnostic.alpha_over(image, opacity, painted, support, state, -1, 0)
        alpha = np.float32(32768) / np.float32(65535)
        np.testing.assert_allclose(image[0], 100 * alpha + 10 * (1 - alpha))
        self.assertAlmostEqual(float(painted[0, 0]), float(alpha))
        self.assertFalse(support[0, 0])
        self.assertTrue(support[1, 1])
        np.testing.assert_array_equal(image[1, 1], [100] * 3)
        np.testing.assert_array_equal(state, original)
        before = image.copy()
        diagnostic.alpha_over(image, opacity, painted, support, state, 100, 100)
        np.testing.assert_array_equal(image, before)

    def test_unknown_errors_are_counted_not_scored_as_zero(self):
        error = np.array([[np.nan, 12]], np.float32)
        stats = diagnostic.error_stats(error, np.ones((1, 2), bool))
        self.assertEqual((stats['pixels'], stats['comparable_pixels'], stats['unknown_pixels']), (2, 1, 1))
        self.assertEqual(stats['sum_max_channel_error'], 12)
        self.assertEqual(stats['over10'], 1)
        unknown = diagnostic.error_stats(error, np.array([[True, False]]))
        self.assertIsNone(unknown['sum_max_channel_error'])
        self.assertIsNone(unknown['max_error'])

    def test_all_bins_and_strict_error_thresholds_include_every_pixel(self):
        bare = np.array([[0, 4, 4.5, 10], [10.5, 30, 30.5, 100]], np.float32)
        high = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], bool)
        painted = np.array([[0, .1, 0, 1], [0, .2, 0, 1]], np.float32)
        bins = diagnostic.frame_bins(bare, bare / 2, high, painted)
        self.assertEqual(len(bins), 4)
        self.assertEqual(sum(row['bare']['pixels'] for row in bins.values()), 8)
        stats = diagnostic.error_stats(bare, np.ones_like(high))
        self.assertEqual([stats[f'over{n}'] for n in (4, 10, 30)], [6, 4, 2])
        empty = diagnostic.error_stats(bare, np.zeros_like(high))
        self.assertEqual(empty['pixels'], 0)
        self.assertIsNone(empty['max_error'])


class SavedInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shot, self.layers, self.output = [self.root / n for n in ('clip', 'layers', 'diagnostic')]
        self.shot.mkdir()
        self.layers.mkdir()
        self.image = np.full((2, 3, 3), 25 * 257, np.uint16)
        for index in range(43):
            cv2.imwrite(str(self.shot / f'f{index:05d}.png'), self.image)
        cv2.imwrite(str(self.layers / 'plate.png'), self.image)
        (self.layers / 'layer-1').mkdir()
        state = np.full((1, 2, 4), 125 * 257, np.uint16)
        state[..., 3] = 32768
        cv2.imwrite(str(self.layers / 'layer-1/state-000.png'), state)
        (self.layers / 'layer-1/state-999.png').write_bytes(b'undeclared stale image')
        self.scene = {'shot': 'clip', 'frames': 43, 'size': [3, 2],
                      'plate': {'file': 'plate.png', 'at': [[0, 0]] * 43},
                      'layers': [{'layer': 1, 'states': 1, 'placements': [
                          {'frame': i, 'state': 0, 'x': -1, 'y': 0} for i in (0, 22)]}]}
        self.write_scene()

    def write_scene(self):
        (self.layers / 'layers.json').write_text(json.dumps(self.scene))

    def run_case(self):
        with patch('builtins.print'):
            return diagnostic.run(self.shot, self.layers, self.output)

    def test_full_saved_roundtrip_counts_maps_bindings_and_stale_unused_file(self):
        report = self.run_case()
        self.assertEqual([f['frame'] for f in report['frames']], list(range(43)))
        self.assertEqual(report['total_pixels'], 258)
        self.assertEqual(sum(v['bare']['pixels'] for v in report['totals'].values()), 258)
        self.assertEqual(report['totals']['seen_ge20_painted']['recomposed']['over30'], 2)
        self.assertEqual(report['totals']['seen_ge20_unpainted']['bare']['max_error'], 0)
        self.assertIsNone(report['totals']['seen_lt20_painted']['bare']['max_error'])
        self.assertFalse(any('999' in p for p in report['input_bindings']))
        self.assertFalse(report['scope']['truth_or_artifact_verdict'])
        diagnostic.verify(report['input_bindings'])
        diagnostic.verify(report['output_bindings'])
        self.assertEqual(len(report['output_bindings']), 4)
        with np.load(self.output / 'frame-00022.npz') as data:
            self.assertAlmostEqual(float(data['painted_alpha'][0, 0]), 32768 / 65535)
            self.assertTrue(data['recomposed_supported'].all())
        repeated = self.run_case()
        self.assertEqual(repeated['output_bindings'], report['output_bindings'])

    def test_flat_states_and_in_place_overwrite_preserve_experiments(self):
        name = 'layer-1-state-000.png'
        (self.layers/'layer-1/state-000.png').rename(self.layers/name)
        self.scene['layers'][0]['files'] = [name]
        self.write_scene()
        experiment = self.layers/'experiment.png'
        experiment.write_bytes(b'keep')
        with patch('builtins.print'):
            first = diagnostic.run(self.shot, self.layers)
            second = diagnostic.run(self.shot, self.layers)
        self.assertEqual(first['output_bindings'], second['output_bindings'])
        self.assertTrue((self.layers/'support-report.json').is_file())
        self.assertTrue((self.layers/'support-plate-seen.npz').is_file())
        self.assertTrue((self.layers/'support-frame-00000.npz').is_file())
        self.assertEqual(experiment.read_bytes(), b'keep')

    def test_missing_original_and_invalid_state_association_refuse(self):
        (self.shot / 'f00042.png').unlink()
        with self.assertRaisesRegex(ValueError, 'roster'):
            self.run_case()
        self.assertFalse((self.output / 'report.json').exists())
        cv2.imwrite(str(self.shot / 'f00042.png'), self.image)
        self.output = self.root / 'second'
        self.scene['layers'][0]['placements'][0]['state'] = 1
        self.write_scene()
        with self.assertRaisesRegex(ValueError, 'association'):
            self.run_case()

    def test_source_and_extraction_names_do_not_classify_images_as_sprites(self):
        self.shot = self.shot.rename(self.root / 'layer-clip')
        self.layers = self.layers.rename(self.root / 'layer-extraction')
        self.scene['shot'] = self.shot.name
        self.write_scene()
        report = self.run_case()
        self.assertEqual(report['frame_count'], 43)
        self.assertEqual(report['total_pixels'], 258)

    def test_late_source_change_prevents_completion(self):
        original = diagnostic.frame_bins
        changed = False
        def bins(*args):
            nonlocal changed
            if not changed:
                cv2.imwrite(str(self.shot / 'f00000.png'), self.image + 1)
                changed = True
            return original(*args)
        with patch.object(diagnostic, 'frame_bins', bins):
            with self.assertRaisesRegex(ValueError, 'changed input'):
                self.run_case()
        self.assertFalse((self.output / 'report.json').exists())

    def test_output_inside_extraction_is_rejected(self):
        self.output = self.layers / 'diagnostic'
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.run_case()

    def test_transparent_plate_keeps_unknown_mass_and_soft_sprite_not_fully_known(self):
        rgba = np.dstack([np.full_like(self.image, 65535), np.zeros((2, 3), np.uint16)])
        cv2.imwrite(str(self.layers / 'plate.png'), rgba)
        report = self.run_case()
        for arm in ('bare', 'recomposed'):
            totals = [v[arm] for v in report['totals'].values()]
            self.assertEqual(sum(t['unknown_pixels'] for t in totals), 258)
            self.assertEqual(sum(t['comparable_pixels'] for t in totals), 0)
            self.assertTrue(all(t['max_error'] is None for t in totals))
        with np.load(self.output / 'frame-00000.npz') as maps:
            self.assertTrue(np.isnan(maps['bare_error']).all())
            self.assertTrue(np.isnan(maps['recomposed_error']).all())
            self.assertAlmostEqual(float(maps['recomposed_opacity'][0, 0]), 32768/65535)

    def test_opaque_sprite_can_restore_comparability_over_missing_plate(self):
        cv2.imwrite(str(self.layers / 'plate.png'), np.zeros((2, 3, 4), np.uint16))
        state = np.full((1, 2, 4), 25*257, np.uint16)
        state[..., 3] = 65535
        cv2.imwrite(str(self.layers / 'layer-1/state-000.png'), state)
        report = self.run_case()
        total = report['totals']['seen_ge20_painted']['recomposed']
        self.assertEqual(total['pixels'], 2)
        self.assertEqual(total['comparable_pixels'], 2)
        self.assertEqual(total['unknown_pixels'], 0)
        self.assertEqual(total['max_error'], 0)
        self.assertEqual(sum(v['recomposed']['unknown_pixels'] for v in report['totals'].values()), 256)


if __name__ == '__main__':
    unittest.main()
