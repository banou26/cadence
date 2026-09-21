"""Tiny local falsifications, not a full source-decomposition benchmark."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2

from eval import source_decomposition_controls as controls


class SourceDecompositionControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = controls.run_controls()

    def test_camera_only_perfect_masks_are_preserved(self):
        result = self.report['camera_only_held']
        self.assertEqual(result['totals']['false_positive'], 0)
        self.assertEqual(result['totals']['false_negative'], 0)
        self.assertEqual(result['truth_coverage'], 1.0)
        self.assertEqual(result['totals']['true_pixels'], 175)

    def test_same_held_artwork_with_independent_motion_grows_false_footprint(self):
        first, second = (self.report[name] for name in
            ('camera_only_held', 'differential_motion_held'))
        self.assertEqual(first['artwork_sha256'], second['artwork_sha256'])
        self.assertEqual(second['artwork_ids'], ['held-a'] * 5)
        self.assertEqual(second['totals']['false_positive'], 200)
        self.assertEqual(second['totals']['false_negative'], 0)
        self.assertEqual(second['truth_coverage'], 1.0)

    def test_distinct_hidden_plates_have_identical_source_bytes(self):
        result = self.report['hidden_plate_ambiguity']
        self.assertTrue(result['identical_source_bytes'])
        self.assertEqual(result['first_source_sha256'], result['second_source_sha256'])
        self.assertNotEqual(result['first_plate_sha256'], result['second_plate_sha256'])
        self.assertEqual(result['distinct_hidden_plate_pixels'], 20)
        self.assertFalse(result['hidden_plate_identifiable_from_these_sources'])

    def test_export_carries_old_background_with_binary_alpha(self):
        result = self.report['alpha_export']
        self.assertEqual(result['true_alpha'], .5)
        self.assertEqual(result['stored_alpha_codes'], [65535])
        self.assertTrue(result['stored_rgb_equals_observed_composite'])
        self.assertEqual(result['changed_background_max_error_codes'], 30.0)

    def test_real_judge_skips_partially_visible_placement(self):
        result = self.report['offscreen_judge']
        self.assertEqual(result['expected_visible_pixels'], 42)
        self.assertEqual(result['judge_reported_painted_fraction'], 0)
        self.assertTrue(result['partially_visible_placement_skipped'])
        self.assertEqual(result['edge_error_exclusion_pixels'], 40)

    def test_explicit_limited_scope_and_unchanged_producer_bindings(self):
        self.assertEqual(self.report['producer_bindings'], controls.producer_bindings())
        self.assertEqual(len(self.report['producer_bindings']), 3)
        self.assertTrue(self.report['producer_files_rehashed_after'])
        self.assertFalse(self.report['full_pipeline_run'])
        self.assertFalse(self.report['passing_renderer_claim'])
        self.assertFalse(self.report['artifact_free_claim'])

    def test_cli_receipt_fresh_directory_and_thread_restoration(self):
        threads = cv2.getNumThreads()
        with TemporaryDirectory() as name:
            output = Path(name) / 'result'
            item = controls.run(output)
            self.assertEqual(item['sha256'], controls._sha(item['path']))
            report = json.loads(Path(item['path']).read_text())
            self.assertEqual(report['status'], 'complete_isolated_falsification_controls')
            with self.assertRaisesRegex(ValueError, 'Fresh'):
                controls.run(output)
        self.assertEqual(cv2.getNumThreads(), threads)

    def test_late_changed_producer_refuses_completion(self):
        report = dict(self.report)
        with TemporaryDirectory() as name:
            output = Path(name) / 'result'
            with patch.object(controls, 'run_controls', return_value=report), \
                    patch.object(controls, 'producer_bindings', return_value={'changed': '0' * 64}):
                with self.assertRaisesRegex(ValueError, 'Late producer change'):
                    controls.run(output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
