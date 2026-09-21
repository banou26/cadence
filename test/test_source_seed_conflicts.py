import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import source_silhouette
from source_seed_conflicts import conflict_seeds, refine_conflicts, run
from compare_layers import digest


class SourceSeedConflictsTests(unittest.TestCase):
    def fixture(self, contaminated=False):
        frame = np.full((64, 80, 3), (25 * 257, 70 * 257, 30 * 257), np.uint16)
        frame[20:44, 24:48] = (180 * 257, 50 * 257, 220 * 257)
        alpha = np.zeros((32, 40), bool)
        alpha[6:26, 8:28] = True
        if contaminated:
            alpha[2:10, 2:8] = True
        regions = np.ones(frame.shape[:2], np.int32)
        regions[20:44, 24:48] = 2
        return frame, alpha, (16, 16), regions

    def flat_patch(self, regions):
        return patch('source_silhouette.reconstruct.flat_regions',
                     return_value=(3, regions, regions == 0))

    def test_prior_foreground_is_demoted_to_unknown_never_hard_background(self):
        frame, alpha, origin, regions = self.fixture(contaminated=True)
        with self.flat_patch(regions), patch('source_silhouette.cv2.grabCut'):
            anchored = source_silhouette.refine(frame, alpha, origin, padding=8, source_anchors=True)
            before = anchored.seeds.copy()
            seeds, report = conflict_seeds(frame, anchored)
        left, top = anchored.origin
        crop = regions[top:top + seeds.shape[0], left:left + seeds.shape[1]]
        conflict_prior = (crop == 1) & anchored.current
        self.assertTrue(np.all(seeds[conflict_prior] == cv2.GC_PR_FGD))
        self.assertFalse(np.any(conflict_prior & (seeds == cv2.GC_BGD)))
        self.assertGreater(report['withdrawn_hard_foreground_pixels'], 0)
        self.assertGreaterEqual(report['remaining_hard_foreground_pixels'], 16)
        np.testing.assert_array_equal(anchored.seeds, before)

    def test_new_background_anchors_belong_only_to_same_region_outside_prior_alpha(self):
        frame, alpha, origin, regions = self.fixture(contaminated=True)
        alpha[12:15, 16:19] = False
        with self.flat_patch(regions), patch('source_silhouette.cv2.grabCut'):
            anchored = source_silhouette.refine(frame, alpha, origin, padding=8, source_anchors=True)
            seeds, report = conflict_seeds(frame, anchored)
        left, top = anchored.origin
        crop = regions[top:top + seeds.shape[0], left:left + seeds.shape[1]]
        new_background = (seeds == cv2.GC_BGD) & (anchored.seeds != cv2.GC_BGD)
        self.assertTrue(np.all(crop[new_background] == 1))
        self.assertFalse(np.any(new_background & anchored.current))
        self.assertTrue(np.all(seeds[(crop == 2) & ~anchored.current] == cv2.GC_PR_BGD))
        self.assertEqual(report['prior_alpha_forced_background_pixels'], 0)
        self.assertEqual(report['other_regions_seed_changes'], 0)

    def test_zero_conflicts_return_identical_anchored_segmentation_without_second_grabcut(self):
        frame, alpha, origin, regions = self.fixture()
        with self.flat_patch(regions), patch('source_silhouette.cv2.grabCut') as grabcut:
            result = refine_conflicts(frame, alpha, origin, padding=8)
        self.assertEqual(grabcut.call_count, 1)
        self.assertFalse(result.report['source_seed_conflicts']['rerun'])
        self.assertEqual(result.report['source_seed_conflicts']['changed_from_anchored_pixels'], 0)
        expected = (result.seeds == cv2.GC_FGD) | (result.seeds == cv2.GC_PR_FGD)
        np.testing.assert_array_equal(result.refined, expected)

    def test_conflict_rerun_uses_same_analysis_and_preserves_original16_rgb(self):
        frame, alpha, origin, regions = self.fixture(contaminated=True)
        old_frame, old_alpha = frame.copy(), alpha.copy()
        calls = []
        def capture(image, labels, rect, bg, fg, iterations, mode):
            calls.append((image.copy(), iterations, mode))
        with self.flat_patch(regions), patch('source_silhouette.cv2.grabCut', side_effect=capture):
            result = refine_conflicts(frame, alpha, origin, padding=8, iterations=3, grain_sigma=.6)
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[0][0], calls[1][0])
        self.assertEqual(calls[0][1:], calls[1][1:])
        self.assertTrue(result.report['source_seed_conflicts']['rerun'])
        np.testing.assert_array_equal(frame, old_frame)
        np.testing.assert_array_equal(alpha, old_alpha)
        left, top = result.origin
        np.testing.assert_array_equal(result.rgb, frame[top:top + result.rgb.shape[0],
                                                       left:left + result.rgb.shape[1]])

    def test_withdrawing_all_core_refuses_instead_of_inventing_foreground(self):
        frame, alpha, origin, regions = self.fixture()
        regions[:] = 1
        with self.flat_patch(regions), patch('source_silhouette.cv2.grabCut') as grabcut:
            with self.assertRaisesRegex(ValueError, 'remaining hard foreground'):
                refine_conflicts(frame, alpha, origin, padding=8)
        self.assertEqual(grabcut.call_count, 1)

    def test_initial_thin_foreground_refuses_explicitly(self):
        frame, alpha, origin, _ = self.fixture()
        alpha[:] = False
        alpha[12, 8:28] = True
        with self.assertRaisesRegex(ValueError, 'eroded foreground core'):
            refine_conflicts(frame, alpha, origin, padding=8)

    def test_rerun_failure_restores_threads(self):
        frame, alpha, origin, regions = self.fixture(contaminated=True)
        threads = cv2.getNumThreads()
        with self.flat_patch(regions), patch('source_silhouette.cv2.grabCut',
                                            side_effect=[None, RuntimeError('failure')]):
            with self.assertRaisesRegex(RuntimeError, 'failure'):
                refine_conflicts(frame, alpha, origin, padding=8)
        self.assertEqual(cv2.getNumThreads(), threads)

    def test_real_conflict_control_removes_background_block_but_preserves_character(self):
        frame, alpha, origin, regions = self.fixture(contaminated=True)
        with self.flat_patch(regions):
            result = refine_conflicts(frame, alpha, origin, padding=8, grain_sigma=0)
        expected = np.zeros(result.current.shape, bool)
        left, top = result.origin
        expected[20-top:44-top, 24-left:48-left] = True
        np.testing.assert_array_equal(result.refined, expected)
        self.assertGreater(result.report['source_seed_conflicts']['removed_from_anchored_pixels'], 0)

    def test_report_defaults_to_fixed_diagnostics_subdirectory_without_moving_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'diagnostics').mkdir()
            manifest = root / 'guarded-layers.json'
            manifest.write_text(json.dumps({'shot': 'shot'}))
            receipt = root / 'guarded-report.json'
            receipt.write_text(json.dumps({'status': 'complete_source_state_refinement',
                                           'output_bindings': {str(manifest): digest(manifest)}}))
            original_bytes = (manifest.read_bytes(), receipt.read_bytes())
            with patch('source_seed_conflicts.source_silhouette.CASES', ()):
                report = run(root / 'shot', layers=root)
            self.assertTrue((root / 'diagnostics/source-conflicts-report.json').is_file())
            self.assertFalse((root / 'source-conflicts-report.json').exists())
            self.assertEqual(report['output_directory'], str(root / 'diagnostics'))
            self.assertEqual((manifest.read_bytes(), receipt.read_bytes()), original_bytes)

    def test_missing_diagnostics_directory_is_not_created_implicitly(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, 'reuse the existing'):
                run(root / 'shot', layers=root)
            self.assertFalse((root / 'diagnostics').exists())


if __name__ == '__main__':
    unittest.main()
