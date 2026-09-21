from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from source_silhouette import digest, refine, run, source_background_anchors, verify


class SourceSilhouetteTests(unittest.TestCase):
    def fixture(self):
        frame = np.full((64, 80, 3), (25*257, 70*257, 30*257), np.uint16)
        frame[20:44, 24:48] = (180*257, 50*257, 220*257)
        alpha = np.zeros((32, 40), bool)
        alpha[6:26, 8:28] = True
        return frame, alpha, (16, 16)

    def test_original16_rgb_is_unchanged_and_missing_interiors_are_not_hard_background(self):
        frame, alpha, origin = self.fixture()
        alpha[10:13, 12:15] = False
        old_frame, old_alpha = frame.copy(), alpha.copy()
        calls = []
        def capture(image, labels, rect, bg, fg, iterations, mode):
            calls.append((image.copy(), labels.copy()))
        threads = cv2.getNumThreads()
        with patch('source_silhouette.cv2.grabCut', side_effect=capture):
            result = refine(frame, alpha, origin, padding=8)
        np.testing.assert_array_equal(frame, old_frame)
        np.testing.assert_array_equal(alpha, old_alpha)
        x, y = result.origin
        np.testing.assert_array_equal(result.rgb, frame[y:y+result.rgb.shape[0], x:x+result.rgb.shape[1]])
        self.assertEqual(result.rgb.dtype, np.uint16)
        self.assertEqual(calls[0][0].dtype, np.uint8)
        self.assertEqual(result.seeds[10+8, 12+8], cv2.GC_PR_BGD)
        self.assertEqual(sum(result.report[key] for key in ('hard_foreground_pixels',
            'hard_background_pixels', 'probable_foreground_pixels', 'probable_background_pixels')),
            result.seeds.size)
        self.assertEqual(cv2.getNumThreads(), threads)

    def test_thin_detached_stray_never_becomes_hard_foreground(self):
        frame, alpha, origin = self.fixture()
        alpha[1, 1:7] = True
        with patch('source_silhouette.cv2.grabCut'):
            result = refine(frame, alpha, origin, padding=8)
        self.assertTrue(np.all(result.seeds[9, 9:15] == cv2.GC_PR_FGD))
        self.assertGreater(result.report['hard_foreground_pixels'], 16)

    def test_source_edge_with_foreground_is_not_a_hard_background_seed(self):
        frame = np.full((40, 40, 3), 30000, np.uint16)
        alpha = np.ones((16, 16), bool)
        with patch('source_silhouette.cv2.grabCut'):
            result = refine(frame, alpha, (24, 12), padding=8)
        self.assertFalse(np.any(result.seeds[8:24, -1] == cv2.GC_BGD))
        self.assertTrue(np.all(result.seeds[:, 0] == cv2.GC_BGD))

    def test_real_color_segmentation_can_add_missing_art_and_remove_stray(self):
        frame, alpha, origin = self.fixture()
        alpha[1, 1:7] = True
        result = refine(frame, alpha, origin, padding=8, grain_sigma=0)
        expected = np.zeros(result.current.shape, bool)
        ox, oy = result.origin
        expected[20-oy:44-oy, 24-ox:48-ox] = True
        np.testing.assert_array_equal(result.refined, expected)
        self.assertGreater(result.report['added_pixels'], 0)
        self.assertEqual(result.report['removed_pixels'], 6)

    def test_real_segmentation_does_not_fill_a_distinct_background_gap(self):
        frame, alpha, origin = self.fixture()
        frame[28:32, 32:36] = frame[0, 0]
        alpha[12:16, 16:20] = False
        result = refine(frame, alpha, origin, padding=8, grain_sigma=0)
        x, y = result.origin
        self.assertFalse(result.refined[28-y:32-y, 32-x:36-x].any())

    def test_refuses_missing_core_or_missing_background_support(self):
        frame, alpha, origin = self.fixture()
        alpha[:] = False
        alpha[10, 10:20] = True
        with self.assertRaisesRegex(ValueError, 'eroded foreground'):
            refine(frame, alpha, origin)
        with self.assertRaisesRegex(ValueError, 'padding boundary'):
            refine(frame, np.ones(frame.shape[:2], bool), (0, 0))

    def test_failure_restores_threads_and_does_not_modify_source(self):
        frame, alpha, origin = self.fixture()
        before, threads = frame.copy(), cv2.getNumThreads()
        with patch('source_silhouette.cv2.grabCut', side_effect=RuntimeError('failure')):
            with self.assertRaisesRegex(RuntimeError, 'failure'):
                refine(frame, alpha, origin)
        np.testing.assert_array_equal(frame, before)
        self.assertEqual(cv2.getNumThreads(), threads)

    def test_source_anchor_rejects_enclosed_sleeve_and_preserves_foreground_conflict(self):
        frame = np.zeros((50, 50, 3), np.uint16)
        regions = np.ones((50, 50), np.int32)
        regions[20:30, 20:30] = 2
        regions[2:45, 35:45] = 3
        core = np.zeros((30, 30), bool)
        core[15, 27] = True
        with patch('source_silhouette.reconstruct.flat_regions', return_value=(4, regions, regions == 0)):
            anchors, report = source_background_anchors(frame, core, (10, 10), (15, 15), (20, 25))
        self.assertFalse(anchors[10:20, 10:20].any())
        self.assertFalse(anchors[:, 25:].any())
        self.assertTrue(anchors[0, 0])
        self.assertEqual(report['conflicting_regions'], 1)
        self.assertEqual(report['anchored_regions'], 1)
        self.assertFalse(report['ink_propagation'])

    def test_source_anchor_requires_both_exterior_count_and_fraction(self):
        frame = np.zeros((50, 50, 3), np.uint16)
        regions = np.ones((50, 50), np.int32)
        core = np.zeros((50, 50), bool)
        with patch('source_silhouette.reconstruct.flat_regions', return_value=(2, regions, regions == 0)):
            anchors, report = source_background_anchors(frame, core, (0, 0), (0, 0), (45, 48))
        self.assertEqual(2500-45*48, 340)
        self.assertFalse(anchors.any())
        self.assertEqual(report['anchored_regions'], 0)

    def test_source_anchor_no_exterior_support_does_not_invent_background(self):
        frame = np.zeros((40, 40, 3), np.uint16)
        regions = np.zeros((40, 40), np.int32)
        regions[10:30, 10:30] = 1
        with patch('source_silhouette.reconstruct.flat_regions', return_value=(2, regions, regions == 0)):
            anchors, report = source_background_anchors(frame, np.zeros((30, 30), bool),
                (5, 5), (10, 10), (20, 20))
        self.assertFalse(anchors.any())
        self.assertEqual(report['anchored_regions'], 0)

    def test_source_anchors_seed_missing_interior_only_when_supported(self):
        frame, alpha, origin = self.fixture()
        offered = np.zeros((48, 56), bool)
        offered[10, 10] = True
        with patch('source_silhouette.source_background_anchors', return_value=(offered, {'enabled': True})), \
                patch('source_silhouette.cv2.grabCut'):
            result = refine(frame, alpha, origin, padding=8, source_anchors=True)
        self.assertEqual(result.seeds[10, 10], cv2.GC_BGD)
        self.assertEqual(result.seeds[10, 11], cv2.GC_PR_BGD)


class DiagnosticRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.shot, self.layers = root/'clip', root/'layers'
        self.shot.mkdir()
        self.layers.mkdir()
        self.diagnostics = self.layers/'diagnostics'
        self.diagnostics.mkdir()
        frame, alpha, origin = SourceSilhouetteTests().fixture()
        source = self.shot/'f00000.png'
        cv2.imwrite(str(source), frame)
        x, y = origin
        h, w = alpha.shape
        state = self.layers/'guarded-state.png'
        cv2.imwrite(str(state), np.dstack((frame[y:y+h, x:x+w], alpha.astype(np.uint16)*65535)))
        manifest = self.layers/'guarded-layers.json'
        scene = dict(shot='clip', frames=1, size=[frame.shape[1], frame.shape[0]],
            layers=[dict(layer=3, states=1, files=[state.name],
                         placements=[dict(frame=0, state=0, x=x, y=y)])])
        manifest.write_text(json.dumps(scene))
        report = dict(status='complete_source_state_refinement',
            layers=[dict(layer=3, geometry=dict(runs=[dict(home=0, source_origin=[x, y])]))],
            input_bindings={str(source): digest(source)},
            output_bindings={str(manifest): digest(manifest), str(state): digest(state)})
        (self.layers/'guarded-report.json').write_text(json.dumps(report))

    def run_case(self, **kwargs):
        with redirect_stdout(io.StringIO()), patch('source_silhouette.CASES', ((3, 0),)):
            return run(self.shot, self.layers, **kwargs)

    def test_default_outputs_only_existing_diagnostics_and_preserves_flat_results(self):
        old = self.layers/'source-silhouette-layer-3-state-000.png'
        old.write_bytes(b'old flat result stays')
        notes = self.diagnostics/'notes.txt'
        notes.write_text('keep unrelated file')
        original = {str(path): digest(path) for path in self.layers.rglob('*') if path.is_file()}
        first, second = self.run_case(), self.run_case()
        self.assertEqual(first['cases'][0]['refined_pixels'], second['cases'][0]['refined_pixels'])
        self.assertEqual(first['guarded_root'], str(self.layers))
        self.assertEqual(first['output'], str(self.diagnostics))
        self.assertTrue(all(Path(path).parent == self.diagnostics for path in first['output_bindings']))
        self.assertTrue((self.diagnostics/'source-silhouette-report.json').is_file())
        self.assertFalse((self.layers/'source-silhouette-report.json').exists())
        verify(original)

    def test_absent_diagnostics_refused_without_creating_directory(self):
        self.diagnostics.rmdir()
        with self.assertRaisesRegex(ValueError, 'existing diagnostics'):
            self.run_case()
        self.assertFalse(self.diagnostics.exists())

    def test_explicit_flat_root_output_is_refused_before_any_files_change(self):
        before = {str(path): digest(path) for path in self.layers.iterdir() if path.is_file()}
        with self.assertRaisesRegex(ValueError, 'separate from guarded inputs'):
            self.run_case(output=self.layers)
        verify(before)
        self.assertFalse((self.layers/'source-silhouette-report.json').exists())


if __name__ == '__main__':
    unittest.main()
