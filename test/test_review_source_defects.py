import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from compare_layers import digest
from review_source_defects import defects, run, select_cases


class SourceDefectReviewTests(unittest.TestCase):
    def test_unknown_regions_are_not_black_error_evidence(self):
        original = np.full((8, 10, 3), 200., np.float32)
        color = np.zeros_like(original)
        self.assertEqual(defects(original, color, np.zeros((8, 10), np.float32)), [])

    def test_threshold_noise_and_small_fragments_are_omitted(self):
        original = np.zeros((10, 12, 3), np.float32)
        color = np.full_like(original, 2.)
        color[4:6, 5:7] = 70.
        self.assertEqual(defects(original, color, np.ones((10, 12), np.float32)), [])

    def test_native_components_and_peak_are_measured_without_blurring(self):
        original = np.zeros((10, 12, 3), np.float32)
        color = np.zeros_like(original)
        color[2:5, 4:8, 1] = 50.
        color[3, 5, 2] = 90.
        row, = defects(original, color, np.ones((10, 12), np.float32))
        self.assertEqual(row['pixels'], 12)
        self.assertEqual(row['bounds'], [4, 2, 8, 5])
        self.assertEqual(row['peak'], [5, 3])
        self.assertEqual(row['excess'], 280.)

    def test_partial_opacity_is_unknown(self):
        original = np.zeros((10, 12, 3), np.float32)
        color = np.full_like(original, 100.)
        opacity = np.full((10, 12), .99, np.float32)
        self.assertEqual(defects(original, color, opacity), [])

    def test_unsigned_display_codes_cannot_wrap_differences(self):
        original = np.full((4, 4, 3), 20, np.uint8)
        color = np.full_like(original, 100)
        row, = defects(original, color, np.ones((4, 4), np.float32))
        self.assertEqual(row['max_error'], 80.)

    def test_selection_keeps_disjoint_same_frame_cases(self):
        rows = [dict(frame=f, excess=score, bounds=box) for f, score, box in
                [(0, 10, [0, 0, 10, 10]), (1, 9, [1, 0, 11, 10]),
                 (0, 8, [100, 100, 110, 110]), (20, 7, [0, 0, 10, 10])]]
        self.assertEqual([row['excess'] for row in select_cases(rows)], [10, 8, 7])

    def test_nonfinite_pixels_and_bad_options_are_refused(self):
        image = np.zeros((4, 4, 3), np.float32)
        alpha = np.ones((4, 4), np.float32)
        with self.assertRaises(ValueError):
            defects(image, image, alpha, minimum=0)
        image[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            defects(image, image, alpha)

    def test_full_judge_preserves_source_and_unrelated_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot, source, output = root/'shot', root/'aligned', root/'diagnostics'
            for directory in (shot, source, output):
                directory.mkdir()
            frame = np.zeros((64, 96, 3), np.uint16)
            for index in range(2):
                cv2.imwrite(str(shot/f'f{index:05d}.png'), frame)
            plate = np.zeros((64, 96, 4), np.uint16)
            plate[..., 3] = 65535
            plate[20:25, 30:35, :3] = 80*257
            cv2.imwrite(str(source/'plate.png'), plate)
            scene = dict(shot='shot', frames=2, size=[96, 64], layers=[],
                         plate=dict(file='plate.png', at=[[0, 0], [0, 0]]))
            (source/'layers.json').write_text(json.dumps(scene))
            keep = output/'keep.txt'
            keep.write_text('unrelated')
            sources = {str(path): digest(path) for directory in (source, shot) for path in directory.iterdir()}
            report = run(shot, source, output)
            self.assertEqual(report['frames'], 2)
            self.assertEqual(report['components'], 2)
            self.assertEqual(report['selected'][0]['bounds'], [30, 20, 35, 25])
            self.assertFalse(report['scope']['inference'])
            self.assertFalse(report['scope']['layer_changes'])
            self.assertTrue(all(digest(path) == value for path, value in sources.items()))
            self.assertEqual(keep.read_text(), 'unrelated')
            self.assertEqual({path.name for path in output.iterdir()},
                             {'keep.txt', 'source-defects.png', 'source-defects.json'})


if __name__ == '__main__':
    unittest.main()
