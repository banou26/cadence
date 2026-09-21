"""Small alpha-aware native scoring controls; no extraction/reference rebuild."""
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
    SPEC = importlib.util.spec_from_file_location('native_alpha_score', Path(__file__).with_name('score.py'))
    score = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(score)
finally:
    sys.path.pop(0)
cv2.setNumThreads(1)


class ScoreMathTests(unittest.TestCase):
    def test_opaque_legacy_pixels_match_old_recomposition(self):
        base = np.full((2, 3, 3), 12, np.float32)
        state = np.full((1, 2, 4), 200, np.uint8)
        state[..., 3] = 255
        image, alpha, painted = score.compose_pieces(base, np.ones((2, 3), np.float32), [(state, 1, 0)])
        expected = base.copy()
        expected[0, 1:] = 200
        np.testing.assert_array_equal(image, expected)
        self.assertTrue(np.all(alpha == 1))
        np.testing.assert_array_equal(painted, [[False, True, True], [False, False, False]])

    def test_soft_alpha_and_negative_placement(self):
        state = np.full((1, 2, 4), 100*257, np.uint16)
        state[..., 3] = 32768
        base, known = np.full((1, 2, 3), 10, np.float32), np.ones((1, 2), np.float32)
        image, alpha, painted = score.compose_pieces(base, known, [(state, -1, 0)])
        a = np.float32(32768)/65535
        np.testing.assert_allclose(image[0, 0], 100*a+10*(1-a))
        np.testing.assert_array_equal(image[0, 1], base[0, 1])
        np.testing.assert_array_equal(painted, [[True, False]])
        self.assertTrue(np.all(alpha == 1))

    def test_partial_alpha_over_unknown_is_not_comparable(self):
        state = np.full((1, 2, 4), 20*257, np.uint16)
        state[..., 3] = [32768, 65535]
        image, alpha, painted = score.compose_pieces(
            np.zeros((1, 2, 3), np.float32), np.zeros((1, 2), np.float32), [(state, 0, 0)])
        error, row = score.comparable_errors(image, alpha, np.full_like(image, 20), edge=0)
        self.assertTrue(np.isnan(error[0, 0]))
        self.assertEqual(error[0, 1], 0)
        self.assertEqual((row['total_pixels'], row['comparable_pixels'], row['unknown_pixels']), (2, 1, 1))
        self.assertEqual(row['interior_comparable_pixels'], 1)

    def test_all_unknown_is_none_not_perfect_and_black_known_is_not_hole(self):
        image = np.zeros((3, 4, 3), np.float32)
        error, row = score.comparable_errors(image, np.zeros((3, 4), np.float32), image, edge=0)
        self.assertTrue(np.isnan(error).all())
        self.assertIsNone(row['median'])
        self.assertEqual(row['unknown_pixels'], 12)
        self.assertEqual(row['interior_comparable_pixels'], 0)
        self.assertEqual(score.interior_holes(np.ones((3, 4), np.float32)), 0)


class ScoreReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'layers-unit'
        self.output.mkdir()
        self.frames = np.full((2, 84, 86, 3), 35*257, np.uint16)
        self.scene = {'shot': 'unit', 'frames': 2, 'size': [86, 84],
                      'plate': {'file': 'plate.png', 'at': [[0, 0], [0, 0]]}, 'layers': []}
        (self.output / 'layers.json').write_text(json.dumps(self.scene))
        shape = self.frames.shape[1:3]
        self.reference = score.Reference(np.zeros((2, 2)), self.frames[0],
            np.full(shape, 20), np.full(shape, 20), np.full(shape, 20),
            np.packbits(np.zeros((2, *shape), bool), axis=-1))

    def run_score(self):
        with patch.object(sys, 'argv', ['score.py', str(self.output)]), \
                patch.object(score, 'read_shot', return_value=([], self.frames)), \
                patch.object(score, 'reference_for', return_value=self.reference), patch('builtins.print'):
            score.main()
        return json.loads((self.output/'scores.json').read_text())

    def test_opaque_default_metrics_and_all_frame_population(self):
        cv2.imwrite(str(self.output/'plate.png'), np.full((84, 86, 3), 25*257, np.uint16))
        report = self.run_score()
        self.assertEqual(report['recompose_median'], 10)
        self.assertEqual(report['recompose_worst'], 10)
        self.assertEqual(report['over10'], 0)
        self.assertEqual(report['unknown_pixels'], 0)
        self.assertEqual(report['comparable_pixels'], 2*84*86)
        self.assertEqual(report['interior_comparable_pixels'], 2*4*6)
        self.assertEqual([row['frame'] for row in report['comparison_rows']], [0, 1])

    def test_hidden_rgb_is_not_score_and_all_unknown_report_retains_denominator(self):
        outputs = []
        for hidden in (0, 65535):
            plate = np.full((84, 86, 4), hidden, np.uint16)
            plate[..., 3] = 0
            cv2.imwrite(str(self.output/'plate.png'), plate)
            outputs.append(self.run_score())
        self.assertEqual(outputs[0], outputs[1])
        report = outputs[0]
        self.assertEqual(report['unknown_pixels'], 2*84*86)
        self.assertEqual(report['total_pixels'], 2*84*86)
        self.assertEqual(report['frames_without_comparable_interior'], 2)
        self.assertEqual(report['comparable_pixels'], 0)
        for name in ('recompose_median', 'recompose_worst', 'over10', 'over30', 'missed_error'):
            self.assertIsNone(report[name])

    def test_declared_states_only_and_uint8_alpha_stays_soft(self):
        folder = self.output/'layer-1'
        folder.mkdir()
        state = np.full((1, 1, 4), 128, np.uint8)
        cv2.imwrite(str(folder/'state-000.png'), state)
        (folder/'state-999.png').write_bytes(b'stale invalid image')
        pieces, used = score.painted_by(self.output, [dict(layer=1, states=1,
            placements=[dict(frame=0, state=0, x=0, y=0)])])
        self.assertEqual(used, [1])
        self.assertEqual(pieces[0][0][0].dtype, np.uint8)
        _, opacity, _ = score.compose_pieces(np.zeros((1, 1, 3), np.float32),
                                            np.zeros((1, 1), np.float32), pieces[0])
        self.assertAlmostEqual(float(opacity[0, 0]), 128/255)


if __name__ == '__main__':
    unittest.main()
