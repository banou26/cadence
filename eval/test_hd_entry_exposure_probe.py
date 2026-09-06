"""Exercise the crop-policy report without native-HD video encoding costs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.hd_entry_fixture import make_hd_entry_case
from probes import probe_hd_entry_exposure as probe


class FrameSink:
    """Validate frame dimensions/count while leaving codec checks to hd_video."""

    def __init__(self, path, shape, rate, *, expected_frames):
        self.path, self.shape, self.rate = path, shape, rate
        self.expected_frames, self.frames = expected_frames, 0

    def __enter__(self):
        return self

    def write(self, frame):
        if frame.dtype != np.uint8 or frame.shape != (*self.shape, 3):
            raise ValueError('wrong frame shape or dtype')
        self.frames += 1

    def __exit__(self, kind, error, traceback):
        if kind is None:
            if self.frames != self.expected_frames:
                raise ValueError('wrong frame count')
            self.report = dict(frames=self.frames, rate=self.rate, path=str(self.path))


class EntryExposureProbeTests(unittest.TestCase):
    def test_end_to_end_report_is_serializable_and_art_advance_is_not_hidden(self):
        case = make_hd_entry_case(screen_shape=(108, 192))
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'new-output'
            with patch.object(probe, 'make_hd_entry_case', return_value=case), \
                 patch.object(probe, 'CheckedVideo', FrameSink), \
                 patch.object(probe, 'compatible_preview', return_value={'mock_encoder': True}), \
                 patch('builtins.print'):
                report = probe.run(out)
            self.assertEqual(report, json.loads((out / 'report.json').read_text()))
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['policy_summary']['all_frames_accepted'])
            self.assertTrue(report['original_source_summary']['all_frames_accepted'])
            self.assertEqual(report['policy_summary']['unknown_pixels'], 0)
            self.assertEqual(report['policy_summary']['maximum_known_error'], 0)
            self.assertFalse(report['strict_held_art_summary']['all_frames_accepted'])
            self.assertEqual(report['advanced_output_indices'], [14, 29, 44, 59])
            self.assertEqual(len(report['source_manifest']), 25)
            self.assertEqual(report['exports']['result']['frames'], 61)
            self.assertEqual(len(report['decisions']), 61)
            self.assertTrue(all(type(row['expected_following']) is bool for row in report['decisions']))
            for row in report['decisions']:
                self.assertEqual(row['used_following'], row['expected_following'])
            self.assertEqual(len(list((out / 'source-crops').glob('*.npz'))), 25)


if __name__ == '__main__':
    unittest.main()
