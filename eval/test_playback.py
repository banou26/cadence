"""Playback copies keep cadence and every explicitly quantized RGB8 sample."""
from fractions import Fraction
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.layered import lossless_encoder
from tools.playback import check_timestamps, convert, quantize8


class PlaybackTests(unittest.TestCase):
    def test_quantization_has_half_an_8bit_level_maximum_error(self):
        values = np.arange(65536, dtype=np.uint16)
        actual = quantize8(values)
        expected = np.rint(values.astype(np.float64) / 257).astype(np.uint8)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(int(np.abs(values.astype(int) - actual.astype(int) * 257).max()), 128)

    def test_constant_rate_tolerates_container_tick_rounding_not_stalls(self):
        values = [Fraction(value, 1000) for value in (0, 17, 33, 50, 67)]
        result = check_timestamps(values, Fraction(60), Fraction(1, 1000))
        self.assertLess(result['maximum_grid_error_seconds'], .001)
        for invalid in ([Fraction(0), Fraction(0)], [Fraction(0), Fraction(1)]):
            with self.assertRaises(ValueError):
                check_timestamps(invalid, Fraction(60), Fraction(1, 1000))

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is required')
    def test_rgb_playback_roundtrip_and_repeat_timing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frames = np.random.default_rng(456).integers(0, 65536, (4, 17, 25, 3), dtype=np.uint16)
            frames[-1] = frames[-2]
            archive, output = root / 'archive.mkv', root / 'playback.mp4'
            encoder = lossless_encoder(archive, (25, 17), '60')
            encoder.communicate(frames.astype('<u2').tobytes())
            self.assertEqual(encoder.returncode, 0)
            report = convert(archive, output, threads=1)
            self.assertTrue(report['quantized_pixels_bit_exact'])
            self.assertTrue(report['frame_count_preserved'])
            self.assertEqual(report['repeated_archive_frame_indices'], [3])
            self.assertEqual(report['repeated_quantized_frame_indices'], [3])
            self.assertEqual(report['output_metadata']['width'], 25)
            self.assertEqual(report['output_metadata']['height'], 17)
            with self.assertRaises(ValueError):
                convert(archive, output)


if __name__ == '__main__':
    unittest.main()
