import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from probes.probe_playback16 import pixel_report


class Playback16Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def encode(self, pixels, pixel_format):
        output = self.directory / (pixel_format + '.nut')
        height, width = pixels.shape[1:3]
        command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo',
                   '-pix_fmt', pixel_format, '-s', f'{width}x{height}', '-r', '60',
                   '-i', '-', '-c:v', 'rawvideo', '-pix_fmt', pixel_format,
                   '-threads', '1', '-f', 'nut', str(output)]
        subprocess.run(command, input=pixels.tobytes(), check=True, capture_output=True)
        return output

    def test_raw_nut_preserves_all_16_bits_and_declared_timestamps(self):
        pixels = np.random.default_rng(13).integers(0, 65536, (3, 9, 17, 3), dtype=np.uint16)
        report = pixel_report(self.encode(pixels, 'bgr48le'), threads=1)
        self.assertEqual(report['pixels_bgr48le_sha256'], hashlib.sha256(pixels.tobytes()).hexdigest())
        self.assertEqual(report['frames'], 3)
        self.assertEqual(report['metadata']['rate'], '60')
        self.assertEqual(report['timestamps']['maximum_grid_error_seconds'], 0)

    def test_prefix_hash_covers_only_requested_frames(self):
        pixels = np.random.default_rng(21).integers(0, 65536, (3, 9, 17, 3), dtype=np.uint16)
        report = pixel_report(self.encode(pixels, 'bgr48le'), limit=2, threads=1)
        self.assertEqual(report['frames'], 2)
        self.assertEqual(report['pixels_bgr48le_sha256'], hashlib.sha256(pixels[:2].tobytes()).hexdigest())

    def test_rgb8_is_not_accepted_as_rgb16(self):
        pixels = np.zeros((2, 9, 17, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'not full RGB16'):
            pixel_report(self.encode(pixels, 'bgr24'), threads=1)


if __name__ == '__main__':
    unittest.main()
