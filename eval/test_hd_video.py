"""Small-pixel controls for the streaming native-size video export contract."""
from fractions import Fraction
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from probes.hd_video import CheckedVideo, compatible_preview


@unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg is required for export controls')
class HDVideoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_streamed_pixels_and_rational_timestamps_are_exact(self):
        path = self.root / 'exact.mp4'
        rng = np.random.default_rng(804)
        expected = hashlib.sha256()
        with CheckedVideo(path, (32, 48), Fraction(24000, 1001), expected_frames=7) as video:
            for _ in range(7):
                frame = rng.integers(0, 256, (32, 48, 3), np.uint8)
                expected.update(frame.tobytes())
                video.write(frame)
        report = video.report
        self.assertIs(video.finish(), report)
        self.assertEqual(report['frames'], 7)
        self.assertEqual(report['rate'], '24000/1001')
        self.assertTrue(report['decoded_pixels_exact'])
        self.assertEqual(report['decoded_pixel_sha256'], expected.hexdigest())
        self.assertEqual(report['timing']['maximum_grid_error_seconds'], 0.)
        self.assertAlmostEqual(report['timing']['last_seconds'], 6 * 1001 / 24000)
        self.assertIsNotNone(video._process.poll())
        with self.assertRaises(RuntimeError):
            video.write(np.zeros((32, 48, 3), np.uint8))

    def test_noncontiguous_frames_and_reused_buffers_are_hashed_at_write_time(self):
        expected = hashlib.sha256()
        buffer = np.zeros((24, 64, 3), np.uint8)
        with CheckedVideo(self.root / 'views.mp4', (24, 32, 3)) as video:
            for index in range(4):
                buffer[:] = [index * 41, index * 19, 255 - index * 20]
                frame = buffer[:, ::2]
                expected.update(frame.tobytes())
                video.write(frame)
        self.assertEqual(video.report['decoded_pixel_sha256'], expected.hexdigest())

    def test_empty_video_is_rejected_without_spawning(self):
        path = self.root / 'empty.mp4'
        video = CheckedVideo(path, (24, 32))
        with self.assertRaises(ValueError):
            with video:
                pass
        self.assertFalse(path.exists())
        self.assertIsNone(video._process)
        self.assertIsNone(video.report)

    def test_exception_reaps_the_encoder_and_preserves_original_exception(self):
        video = CheckedVideo(self.root / 'aborted.mp4', (24, 32))
        with self.assertRaisesRegex(RuntimeError, 'deliberate fixture failure'):
            with video:
                video.write(np.zeros((24, 32, 3), np.uint8))
                raise RuntimeError('deliberate fixture failure')
        self.assertIsNotNone(video._process.poll())
        self.assertIsNone(video.report)
        with self.assertRaises(RuntimeError):
            video.finish()

    def test_malformed_frames_and_count_mismatch_are_not_successful_exports(self):
        for frame in (np.zeros((24, 32, 3), np.float32), np.zeros((25, 32, 3), np.uint8)):
            with self.assertRaises(ValueError):
                with CheckedVideo(self.root / 'wrong.mp4', (24, 32)) as video:
                    video.write(frame)
            self.assertIsNone(video.report)
        with self.assertRaises(ValueError):
            with CheckedVideo(self.root / 'short.mp4', (24, 32), expected_frames=2) as video:
                video.write(np.zeros((24, 32, 3), np.uint8))
        self.assertIsNone(video.report)
        self.assertIsNotNone(video._process.poll())
        with self.assertRaises(ValueError):
            with CheckedVideo(self.root / 'long.mp4', (24, 32), expected_frames=1) as video:
                video.write(np.zeros((24, 32, 3), np.uint8))
                video.write(np.zeros((24, 32, 3), np.uint8))
        self.assertIsNone(video.report)
        self.assertIsNotNone(video._process.poll())

    def test_existing_outputs_are_never_overwritten(self):
        path = self.root / 'existing.mp4'
        path.write_bytes(b'existing user file')
        with self.assertRaises(FileExistsError):
            CheckedVideo(path, (24, 32))
        with self.assertRaises(FileExistsError):
            compatible_preview(path, path)
        self.assertEqual(path.read_bytes(), b'existing user file')

    def test_late_created_output_is_preserved(self):
        path = self.root / 'race.mp4'
        video = CheckedVideo(path, (24, 32))
        path.write_bytes(b'created after constructor')
        with self.assertRaises(FileExistsError):
            video.write(np.zeros((24, 32, 3), np.uint8))
        self.assertEqual(path.read_bytes(), b'created after constructor')

    def test_invalid_write_outside_context_also_reaps_active_process(self):
        video = CheckedVideo(self.root / 'outside.mp4', (24, 32))
        video.write(np.zeros((24, 32, 3), np.uint8))
        with self.assertRaises(ValueError):
            video.write(np.zeros((24, 32, 3), np.float32))
        self.assertIsNotNone(video._process.poll())
        self.assertIsNone(video.report)

    def test_preview_is_explicitly_lossy_but_preserves_every_timestamp(self):
        source, target = self.root / 'rgb.mp4', self.root / 'preview.mp4'
        rng = np.random.default_rng(933)
        with CheckedVideo(source, (32, 48), expected_frames=5) as video:
            for _ in range(5):
                video.write(rng.integers(0, 256, (32, 48, 3), np.uint8))
        original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        report = compatible_preview(source, target)
        self.assertEqual(report['frames'], 5)
        self.assertEqual(report['pixel_format'], 'yuv420p')
        self.assertFalse(report['decoded_pixels_exact'])
        self.assertTrue(report['timing_preserved'])
        self.assertNotEqual(report['decoded_pixel_sha256'], video.report['decoded_pixel_sha256'])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_hash)
        with self.assertRaises(FileExistsError):
            compatible_preview(source, target)

    def test_invalid_shape_rate_and_count_are_rejected(self):
        for shape in ((0, 32), (24, 32, 4), (24.5, 32), (True, 32)):
            with self.assertRaises(ValueError):
                CheckedVideo(self.root / 'invalid.mp4', shape)
        for rate in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                CheckedVideo(self.root / 'invalid.mp4', (24, 32), rate)
        for count in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                CheckedVideo(self.root / 'invalid.mp4', (24, 32), expected_frames=count)


if __name__ == '__main__':
    unittest.main()
