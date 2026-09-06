"""Source experiments must not collide through a name-only frame cache."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
import sys
import unittest
from unittest.mock import Mock

import numpy as np

from cadence.io import save16
from tools.layered import finish_encoders, load_frames, lossless_encoder, output16
from probes.verify_native_export import verify_export


class NativeInputTests(unittest.TestCase):
    def test_native_odd_dimensions_are_not_resized(self):
        image = np.random.default_rng(59).integers(0, 65536, (33, 49, 3), dtype=np.uint16)
        with TemporaryDirectory() as directory:
            save16(str(Path(directory) / 'f00000.png'), image)
            manifest = []
            frames, scale = load_frames(directory, manifest=manifest)
            self.assertEqual(frames.shape, (1, 33, 49, 3))
            self.assertEqual(scale, (1, 1))
            np.testing.assert_array_equal(output16(frames[0]), image)
            self.assertEqual(manifest[0]['shape'], [33, 49, 3])

    def test_broken_encoder_close_still_reaps_all_children(self):
        processes = [Mock(), Mock()]
        processes[0].stdin.close.side_effect = BrokenPipeError('closed encoder')
        for process in processes:
            process.wait.return_value = 0
        with self.assertRaisesRegex(RuntimeError, 'closed encoder'):
            finish_encoders(processes)
        for process in processes:
            process.stdin.close.assert_called_once()
            process.wait.assert_called_once()

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is required for native export')
    def test_cli_odd_native_export_digest_and_fresh_run_contract(self):
        frames = np.random.default_rng(82).integers(0, 65536, (3, 33, 49, 3), dtype=np.uint16)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, out = root / 'source', root / 'run'
            for i, frame in enumerate(frames):
                save16(str(source / ('f%05d.png' % i)), frame)
            motion = root / 'motion.json'
            motion.write_text(json.dumps(dict(positions=[[0, 0]] * 3)))
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'tools/layered.py'),
                       str(source), str(out), '--lossless', '--source-fps', '60', '--fps', '60',
                       '--motion', str(motion), '--no-screen']
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            result = verify_export(out)
            self.assertTrue(result['checks']['rendered_pixels_exact'])
            self.assertEqual(result['unverified'], [])
            report = json.loads((out / 'report.json').read_text())
            self.assertEqual(report['size'], [49, 33])
            self.assertEqual(report['exports']['preview_size'], [50, 34])
            self.assertEqual(len(report['source_manifest']), 3)
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn('output directory must be empty', second.stderr)
            save16(str(source / 'f00001.png'), np.zeros_like(frames[1]))
            with self.assertRaisesRegex(ValueError, 'source pixels changed'):
                verify_export(out)
            (out / 'run-status.json').write_text(json.dumps(dict(status='failed')))
            with self.assertRaisesRegex(ValueError, 'incomplete or failed'):
                verify_export(out)
            for i in range(7):
                save16(str(source / ('f%05d.png' % i)), frames[i % 3])
            motion.write_text(json.dumps(dict(positions=[[0, 0]] * 7)))
            rational_out = root / 'rational-run'
            rational = command.copy()
            rational[3] = str(rational_out)
            rational[rational.index('--source-fps') + 1] = '7'
            rational[rational.index('--fps') + 1] = '29'
            process = subprocess.run(rational, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            rational_report = verify_export(rational_out)
            self.assertEqual(rational_report['decoded_frames'], 29)

    def test_float_analysis_preserves_all_16_bit_source_values(self):
        values = np.arange(65536, dtype=np.uint16)
        np.testing.assert_array_equal(output16(values.astype(np.float32) / 257), values)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg is required for lossless export')
    def test_lossless_export_round_trip_is_bit_identical(self):
        frames = np.random.default_rng(828).integers(0, 65536, (3, 32, 48, 3), dtype=np.uint16)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'lossless.mkv'
            process = lossless_encoder(path, (48, 32), '60')
            process.communicate(frames.astype('<u2').tobytes())
            self.assertEqual(process.returncode, 0)
            decoded = subprocess.run([
                'ffmpeg', '-v', 'error', '-i', str(path), '-f', 'rawvideo',
                '-pix_fmt', 'bgr48le', '-',
            ], check=True, capture_output=True).stdout
            restored = np.frombuffer(decoded, dtype='<u2').reshape(frames.shape)
            np.testing.assert_array_equal(restored, frames)
            source = Path(directory) / 'source'
            for i, image in enumerate(frames):
                save16(str(source / ('f%05d.png' % i)), image)
            (Path(directory) / 'report.json').write_text(json.dumps(dict(
                input=str(source), output_frames=3, input_fps='60', output_fps='60', size=[48, 32],
                exports=dict(lossless='16-bit RGB FFV1'))))
            report = verify_export(directory, (0, 1, 2))
            self.assertTrue(all(report['checks'].values()))
            self.assertEqual(report['changed_adjacent_pairs'], 2)
            self.assertEqual(report['first_source_max_lsb'], 0)
            self.assertEqual(len(report['source_anchors']), 3)
            bad = lossless_encoder(path, (48, 32), '60')
            bad.communicate(np.repeat(frames[:1], 3, axis=0).astype('<u2').tobytes())
            self.assertEqual(bad.returncode, 0)
            with self.assertRaisesRegex(RuntimeError, 'integrity check failed'):
                verify_export(directory, (0, 1, 2))

    def test_same_named_shots_and_replaced_files_load_current_pixels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / arm / 'frames' for arm in ('a', 'b')]
            for path, value in zip(paths, (1234, 45678)):
                save16(str(path / 'f00000.png'), np.full((16, 24, 3), value, np.uint16))
            a, _ = load_frames(paths[0])
            b, _ = load_frames(paths[1])
            self.assertAlmostEqual(float(a[0, 0, 0, 0]), 1234 / 257, places=5)
            self.assertAlmostEqual(float(b[0, 0, 0, 0]), 45678 / 257, places=5)
            save16(str(paths[0] / 'f00000.png'), np.full((16, 24, 3), 32768, np.uint16))
            replaced, _ = load_frames(paths[0])
            self.assertAlmostEqual(float(replaced[0, 0, 0, 0]), 32768 / 257, places=5)


if __name__ == '__main__':
    unittest.main()
