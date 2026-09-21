"""Tiny diagnostic export controls; only the codec test encodes a real movie."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval.test_source_decomposition_baseline import tiny_specs, toy_factory
from eval.test_source_decomposition_evaluation import tiny_worker
from probes import run_source_decomposition_baseline as baseline
from probes import render_source_decomposition_review as review


def fake_encoder(path, frames, shape, *, expected_frames=49):
    """Test-only pipeline sink; not media and never an independent codec proof."""
    digest, count = hashlib.sha256(), 0
    for frame in frames:
        if frame.dtype != np.uint8 or frame.shape != shape:
            raise AssertionError('non-RGB8 or wrong shape reached the test encoder')
        digest.update(frame.tobytes())
        count += 1
    path.write_bytes(digest.hexdigest().encode())
    return dict(path=str(path), sha256=baseline.sha(path), frames=count, width=shape[1], height=shape[0],
        fps=24, duration='49/24', codec='h264', pixel_format='yuv420p',
        presentation_clock_verified=True, synthetic_encoder=True, input_rgb8_sha256=digest.hexdigest())


class SourceDecompositionReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.output = self.root/'baseline', self.root/'review'

    def make_baseline(self, modes=None):
        modes = modes or {}
        def worker(directory, producers, pin):
            return tiny_worker(directory, producers, pin, mode=modes.get(directory.name, 'extracted'))
        with redirect_stdout(io.StringIO()):
            self.baseline = baseline.run(self.base, source_factory=toy_factory, worker=worker, spec_factory=tiny_specs)
        self.pin = baseline.sha(self.base/'report.json')

    def run_review(self, encoder=fake_encoder):
        with redirect_stdout(io.StringIO()):
            return review.run(self.base, self.output, expected_sha256=self.pin, preview_width=128,
                encoder=encoder, allow_test_inputs=True)

    def test_all12_49_originals_index_without_truth_or_extractor(self):
        self.make_baseline()
        with patch.object(review.scorer, '_default_factory', side_effect=AssertionError('truth fixture accessed')), \
             patch.object(baseline, '_import_extractor', side_effect=AssertionError('extractor rerun')):
            result = self.run_review()
        self.assertEqual(result['counts'], dict(cases=12, rendered=12, refused=0, failed=0, malformed=0, render_failed=0))
        self.assertTrue(result['diagnostic_only'])
        self.assertTrue(result['all12_movies_rendered'])
        self.assertFalse(result['truth_accessed'])
        self.assertFalse(result['extractor_rerun'])
        self.assertFalse(result['interpolated'])
        self.assertFalse(result['improvement_claim'])
        self.assertTrue(result['testing_injections']['encoder'])
        self.assertTrue(result['testing_injections']['allow_test_inputs'])
        review.verify_files(result['input_bindings'])
        review.verify_files(result['output_bindings'])
        review.verify_producers(self.output, result['producers'])
        for item in result['cases'].values():
            case = review.scorer._read(item['path'])
            self.assertEqual([row['index'] for row in case['frames']], list(range(49)))
            self.assertTrue(all(row['time_denominator'] == 24 for row in case['frames']))
            self.assertEqual(item['movie']['frames'], 49)
            self.assertEqual(item['movie']['fps'], 24)
            self.assertEqual(item['movie']['duration'], '49/24')

    def test_refusals_failures_and_malformed_have_no_fabricated_video(self):
        keys = [spec['key'] for spec in tiny_specs()]
        self.make_baseline({keys[0]: 'refused', keys[1]: 'failed', keys[2]: 'malformed'})
        result = self.run_review()
        self.assertEqual(result['counts'], dict(cases=12, rendered=9, refused=1, failed=1, malformed=1, render_failed=0))
        self.assertFalse(result['all12_movies_rendered'])
        for key in keys[:3]:
            self.assertIsNone(result['cases'][key]['movie'])
            self.assertEqual(list((self.output/'cases'/key).glob('*.mp4')), [])

    def test_labels_rgb_channel_order_quantization_and_native_dimensions(self):
        self.assertEqual(review.LABELS, ('ORIGINAL 24 FPS', 'RECOMPOSED ORIGINALS 24 FPS'))
        self.assertEqual(review.panel_shape((1080, 1920)), (580, 1920, 3))
        source = np.empty((4, 8, 3), np.float32)
        source[:] = [10.4, 20.6, 30.2]
        result = review.comparison_frame(source, source+10., (72, 128, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(result.flags.c_contiguous)
        np.testing.assert_array_equal(result[40:, :64], np.broadcast_to([30, 21, 10], (32, 64, 3)))
        np.testing.assert_array_equal(result[40:, 64:], np.broadcast_to([40, 31, 20], (32, 64, 3)))
        self.assertGreater(np.count_nonzero(result[:40, :64] != 24), 0)
        self.assertGreater(np.count_nonzero(result[:40, 64:] != 24), 0)

    def test_actual_ffmpeg_49frame_codec_clock_and_dimension_verification(self):
        shape = (72, 128, 3)
        source = np.zeros((4, 8, 3), np.float32)
        frames = [review.comparison_frame(source+index, source+index+20, shape) for index in range(49)]
        path = self.root/'actual-preview.mp4'
        result = review.encode_video(path, iter(frames), shape)
        self.assertEqual(result['frames'], 49)
        self.assertEqual(result['fps'], 24)
        self.assertEqual(result['duration'], '49/24')
        self.assertEqual(result['pixel_format'], 'yuv420p')
        self.assertEqual(result['codec'], 'h264')
        self.assertTrue(result['presentation_clock_verified'])
        self.assertFalse(result['decoded_pixels_exact'])
        self.assertFalse(result['interpolated'])
        expected = hashlib.sha256(b''.join(frame.tobytes() for frame in frames)).hexdigest()
        self.assertEqual(result['input_rgb8_sha256'], expected)
        reprobe = review.probe_video(path, shape)
        self.assertEqual(reprobe['sha256'], result['sha256'])
        with self.assertRaises(ValueError):
            review.probe_video(path, shape, expected_frames=48)

    def test_encoder_refuses_float_frames_and_reaps_failed_process(self):
        shape = (8, 8, 3)
        with self.assertRaisesRegex(ValueError, 'uint8 RGB'):
            review.encode_video(self.root/'bad.mp4', iter([np.zeros(shape, np.float32)]), shape)

    def test_incomplete_encoder_is_retained_as_failed_not_a_completed_movie(self):
        self.make_baseline()
        def short_encoder(path, frames, shape, *, expected_frames):
            return fake_encoder(path, [next(frames)], shape, expected_frames=expected_frames)
        result = self.run_review(encoder=short_encoder)
        self.assertEqual(result['counts']['render_failed'], 12)
        self.assertEqual(result['counts']['rendered'], 0)
        self.assertTrue(all(item['movie'] is None for item in result['cases'].values()))

    def test_test_baseline_and_missing_last_case_refused_before_encoder(self):
        self.make_baseline()
        encoder = unittest.mock.Mock(side_effect=AssertionError('encoder reached'))
        with self.assertRaisesRegex(ValueError, 'test-injected'):
            review.run(self.base, self.output, expected_sha256=self.pin, encoder=encoder)
        del self.baseline['cases'][tiny_specs()[-1]['key']]
        baseline.atomic_json(self.base/'report.json', self.baseline)
        self.pin = baseline.sha(self.base/'report.json')
        with self.assertRaises(ValueError):
            self.run_review(encoder=encoder)
        encoder.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_late_original_input_mutation_prevents_completed_index(self):
        self.make_baseline()
        first_key = tiny_specs()[0]['key']
        original = self.base/'cases'/first_key/'input'/first_key/'f00000.png'
        calls = []
        def encoder(path, frames, shape, *, expected_frames):
            result = fake_encoder(path, frames, shape, expected_frames=expected_frames)
            calls.append(path)
            if len(calls) == 12:
                original.write_bytes(original.read_bytes()+b'trailing mutation')
            return result
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.run_review(encoder=encoder)
        self.assertFalse((self.output/'report.json').exists())
        self.assertTrue((self.output/'partial.json').exists())

    def test_late_completed_movie_mutation_prevents_completed_index(self):
        self.make_baseline()
        calls = []
        def encoder(path, frames, shape, *, expected_frames):
            result = fake_encoder(path, frames, shape, expected_frames=expected_frames)
            calls.append(path)
            if len(calls) == 12:
                calls[0].write_bytes(b'changed earlier completed movie')
            return result
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.run_review(encoder=encoder)
        self.assertFalse((self.output/'report.json').exists())

    def test_fresh_output_and_invalid_dimensions_rejected(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            review.run(self.base, self.output, expected_sha256='0'*64)
        for width in (True, 0, 127, 3844):
            with self.subTest(width=width), self.assertRaises(ValueError):
                review.panel_shape((1080, 1920), width)


if __name__ == '__main__':
    unittest.main()
