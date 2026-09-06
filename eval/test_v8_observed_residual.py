"""Real reduced fitted artifacts; oracle evaluation must follow pixel freezing."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_covariance_recovery import run_case as prepare_fit
from probes.probe_v8_observed_residual import (actual_residual, add_residual,
    candidate_frames, load_frozen_fit, run_case, _evaluate_frozen)


class ObservedResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name) / 'frozen-fit'
        cls.case = make_hd_entry_case(screen_shape=(216, 384), noise_sigma=1.7)
        with redirect_stdout(io.StringIO()):
            prepare_fit(cls.case, cls.directory)
        cls.drawings, cls.fit_report, cls.binding = load_frozen_fit(cls.directory)
        cls.expected = {row['source_id']: row['sha256'] for row in cls.fit_report['source_manifest']}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_double_precision_residual_recovers_source_without_changing_inputs(self):
        rng = np.random.default_rng(195)
        source = rng.uniform(0, 255, (7, 9, 3)).astype(np.float32)
        fitted = rng.uniform(0, 255, source.shape).astype(np.float32)
        originals = source.copy(), fitted.copy()
        residual = actual_residual(source, fitted)
        restored, clipped = add_residual(fitted, residual)
        np.testing.assert_array_equal(restored, source)
        np.testing.assert_array_equal(source, originals[0])
        np.testing.assert_array_equal(fitted, originals[1])
        self.assertEqual(residual.dtype, np.float64)
        self.assertEqual(clipped, 0)

    def test_clipping_and_dtype_validation(self):
        image = np.full((2, 3, 3), 250., np.float32)
        restored, clipped = add_residual(image, np.full(image.shape, 10., np.float64))
        self.assertEqual(clipped, 6)
        self.assertTrue((restored == 255).all())
        with self.assertRaises(ValueError):
            actual_residual(image.astype(np.float64), image)
        with self.assertRaises(ValueError):
            add_residual(image, np.zeros_like(image))

    def test_frozen_arrays_and_reports_are_preserved(self):
        for identity, drawing in self.drawings.items():
            path = self.directory / self.fit_report['fitted_files'][identity]['path']
            with np.load(path) as original:
                for name in original.files:
                    np.testing.assert_array_equal(getattr(drawing, name), original[name])
                    with self.assertRaises(ValueError):
                        getattr(drawing, name).setflags(write=True)
            self.assertTrue(drawing.outside_known)
        self.assertFalse(self.binding['original_conditional_recovery_accepted'])

    def test_tampered_fit_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'changed'
            shutil.copytree(self.directory, target)
            path = target / 'drawing-a.npz'
            path.write_bytes(path.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'hash'):
                load_frozen_fit(target)

    def test_actual_candidate_generator_never_calls_oracle_render(self):
        with mock.patch.object(self.case.truth, 'render', side_effect=AssertionError('oracle render used')):
            frames = candidate_frames(self.case, self.drawings, self.expected)
            for _ in range(16):
                frame = next(frames)
            self.assertEqual(frame['donor'].source_id, 6)
            self.assertEqual(frame['drawing_id'], 'b')
            self.assertTrue(frame['source_anchor']['exact_float_pixels'])
            frames.close()

    def test_changed_source_is_rejected_before_render_oracle(self):
        changed = dict(self.expected, **{})
        changed[0] = 'wrong'
        with self.assertRaisesRegex(RuntimeError, 'source RGB'):
            next(candidate_frames(self.case, self.drawings, changed))

    def test_actual_complete_run_freezes_before_oracle_and_preserves_original_fit_metrics(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            out = Path(temporary) / 'control'
            original_render = self.case.truth.render
            oracle_calls = []

            def checked_render(time):
                frozen = json.loads((out / 'render-frozen.json').read_text())
                self.assertEqual(frozen['status'], 'frozen_before_oracle_evaluation')
                self.assertEqual(len(frozen['frames']), 121)
                oracle_calls.append(time)
                return original_render(time)

            with mock.patch.object(self.case.truth, 'render', side_effect=checked_render):
                report = run_case(self.case, self.drawings, self.fit_report, self.binding, out)
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['output_frames'], 121)
            self.assertEqual(report['source_frames'], 49)
            self.assertTrue(all(row['exact_float_pixels'] for row in report['source_anchors']))
            self.assertFalse(report['matte_refitted'])
            self.assertFalse(report['clean_target_truth_used_for_render'])
            self.assertEqual(len(oracle_calls), 121 + 49)
            self.assertEqual(report['evaluation']['summaries']['fit_vs_clean'], self.fit_report['output_summary'])
            self.assertGreater(report['evaluation']['signal_leakage']['maximum_all_pixels'], 0)
            self.assertEqual(report['exports'], {})

    def test_evaluation_rejects_changed_frozen_candidate_before_oracle(self):
        frozen = dict(frames=[dict(result_sha256='changed', support_sha256='changed')] * 121)
        with mock.patch.object(self.case.truth, 'render', side_effect=AssertionError('oracle too early')):
            with self.assertRaisesRegex(RuntimeError, 'changed after'):
                _evaluate_frozen(self.case, self.drawings, self.expected, frozen)


if __name__ == '__main__':
    unittest.main()
