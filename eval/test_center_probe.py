"""Independent integration checks for opt-in center evidence and saved stages."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.center_evidence import (CenterMotionEvidence, ReciprocalMotionEvidence,
                                     restrict_motion_centers, restrict_reciprocal_centers)
from cadence.motion_evidence import GrainMotionEvidence, compare_grain_motion_pixels
from eval.test_grain_audit import shift
from probes import probe_motion_recovery as probe
from tools.layered import preview


def observed_pair():
    first = np.full((192, 256, 3), 120, np.float32)
    cv2.line(first, (70, 70), (180, 115), (90, 90, 90), 1)
    second = cv2.warpAffine(first, shift(6)[:2], first.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    return first, second


def discovery():
    hypothesis = SimpleNamespace(matrix=shift(6), validated=True, support_indices=[])
    return SimpleNamespace(hypotheses=[hypothesis], source_points=np.empty((0, 2)),
                           target_points=np.empty((0, 2)),
                           to_dict=lambda: {'hypotheses': [{'matrix': shift(6).tolist(), 'validated': True}]})


def inference():
    first, second = observed_pair()
    original = compare_grain_motion_pixels(first, second, [shift(6), shift()],
                                           measured=np.array([True, False]))
    center = restrict_motion_centers(first, second, original)
    reciprocal = restrict_reciprocal_centers(first, second, center)
    return first, second, probe.PairInference(discovery(), reciprocal, [0, None])


class CenterProbeIntegrationTests(unittest.TestCase):
    def test_opt_in_stages_receive_same_copied_rgb_and_fixed_geometry(self):
        first, second = observed_pair()
        before = first.copy(), second.copy()
        calls = []
        discover = discovery()

        def check_inputs(a, b):
            np.testing.assert_array_equal(a, first)
            np.testing.assert_array_equal(b, second)
            self.assertFalse(np.shares_memory(a, first))
            self.assertFalse(np.shares_memory(b, second))

        def discover_call(a, b):
            check_inputs(a, b)
            calls.append('discovery')
            return discover

        def grain_call(a, b, matrices, **kwargs):
            check_inputs(a, b)
            np.testing.assert_array_equal(matrices, [shift(6), shift()])
            np.testing.assert_array_equal(kwargs['measured'], [True, False])
            calls.append('grain')
            return compare_grain_motion_pixels(a, b, matrices, **kwargs)

        def center_call(a, b, evidence):
            check_inputs(a, b)
            calls.append('center')
            return restrict_motion_centers(a, b, evidence)

        def reciprocal_call(a, b, evidence):
            check_inputs(a, b)
            calls.append('reciprocal')
            return restrict_reciprocal_centers(a, b, evidence)

        with patch.object(probe, 'discover_pair_motions', side_effect=discover_call), \
                patch.object(probe, 'compare_grain_motion_pixels', side_effect=grain_call), \
                patch.object(probe, 'restrict_motion_centers', side_effect=center_call), \
                patch.object(probe, 'restrict_reciprocal_centers', side_effect=reciprocal_call):
            result = probe.infer_pair(first, second, noise_model='correlated-reciprocal')
        self.assertEqual(calls, ['discovery', 'grain', 'center', 'reciprocal'])
        self.assertIs(result.discovery, discover)
        self.assertEqual(result.candidate_indices, [0, None])
        np.testing.assert_array_equal(first, before[0])
        np.testing.assert_array_equal(second, before[1])

    def test_default_iid_does_not_dispatch_any_experimental_stage(self):
        first, second = observed_pair()
        with patch.object(probe, 'discover_pair_motions', return_value=discovery()), \
                patch.object(probe, 'compare_grain_motion_pixels', side_effect=AssertionError('unexpected grain')), \
                patch.object(probe, 'restrict_motion_centers', side_effect=AssertionError('unexpected center')), \
                patch.object(probe, 'restrict_reciprocal_centers', side_effect=AssertionError('unexpected reciprocal')):
            result = probe.infer_pair(first, second)
        self.assertNotIsInstance(result.evidence, GrainMotionEvidence)
        self.assertEqual(list(probe.evidence_stages(result)), ['iid'])

    def test_stage_label_maps_and_saved_archive_are_exact(self):
        first, second, result = inference()
        stages = probe.evidence_stages(result)
        self.assertEqual(list(stages), ['patch', 'center', 'reciprocal'])
        np.testing.assert_array_equal(stages['patch'].evidence.labels, result.evidence.patch_labels)
        np.testing.assert_array_equal(stages['center'].evidence.labels, result.evidence.center_labels)
        self.assertIs(stages['reciprocal'], result)
        for stage in stages.values():
            self.assertIs(stage.discovery, result.discovery)
            np.testing.assert_array_equal(stage.evidence.matrices, result.evidence.matrices)
            self.assertFalse(stage.evidence.labels.flags.writeable)
        baseline = probe.iid_comparison(first, second, result)
        with TemporaryDirectory() as temp:
            out = Path(temp) / 'pair'
            row = probe._save_pair(out, first, second, result, 'Small control', baseline)
            with np.load(out / 'evidence.npz') as saved:
                for key in ('labels', 'patch_labels', 'center_labels', 'center_z', 'center_valid',
                            'center_compatible', 'reciprocal_counts', 'reciprocal_known'):
                    np.testing.assert_array_equal(saved[key], getattr(result.evidence, key))
                np.testing.assert_array_equal(saved['candidate_matrices'], result.evidence.matrices)
                np.testing.assert_array_equal(saved['iid_labels'], baseline.evidence.labels)
            for name, digest in row['artifacts'].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            self.assertEqual(row['source_pixels_sha256'], hashlib.sha256(first.tobytes()).hexdigest())
            self.assertEqual(row['target_pixels_sha256'], hashlib.sha256(second.tobytes()).hexdigest())
            self.assertEqual(row['evidence']['noise_model'], 'correlated bands with reciprocal center veto')
            panel = cv2.imread(str(out / 'boundary-comparison.png'))
            np.testing.assert_array_equal(panel[64:64 + second.shape[0], :second.shape[1]], preview(second))

    def test_reconstructed_stage_types_and_summaries_match_their_labels(self):
        _, _, result = inference()
        stages = probe.evidence_stages(result)
        self.assertIs(type(stages['patch'].evidence), GrainMotionEvidence)
        self.assertIs(type(stages['center'].evidence), CenterMotionEvidence)
        self.assertIs(type(stages['reciprocal'].evidence), ReciprocalMotionEvidence)
        self.assertEqual(stages['patch'].evidence.summary()['noise_model'], 'correlated source-selected bands')
        self.assertEqual(stages['center'].evidence.summary()['noise_model'], 'correlated bands with center-sample veto')

    def test_boundary_panel_captions_fit_small_tiles_without_rgb_occlusion(self):
        _, second, result = inference()
        rendered = []
        real_put_text = cv2.putText

        def capture(image, text, origin, face, scale, color, thickness, line):
            (width, height), baseline = cv2.getTextSize(text, face, scale, thickness)
            self.assertGreaterEqual(origin[0], 0)
            self.assertLessEqual(origin[0] + width, image.shape[1])
            self.assertGreaterEqual(origin[1] - height, 0)
            self.assertLess(origin[1] + baseline, 32)
            rendered.append(text)
            return real_put_text(image, text, origin, face, scale, color, thickness, line)

        with patch.object(probe.cv2, 'putText', side_effect=capture):
            panel = probe.boundary_comparison_panel(second, result, 'Long source-only control name, pair 123')
        self.assertEqual(len(rendered), 5)
        np.testing.assert_array_equal(panel[64:256, :256], preview(second))

    def test_main_uses_oracle_opacity_only_after_input_inference_is_saved(self):
        from eval.boundary_metrics import evaluate_boundary_pair

        first, second = observed_pair()
        mask = np.ones(first.shape[:2], bool)
        truth_pair = SimpleNamespace(source_time=0., target_time=1., transforms={'ink': shift(6)},
            feature_masks={'ink': mask}, target_masks={'ink': mask}, visible_masks={'ink': mask},
            target_visible_masks={'ink': mask}, drawing_same={'ink': True})
        state = {'saved': False}
        opacity_calls, metric_calls = [], []

        class Oracle:
            def _composite(self, time):
                self_test.assertTrue(state['saved'])
                opacity_calls.append(time)
                weights = np.ones(first.shape[:2], np.float32)
                weights[80, 80] = .25
                return first, {'ink': weights}

        oracle = Oracle()
        truth = SimpleNamespace(pair=lambda *args: truth_pair, _base=oracle, _offset=.25,
                                unique_fractional_truth=True)
        self_test = self

        class Case:
            name = 'center_probe_control'
            ambiguity_group = None
            observations = SimpleNamespace(frames=(first, second),
                pair=lambda *args: SimpleNamespace(source=first, target=second))

            @property
            def truth(self):
                self_test.assertTrue(state['saved'])
                return truth

        original_save = probe._save_pair

        def save(*args, **kwargs):
            row = original_save(*args, **kwargs)
            state['saved'] = True
            return row

        def metrics(stage, actual_truth, **opacity):
            self.assertIs(actual_truth, truth_pair)
            self.assertTrue(state['saved'])
            self.assertFalse(opacity['target_opaque']['ink'][80, 80])
            self.assertTrue(actual_truth.target_visible_masks['ink'][80, 80])
            metric_calls.append(stage.evidence.labels.copy())
            return evaluate_boundary_pair(stage, actual_truth, **opacity)

        with TemporaryDirectory() as temp:
            out = Path(temp) / 'run'
            args = ['probe', '--out', str(out), '--synthetic', '--noise-model',
                    'correlated-reciprocal', '--compare-iid']
            with patch('sys.argv', args), patch.object(probe, 'discover_pair_motions', return_value=discovery()), \
                    patch.object(probe, '_save_pair', side_effect=save), \
                    patch('eval.recovery_fixture.make_recovery_suite', return_value=[Case()]), \
                    patch('eval.boundary_metrics.evaluate_boundary_pair', side_effect=metrics), \
                    redirect_stdout(io.StringIO()):
                probe.main()
            report = json.loads((out / 'report.json').read_text())
            row = report['synthetic']['center_probe_control']['pairs'][0]
            self.assertEqual(report['status'], 'complete')
            self.assertFalse(report['automatic_interpolation_target_met'])
            self.assertEqual(list(row['stage_evaluation']), ['patch', 'center', 'reciprocal', 'iid'])
            self.assertEqual(len(metric_calls), 4)
            self.assertEqual(opacity_calls, [.25, 1.25])
            self.assertEqual(row['boundary_evaluation']['patch']['layers']['ink']['scopes']['mixed']['eligible_pixels'], 1)


if __name__ == '__main__':
    unittest.main()
