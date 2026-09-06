"""Integration boundaries and artifact controls, independent of recovery fixtures."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.motion_evidence import compare_grain_motion_pixels, compare_motion_pixels
from probes.probe_motion_recovery import (PALETTE, PairInference, _save_pair, diagnostic_panel,
                                          evaluate_pair, iid_comparison, infer_pair, summary_markdown)
from tools.layered import preview


def shift(x=0):
    return np.array([[1, 0, x], [0, 1, 0], [0, 0, 1]], np.float64)


def observations():
    rng = np.random.default_rng(812)
    noise = cv2.GaussianBlur(rng.normal(size=(192, 256)).astype(np.float32), (0, 0), 1.2)
    noise /= noise.std()
    first = np.full((192, 256, 3), 120, np.float32)
    cv2.rectangle(first, (70, 55), (166, 140), (55, 75, 95), 2)
    first += noise[..., None]
    second = cv2.warpAffine(first, shift(6)[:2], (256, 192), borderMode=cv2.BORDER_REFLECT_101)
    return first, second


def fixed_discovery():
    hypotheses = [SimpleNamespace(matrix=shift(6), validated=True,
                                  support_indices=np.empty(0, np.int64)),
                  SimpleNamespace(matrix=shift(-4), validated=False,
                                  support_indices=np.empty(0, np.int64))]
    return SimpleNamespace(hypotheses=hypotheses, source_points=np.empty((0, 2)),
                           target_points=np.empty((0, 2)),
                           to_dict=lambda: {'hypotheses': [dict(matrix=h.matrix.tolist(), validated=h.validated)
                                                           for h in hypotheses]})


class MotionRecoveryProbeIntegrationTests(unittest.TestCase):
    def test_explicit_correlated_dispatch_and_null_flags_use_only_copied_pixels(self):
        first, second = observations()
        before = first.copy(), second.copy()

        def discover(source, target):
            np.testing.assert_array_equal(source, first)
            np.testing.assert_array_equal(target, second)
            self.assertFalse(np.shares_memory(source, first))
            self.assertFalse(np.shares_memory(target, second))
            return fixed_discovery()

        with (patch('probes.probe_motion_recovery.discover_pair_motions', side_effect=discover) as discovery,
                patch('probes.probe_motion_recovery.compare_grain_motion_pixels',
                      wraps=compare_grain_motion_pixels) as correlated,
                patch('probes.probe_motion_recovery.compare_motion_pixels', wraps=compare_motion_pixels) as iid):
            result = infer_pair(first, second, noise_model='correlated')
        self.assertEqual(discovery.call_count, 1)
        self.assertEqual(correlated.call_count, 1)
        self.assertEqual(iid.call_count, 0)
        self.assertEqual(result.candidate_indices, [0, None])
        np.testing.assert_array_equal(result.evidence.matrices, [shift(6), shift()])
        np.testing.assert_array_equal(result.evidence.measured, [True, False])
        np.testing.assert_array_equal(first, before[0])
        np.testing.assert_array_equal(second, before[1])

    def test_iid_comparison_never_rediscovers_or_changes_geometry(self):
        first, second = observations()
        with patch('probes.probe_motion_recovery.discover_pair_motions', return_value=fixed_discovery()):
            result = infer_pair(first, second, noise_model='correlated')
        with patch('probes.probe_motion_recovery.discover_pair_motions',
                   side_effect=AssertionError('comparison must not rediscover geometry')):
            baseline = iid_comparison(first, second, result)
        self.assertIs(baseline.discovery, result.discovery)
        self.assertEqual(baseline.candidate_indices, result.candidate_indices)
        np.testing.assert_array_equal(baseline.evidence.matrices, result.evidence.matrices)
        np.testing.assert_array_equal(baseline.evidence.measured, result.evidence.measured)
        self.assertFalse(hasattr(baseline.evidence, 'fine_z'))
        with self.assertRaises(ValueError):
            infer_pair(first, second, noise_model='unknown')

    def test_unidentifiable_truth_cannot_credit_an_exact_latent_transform_match(self):
        shape = (24, 32)
        mask = np.ones(shape, bool)
        discovery = SimpleNamespace(hypotheses=[SimpleNamespace(matrix=shift(6), validated=True)])
        evidence = SimpleNamespace(labels=np.zeros(shape, np.int16), matrices=np.array([shift(6)]))
        inference = PairInference(discovery, evidence, [0])
        truth = SimpleNamespace(transforms={'flat': shift(6)}, feature_masks={'flat': mask},
                                target_masks={'flat': mask}, target_visible_masks={'flat': mask},
                                drawing_same={'flat': True}, clean_motion_identifiable={'flat': False})
        evaluation = evaluate_pair(inference, truth)
        row = evaluation['flat']
        self.assertIsNone(row['best_validated_candidate'])
        self.assertEqual(row['all_candidates'][0]['error']['p90'], 0.)
        for scope in row['scopes'].values():
            self.assertEqual(scope['eligible_pixels'], 768)
            self.assertEqual(scope['assigned_pixels'], 768)
            self.assertEqual(scope['unsupported_assignments'], 768)
            self.assertEqual(scope['target_geometry_error']['maximum'], 0.)
        report = dict(synthetic={'unidentifiable': {'pairs': [{'evaluation': evaluation}]}}, native={})
        text = summary_markdown(report)
        self.assertIn('Unidentifiable', text)
        self.assertIn('768/768 unsupported', text)
        self.assertNotIn('1/1 pairs', text)

    def test_saved_comparison_artifacts_preserve_maps_inputs_and_hashes(self):
        first, second = observations()
        with patch('probes.probe_motion_recovery.discover_pair_motions', return_value=fixed_discovery()):
            result = infer_pair(first, second, noise_model='correlated')
        baseline = iid_comparison(first, second, result)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'pair'
            report = _save_pair(folder, first, second, result, 'Independent integration control', baseline)
            json.dumps(report, allow_nan=False)
            for name, digest in report['artifacts'].items():
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)
            self.assertEqual(report['source_pixels_sha256'], hashlib.sha256(first.tobytes()).hexdigest())
            self.assertEqual(report['target_pixels_sha256'], hashlib.sha256(second.tobytes()).hexdigest())
            with np.load(folder / 'evidence.npz') as archive:
                for key, value in (('labels', result.evidence.labels), ('iid_labels', baseline.evidence.labels),
                                   ('candidate_matrices', result.evidence.matrices),
                                   ('fine_z', result.evidence.fine_z), ('calibrated', result.evidence.calibrated),
                                   ('source_calibration', result.evidence.profiles[0].calibration)):
                    np.testing.assert_array_equal(archive[key], value)
            for name in ('diagnostic.png', 'grain-comparison.png'):
                panel = cv2.imread(str(folder / name), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(panel[60:252, :256], preview(first))
                np.testing.assert_array_equal(panel[60:252, 256:512], preview(second))

    def test_experimental_grain_path_does_not_replace_the_existing_default(self):
        first, second = observations()
        with (patch('probes.probe_motion_recovery.discover_pair_motions', return_value=fixed_discovery()),
                patch('probes.probe_motion_recovery.compare_grain_motion_pixels',
                      side_effect=AssertionError('grain-aware geometry has known regressions'))):
            result = infer_pair(first, second)
        expected = compare_motion_pixels(first, second, [shift(6), shift()], measured=np.array([True, False]))
        np.testing.assert_array_equal(result.evidence.labels, expected.labels)


class RecoveryProbeTests(unittest.TestCase):
    def test_rejected_overlay_cannot_hide_a_validated_feature_marker(self):
        image = np.full((96, 160, 3), 71, np.float32)
        hypotheses = [SimpleNamespace(validated=True, support_indices=[0]),
                      SimpleNamespace(validated=False, support_indices=[0])]
        discovery = SimpleNamespace(hypotheses=hypotheses,
                                    source_points=np.array([[40, 40]]),
                                    target_points=np.array([[40, 40]]))
        evidence = SimpleNamespace(labels=np.full((96, 160), -1, np.int16))
        panel = diagnostic_panel(image, image, PairInference(discovery, evidence, []), 'test')
        np.testing.assert_array_equal(panel[30 + 96 + 30 + 30 + 40, 40], PALETTE[0])

    def test_target_pixel_errors_are_distinct_from_source_pixel_errors_under_scale(self):
        true = np.diag([2., 2., 1.])
        proposed = true.copy()
        proposed[0, 2] = 2
        support = np.zeros((32, 48), bool)
        support[12:20, 16:24] = True
        truth = SimpleNamespace(transforms={'actor': true}, feature_masks={'actor': support},
                                target_masks={'actor': support}, target_visible_masks={'actor': support},
                                drawing_same={'actor': True})
        labels = np.full(support.shape, -1, np.int16)
        labels[support] = 0
        evidence = SimpleNamespace(labels=labels, matrices=np.array([proposed]))
        discovery = SimpleNamespace(hypotheses=[SimpleNamespace(matrix=proposed, validated=True)])
        row = evaluate_pair(PairInference(discovery, evidence, [0]), truth)['actor']['scopes']['all_visible']
        self.assertEqual(row['inverse_geometry_error']['mean'], 1.)
        self.assertEqual(row['target_geometry_error']['mean'], 2.)
        self.assertEqual(row['target_geometry_error']['over_one_pixel'], int(support.sum()))
        self.assertEqual(row['units']['target_geometry_error'], 'target pixels')

    def test_probe_marks_unfitted_null_as_unmeasured(self):
        image = np.zeros((48, 64, 3), np.float32)
        matrix = np.eye(3)
        matrix[0, 2] = 4
        discovery = SimpleNamespace(hypotheses=[SimpleNamespace(matrix=matrix, validated=True)])
        with patch('probes.probe_motion_recovery.discover_pair_motions', return_value=discovery):
            inference = infer_pair(image, image)
        np.testing.assert_array_equal(inference.evidence.measured, [True, False])

    def test_probe_does_not_add_an_identity_when_no_geometry_is_measured(self):
        image = np.zeros((48, 64, 3), np.float32)
        discovery = SimpleNamespace(hypotheses=[])
        with patch('probes.probe_motion_recovery.discover_pair_motions', return_value=discovery):
            inference = infer_pair(image, image)
        self.assertEqual(len(inference.evidence.matrices), 0)
        self.assertTrue((inference.evidence.labels == -3).all())

    def test_summary_retains_zero_coverage_misses(self):
        report = dict(synthetic={'missing': dict(pairs=[dict(evaluation={'actor': dict(
            best_validated_candidate=None, scopes={'all_visible': dict(eligible_pixels=80,
            assigned_pixels=0, target_geometry_error={'over_one_pixel': 0})})})])}, native={})
        summary = summary_markdown(report)
        self.assertIn('| missing | actor | 0/1 pairs | 0/80 | 0/0 |', summary)
        self.assertIn('Withheld pixels are not counted as correct predictions.', summary)
        self.assertNotIn('PASS', summary)


if __name__ == '__main__':
    unittest.main()
