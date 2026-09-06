"""Independent false-certification controls for source-only motion evidence."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from cadence.motion_evidence import (AMBIGUOUS, UNEXPLAINED, UNOBSERVED,
                                     compare_motion_pixels)
from cadence.motion_discovery import discover_correspondence_motions
from probes.probe_motion_recovery import PairInference, evaluate_pair, infer_pair


def shift(x=0, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def patterned_frame(shape=(96, 192)):
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    return np.stack((120 + 45 * np.sin(.23 * xx) + 15 * np.cos(.17 * yy),
                     120 + 40 * np.cos(.31 * xx) + 20 * np.sin(.13 * yy),
                     120 + 35 * np.sin(.19 * xx + .4) + 25 * np.cos(.21 * yy)), axis=2)


class RecoveryEvidenceAuditTests(unittest.TestCase):
    def test_background_explanation_does_not_hide_missing_independent_motion(self):
        first = patterned_frame()
        second = np.empty_like(first)
        camera = cv2.warpAffine(first, shift(4)[:2], first.shape[1::-1])
        independent = cv2.warpAffine(first, shift(-7)[:2], first.shape[1::-1])
        second[:, :128] = camera[:, :128]
        second[:, 128:] = independent[:, 128:]
        missing = compare_motion_pixels(first, second, [shift(4), shift()])
        complete = compare_motion_pixels(first, second, [shift(4), shift(), shift(-7)])
        background_scope = np.s_[12:-12, 16:112]
        independent_scope = np.s_[12:-12, 144:172]
        self.assertTrue((missing.labels[background_scope] == 0).all())
        self.assertTrue((missing.labels[independent_scope] == UNEXPLAINED).all())
        self.assertTrue((complete.labels[independent_scope] == 2).all())
        self.assertGreater((missing.labels >= 0).mean(), .5)
        self.assertEqual(int((missing.labels[independent_scope] >= 0).sum()), 0)

    def test_identity_competes_with_moving_geometry_on_the_same_footprint(self):
        first = patterned_frame()
        second = first.copy()
        second[:, :96] = cv2.warpAffine(first, shift(7)[:2], first.shape[1::-1])[:, :96]
        evidence = compare_motion_pixels(first, second, [shift(7), shift()])
        self.assertTrue((evidence.labels[12:-12, 24:80] == 0).all())
        self.assertTrue((evidence.labels[12:-12, 112:-12] == 1).all())

    def test_correlated_screen_grain_is_not_independent_geometry_evidence(self):
        rng = np.random.default_rng(416)
        first = (120 + rng.normal(0, 6, (96, 192, 3))).astype(np.float32)
        evidence = compare_motion_pixels(first, first, [shift(), shift(9)])
        self.assertGreater(evidence.noise_sigma, 5)
        self.assertTrue((evidence.labels[12:-12, 24:-12] == AMBIGUOUS).all())
        self.assertFalse((evidence.labels >= 0).any())

    def test_duplicate_equivalent_hypotheses_do_not_certify_unique_motion(self):
        first = patterned_frame()
        second = cv2.warpAffine(first, shift(7)[:2], first.shape[1::-1])
        evidence = compare_motion_pixels(first, second, [shift(7), shift(7), shift()])
        self.assertTrue((evidence.labels[12:-12, 24:-12] == AMBIGUOUS).all())
        np.testing.assert_array_equal(evidence.residuals[0], evidence.residuals[1])
        self.assertFalse((evidence.labels >= 0).any())

    def test_candidate_permutation_only_renames_conditional_unique_labels(self):
        first = patterned_frame()
        second = cv2.warpAffine(first, shift(4)[:2], first.shape[1::-1])
        matrices = np.array([shift(), shift(4), shift(-7)])
        original = compare_motion_pixels(first, second, matrices)
        order = np.array([2, 0, 1])
        reordered = compare_motion_pixels(first, second, matrices[order])
        mapped = reordered.labels.copy()
        unique = mapped >= 0
        mapped[unique] = order[mapped[unique]]
        np.testing.assert_array_equal(original.labels, mapped)
        np.testing.assert_array_equal(original.residuals[order], reordered.residuals)
        np.testing.assert_array_equal(original.compatible[order], reordered.compatible)

    def test_fractional_warp_validity_includes_full_filter_footprint(self):
        first = patterned_frame((48, 64))
        matrix = shift(.5, .5)
        second = cv2.warpAffine(first, matrix[:2], first.shape[1::-1], flags=cv2.INTER_LINEAR)
        evidence = compare_motion_pixels(first, second, [matrix])
        expected = np.zeros(first.shape[:2], bool)
        expected[7:-6, 7:-6] = True
        np.testing.assert_array_equal(evidence.valid[0], expected)
        self.assertTrue((evidence.labels[~expected] == UNOBSERVED).all())
        np.testing.assert_array_equal(evidence.residuals[0, expected], 0)

    def test_zero_padded_warp_match_is_not_an_observation(self):
        first = patterned_frame()
        second = np.zeros_like(first)
        evidence = compare_motion_pixels(first, second, [shift(1000)])
        self.assertFalse(evidence.valid.any())
        self.assertFalse(evidence.compatible.any())
        self.assertTrue((evidence.labels == UNOBSERVED).all())

    def test_evidence_is_a_read_only_snapshot_without_input_mutation(self):
        first = patterned_frame()
        second = cv2.warpAffine(first, shift(4)[:2], first.shape[1::-1])
        matrices = np.array([shift(4), shift()])
        before = first.copy(), second.copy(), matrices.copy()
        evidence = compare_motion_pixels(first, second, matrices)
        for original, saved in zip((first, second, matrices), before):
            np.testing.assert_array_equal(original, saved)
        first[:] = 0
        second[:] = 255
        matrices[:] = 0
        np.testing.assert_array_equal(evidence.matrices, before[2])
        for value in (evidence.matrices, evidence.residuals, evidence.valid,
                      evidence.compatible, evidence.labels, evidence.texture):
            self.assertFalse(value.flags.writeable)


class RecoveryProbeAuditTests(unittest.TestCase):
    def test_inference_only_receives_copied_pixels_and_filters_invalid_geometry(self):
        first = patterned_frame()
        second = cv2.warpAffine(first, shift(4)[:2], first.shape[1::-1])
        first.setflags(write=False)
        second.setflags(write=False)
        hypotheses = [SimpleNamespace(matrix=shift(4), validated=True),
                      SimpleNamespace(matrix=shift(-7), validated=False)]

        def discover(source, target):
            np.testing.assert_array_equal(source, first)
            np.testing.assert_array_equal(target, second)
            self.assertFalse(np.shares_memory(source, first))
            self.assertFalse(np.shares_memory(target, second))
            return SimpleNamespace(hypotheses=hypotheses)

        with patch('probes.probe_motion_recovery.discover_pair_motions', side_effect=discover) as call:
            result = infer_pair(first, second)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(result.candidate_indices, [0, None])
        np.testing.assert_array_equal(result.evidence.matrices, [shift(4), shift()])

    def test_wrongly_assigned_foreground_is_reported_on_its_full_denominator(self):
        first = patterned_frame()
        second = cv2.warpAffine(first, shift(4)[:2], first.shape[1::-1])
        evidence = compare_motion_pixels(first, second, [shift(4), shift()])
        support = np.zeros(first.shape[:2], bool)
        support[20:76, 132:172] = True
        background = np.zeros_like(support)
        background[20:76, 20:112] = True
        hypotheses = [SimpleNamespace(matrix=shift(4), validated=True)]
        inference = PairInference(SimpleNamespace(hypotheses=hypotheses), evidence, [0, None])
        truth = SimpleNamespace(transforms={'background': shift(4), 'actor': shift(-7)},
                                feature_masks={'background': background, 'actor': support},
                                target_masks={'background': background, 'actor': support},
                                target_visible_masks={'background': background, 'actor': support},
                                drawing_same={'background': True, 'actor': True})
        report = evaluate_pair(inference, truth)
        actor = report['actor']['scopes']['all_visible']
        self.assertEqual(actor['eligible_pixels'], int(support.sum()))
        self.assertEqual(actor['assigned_pixels'], int(support.sum()))
        self.assertEqual(actor['coverage'], 1.)
        self.assertEqual(actor['inverse_geometry_error']['over_one_pixel'], int(support.sum()))
        self.assertEqual(actor['inverse_geometry_error']['mean'], 11.)
        self.assertEqual(report['actor']['best_validated_candidate']['error']['p90'], 11.)
        self.assertEqual(report['background']['scopes']['all_visible']
                         ['inverse_geometry_error']['over_one_pixel'], 0)

    def test_absent_features_do_not_remove_visible_unassigned_foreground(self):
        first = patterned_frame()
        evidence = compare_motion_pixels(first, first, [])
        visible = np.zeros(first.shape[:2], bool)
        visible[20:76, 132:172] = True
        empty = np.zeros_like(visible)
        truth = SimpleNamespace(transforms={'actor': shift(-7)}, feature_masks={'actor': empty},
                                target_masks={'actor': empty}, target_visible_masks={'actor': visible},
                                drawing_same={'actor': False})
        inference = PairInference(SimpleNamespace(hypotheses=[]), evidence, [])
        report = evaluate_pair(inference, truth)['actor']
        self.assertIsNone(report['best_validated_candidate'])
        self.assertEqual(report['scopes']['unchanged_visible']['eligible_pixels'], 0)
        all_visible = report['scopes']['all_visible']
        self.assertEqual(all_visible['eligible_pixels'], int(visible.sum()))
        self.assertEqual(all_visible['assigned_pixels'], 0)
        self.assertEqual(all_visible['coverage'], 0.)
        self.assertIsNone(all_visible['inverse_geometry_error']['mean'])


class RecoveryDiscoveryAuditTests(unittest.TestCase):
    def test_heldout_targets_cannot_change_any_later_trained_proposal(self):
        groups = []
        for bounds in ((40, 180, 40, 220), (40, 180, 350, 530), (280, 440, 120, 480)):
            y0, y1, x0, x1 = bounds
            yy, xx = np.mgrid[y0:y1:12, x0:x1:12]
            groups.append(np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64))
        source = np.concatenate(groups)
        target = np.concatenate([points + offset for points, offset in
                                 zip(groups, ([18, -9], [-13, 12], [0, 0]))])
        original = discover_correspondence_motions(source, target, (512, 640), max_motions=6)
        self.assertGreaterEqual(sum(hypothesis.validated for hypothesis in original.hypotheses), 3)
        changed = target.copy()
        changed[original.diagnostics['test_indices']] += [25, 20]
        after = discover_correspondence_motions(source, changed, (512, 640), max_motions=6)
        self.assertEqual(len(original.hypotheses), len(after.hypotheses))
        for before_hypothesis, after_hypothesis in zip(original.hypotheses, after.hypotheses):
            self.assertEqual(before_hypothesis.model, after_hypothesis.model)
            np.testing.assert_array_equal(before_hypothesis.matrix, after_hypothesis.matrix)
            np.testing.assert_array_equal(before_hypothesis.training_indices,
                                          after_hypothesis.training_indices)
            self.assertEqual(before_hypothesis.source_coverage, after_hypothesis.source_coverage)
        self.assertFalse(any(hypothesis.validated for hypothesis in after.hypotheses))

    def test_collinear_leftovers_cannot_borrow_earlier_compatible_spatial_extent(self):
        yy, xx = np.mgrid[40:240:12, 40:560:12]
        broad = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64)
        line = np.column_stack((np.arange(48, 560, 8), np.full(64, 350))).astype(np.float64)
        source = np.concatenate((broad, line))
        target = np.concatenate((broad + [4, 0], line + [5.5, 0]))
        result = discover_correspondence_motions(source, target, (480, 640), max_motions=6)
        self.assertTrue(any(hypothesis.validated for hypothesis in result.hypotheses))
        for hypothesis in result.hypotheses:
            if abs(hypothesis.matrix[0, 2] - 5.5) < .1:
                self.assertFalse(hypothesis.validated)
                self.assertTrue(np.all(hypothesis.training_indices >= len(broad)))
                self.assertEqual(hypothesis.source_coverage['hull_area'], 0.)


if __name__ == '__main__':
    unittest.main()
