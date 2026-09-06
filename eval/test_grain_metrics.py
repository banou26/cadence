"""Posthoc grain metrics cannot turn arbitrary motion or absent support into success."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.motion_evidence import AMBIGUOUS, UNEXPLAINED, UNOBSERVED
from eval.grain_metrics import evaluate_grain_pair


def _translation(x):
    matrix = np.eye(3)
    matrix[0, 2] = x
    return matrix


def _fixture(*, identifiable=True, translations=(0.,), indices=None):
    h, w = 12, 16
    hypotheses = [SimpleNamespace(matrix=_translation(x), validated=True) for x in translations]
    indices = list(range(len(hypotheses))) if indices is None else indices
    matrices = np.stack([hypotheses[index].matrix for index in indices])
    shape = (len(indices), h, w)
    evidence = SimpleNamespace(labels=np.zeros((h, w), np.int16), matrices=matrices,
                               measured=np.ones(len(indices), bool), valid=np.ones(shape, bool),
                               fine_z=np.zeros(shape, np.float32), fine_limit=4., calibrated=np.ones(len(indices), bool))
    mask = np.ones((h, w), bool)
    redraw = np.zeros_like(mask)
    redraw[4:8, 5:10] = True
    truth = SimpleNamespace(transforms={'actor': np.eye(3)}, feature_masks={'actor': mask.copy()},
                            target_masks={'actor': mask.copy()}, target_visible_masks={'actor': mask.copy()},
                            redraw_masks={'actor': redraw}, faint_ink_masks={'actor': redraw.copy()},
                            clean_motion_identifiable={'actor': identifiable}, drawing_same={'actor': False})
    inference = SimpleNamespace(discovery=SimpleNamespace(hypotheses=hypotheses), evidence=evidence,
                                candidate_indices=indices)
    return inference, truth


class GrainMetricTests(unittest.TestCase):
    def test_exact_geometry_on_unidentifiable_layer_is_still_unsupported(self):
        inference, truth = _fixture(identifiable=False)
        report = evaluate_grain_pair(inference, truth)
        layer = report['layers']['actor']
        scope = layer['scopes']['all_visible']
        self.assertEqual(scope['unique_unsupported_pixels'], 192)
        self.assertEqual(scope['unique_correct_pixels'], 0)
        self.assertEqual(scope['target_geometry_error']['maximum'], 0)
        self.assertIsNone(layer['best_validated_true_motion'])
        self.assertEqual(scope['fine_unobserved_pixels'], 192)
        json.dumps(report, allow_nan=False)

    def test_unique_and_abstention_counts_partition_the_full_denominator(self):
        inference, truth = _fixture(translations=(0., 3.))
        labels = inference.evidence.labels
        labels[:, 0] = AMBIGUOUS
        labels[:, 1] = UNEXPLAINED
        labels[:, 2] = UNOBSERVED
        labels[:, 3:6] = 1
        scope = evaluate_grain_pair(inference, truth)['layers']['actor']['scopes']['all_visible']
        self.assertEqual(scope['eligible_pixels'], 192)
        self.assertEqual(scope['unique_wrong_pixels'], 36)
        self.assertEqual(scope['unique_correct_pixels'], 120)
        self.assertEqual(sum(scope[key] for key in ('unique_wrong_pixels', 'unique_correct_pixels',
                         'unique_unsupported_pixels', 'ambiguous_pixels', 'unexplained_pixels', 'unobserved_pixels')), 192)

    def test_background_success_cannot_hide_a_missed_independent_character(self):
        inference, truth = _fixture()
        foreground = np.zeros_like(truth.target_visible_masks['actor'])
        foreground[:, 12:] = True
        for attribute in ('feature_masks', 'target_masks', 'target_visible_masks', 'redraw_masks', 'faint_ink_masks'):
            mapping = getattr(truth, attribute)
            mapping['actor'] = foreground.copy()
            mapping['background'] = ~foreground
        truth.transforms['actor'] = _translation(4.)
        truth.transforms['background'] = np.eye(3)
        truth.drawing_same['background'] = True
        truth.clean_motion_identifiable['background'] = True
        report = evaluate_grain_pair(inference, truth)['layers']
        self.assertEqual(report['background']['scopes']['all_visible']['unique_correct_pixels'], 144)
        actor = report['actor']['scopes']['all_visible']
        self.assertEqual(actor['eligible_pixels'], 48)
        self.assertEqual(actor['unique_wrong_pixels'], 48)
        self.assertEqual(actor['unique_correct_pixels'], 0)
        self.assertIsNone(report['actor']['best_validated_true_motion'])

    def test_unmeasured_identity_null_is_not_a_supported_unique_motion(self):
        inference, truth = _fixture()
        inference.candidate_indices[0] = None
        inference.evidence.measured[0] = False
        scope = evaluate_grain_pair(inference, truth)['layers']['actor']['scopes']['all_visible']
        self.assertEqual(scope['unique_unsupported_pixels'], 192)
        self.assertEqual(scope['unique_correct_pixels'], 0)

    def test_missing_true_candidate_cannot_supply_fine_redraw_support(self):
        inference, truth = _fixture(translations=(4.,))
        inference.evidence.fine_z[:] = 100
        layer = evaluate_grain_pair(inference, truth)['layers']['actor']
        self.assertIsNone(layer['best_validated_true_motion'])
        self.assertEqual(layer['scopes']['redraw']['fine_observed_pixels'], 0)
        self.assertEqual(layer['scopes']['redraw']['fine_unobserved_pixels'], 20)

    def test_posthoc_mapping_uses_evidence_order_not_discovery_order(self):
        inference, truth = _fixture(translations=(4., 0.), indices=[1, 0])
        inference.evidence.labels[:] = AMBIGUOUS
        inference.evidence.fine_z[0] = 8
        layer = evaluate_grain_pair(inference, truth)['layers']['actor']
        self.assertEqual(layer['best_validated_true_motion']['discovery_index'], 1)
        self.assertEqual(layer['best_validated_true_motion']['evidence_index'], 0)
        self.assertEqual(layer['scopes']['redraw']['fine_disagreement_pixels'], 20)
        self.assertEqual(layer['scopes']['redraw']['assigned_pixels'], 0)

    def test_fine_below_limit_on_redraw_is_not_reported_as_unchanged_art(self):
        inference, truth = _fixture()
        report = evaluate_grain_pair(inference, truth)
        self.assertFalse(report['drawing_identity_inferred'])
        scope = report['layers']['actor']['scopes']['redraw']
        self.assertEqual(scope['eligible_pixels'], 20)
        self.assertEqual(scope['fine_below_limit_pixels'], 20)
        self.assertFalse(report['layers']['actor']['drawing_same'])

    def test_unknown_uncalibrated_and_nonfinite_fine_samples_do_not_count(self):
        inference, truth = _fixture()
        inference.evidence.valid[0, 4:6, 5:10] = False
        inference.evidence.fine_z[0, 6:8, 5:10] = np.inf
        scope = evaluate_grain_pair(inference, truth)['layers']['actor']['scopes']['redraw']
        self.assertEqual(scope['fine_observed_pixels'], 0)
        inference.evidence.calibrated[0] = False
        layer = evaluate_grain_pair(inference, truth)['layers']['actor']
        self.assertIn('uncalibrated', layer['fine_status'])
        self.assertEqual(layer['scopes']['all_visible']['fine_observed_pixels'], 0)

    def test_unvalidated_unique_candidate_is_unsupported_and_cannot_supply_fine(self):
        inference, truth = _fixture()
        inference.discovery.hypotheses[0].validated = False
        layer = evaluate_grain_pair(inference, truth)['layers']['actor']
        self.assertIsNone(layer['best_validated_true_motion'])
        self.assertEqual(layer['scopes']['all_visible']['unique_unsupported_pixels'], 192)

    def test_metrics_do_not_mutate_inference_or_truth(self):
        inference, truth = _fixture()
        before = deepcopy(inference)
        masks = {name: mask.copy() for name, mask in truth.redraw_masks.items()}
        evaluate_grain_pair(inference, truth)
        np.testing.assert_array_equal(inference.evidence.labels, before.evidence.labels)
        np.testing.assert_array_equal(inference.evidence.fine_z, before.evidence.fine_z)
        self.assertEqual(inference.candidate_indices, before.candidate_indices)
        np.testing.assert_array_equal(truth.redraw_masks['actor'], masks['actor'])

    def test_absent_optional_fine_fields_are_explicitly_unavailable(self):
        inference, truth = _fixture()
        del inference.evidence.fine_z
        layer = evaluate_grain_pair(inference, truth)['layers']['actor']
        self.assertIn('absent', layer['fine_status'])
        self.assertEqual(layer['scopes']['faint_ink']['fine_unobserved_pixels'], 20)

    def test_candidate_mapping_cannot_silently_score_a_different_transform(self):
        inference, truth = _fixture()
        inference.evidence.matrices[0, 0, 2] = 4
        with self.assertRaisesRegex(ValueError, 'mapping differs'):
            evaluate_grain_pair(inference, truth)


if __name__ == '__main__':
    unittest.main()
