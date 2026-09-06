"""Boundary denominators cannot hide fractional footprints or opaque leakage."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from cadence.motion_evidence import AMBIGUOUS, UNEXPLAINED, UNOBSERVED
from eval.boundary_metrics import evaluate_boundary_pair


def _matrix(x=0., scale=1.):
    result = np.eye(3)
    result[:2, :2] *= scale
    result[0, 2] = x
    return result


def _fixture(*, candidates=(0.,), rich=False):
    shape = (8, 12)
    full = np.ones(shape, bool)
    hypotheses = [SimpleNamespace(matrix=_matrix(x), validated=True) for x in candidates]
    evidence = SimpleNamespace(labels=np.zeros(shape, np.int16),
                               matrices=np.stack([h.matrix for h in hypotheses]),
                               measured=np.ones(len(hypotheses), bool))
    inference = SimpleNamespace(discovery=SimpleNamespace(hypotheses=hypotheses), evidence=evidence,
                                candidate_indices=list(range(len(hypotheses))))
    truth = SimpleNamespace(transforms={'actor': _matrix()}, drawing_same={'actor': True},
                            visible_masks={'actor': full.copy()}, target_visible_masks={'actor': full.copy()},
                            target_masks={'actor': full.copy()})
    if rich:
        opaque = full.copy()
        opaque[:, 0] = False
        truth.fully_opaque_masks = {'actor': full.copy()}
        truth.target_fully_opaque_masks = {'actor': opaque}
        truth.target_alpha_mixture_masks = {'actor': ~opaque}
        truth.target_raw_support_masks = {'actor': full.copy()}
        truth.target_occluded_masks = {'actor': np.zeros(shape, bool)}
        truth.clean_motion_identifiable = {'actor': True}
    return inference, truth


def _scopes(inference, truth, **options):
    return evaluate_boundary_pair(inference, truth, **options)['layers']['actor']['scopes']


class BoundaryMetricTests(unittest.TestCase):
    def test_rich_truth_retains_full_opaque_and_mixed_denominators(self):
        inference, truth = _fixture(rich=True)
        inference.evidence.labels[:, 0] = AMBIGUOUS
        scopes = _scopes(inference, truth)
        self.assertEqual(scopes['all_visible']['eligible_pixels'], 96)
        self.assertEqual(scopes['opaque']['eligible_pixels'], 88)
        self.assertEqual(scopes['mixed']['eligible_pixels'], 8)
        self.assertEqual(scopes['mixed']['ambiguous_pixels'], 8)
        self.assertEqual(scopes['mutually_opaque']['eligible_pixels'], 88)

    def test_plain_visibility_never_implies_opacity(self):
        inference, truth = _fixture()
        report = evaluate_boundary_pair(inference, truth)
        layer = report['layers']['actor']
        for name in ('opaque', 'mixed', 'mutually_opaque', 'target_opaque_source_hidden', 'redraw', 'faint_ink'):
            self.assertEqual(layer['scopes'][name], dict(status='unavailable', eligible_pixels=None))
        self.assertIsNone(layer['clean_motion_identifiable'])
        self.assertEqual(layer['scopes']['all_visible']['unique_correct_pixels'], 96)
        json.dumps(report, allow_nan=False)

    def test_explicit_opaque_maps_enable_only_supported_opacity_scopes(self):
        inference, truth = _fixture()
        opaque = truth.target_visible_masks['actor'].copy()
        opaque[:, :2] = False
        scopes = _scopes(inference, truth, target_opaque={'actor': opaque})
        self.assertEqual(scopes['opaque']['eligible_pixels'], 80)
        self.assertEqual(scopes['mixed']['eligible_pixels'], 16)
        self.assertEqual(scopes['mutually_opaque']['status'], 'unavailable')

    def test_identity_preserves_one_pixel_opaque_strip_without_erosion(self):
        inference, truth = _fixture()
        strip = np.zeros_like(truth.visible_masks['actor'])
        strip[:, 4] = True
        scopes = _scopes(inference, truth, source_opaque={'actor': strip}, target_opaque={'actor': strip})
        self.assertEqual(scopes['mutually_opaque']['eligible_pixels'], 8)
        self.assertEqual(scopes['target_opaque_source_hidden']['eligible_pixels'], 0)

    def test_fractional_warp_rejects_any_hidden_footprint_and_keeps_complement(self):
        inference, truth = _fixture()
        truth.transforms['actor'] = _matrix(.5)
        source = truth.visible_masks['actor'].copy()
        source[:, 4] = False
        target = np.ones_like(source)
        scopes = _scopes(inference, truth, source_opaque={'actor': source}, target_opaque={'actor': target})
        expected = cv2.warpAffine(source.astype(np.float32), truth.transforms['actor'][:2],
                                  (12, 8), flags=cv2.INTER_LINEAR) == 1
        self.assertEqual(scopes['mutually_opaque']['eligible_pixels'], int(expected.sum()))
        self.assertEqual(scopes['target_opaque_source_hidden']['eligible_pixels'], 24)
        self.assertEqual(sum(scopes[name]['eligible_pixels'] for name in
                             ('mutually_opaque', 'target_opaque_source_hidden')), 96)

    def test_integer_translation_does_not_shrink_complete_footprints(self):
        inference, truth = _fixture()
        truth.transforms['actor'] = _matrix(1)
        opaque = truth.visible_masks
        scopes = _scopes(inference, truth, source_opaque=opaque, target_opaque=opaque)
        self.assertEqual(scopes['mutually_opaque']['eligible_pixels'], 88)
        self.assertEqual(scopes['target_opaque_source_hidden']['eligible_pixels'], 8)

    def test_fully_occluded_raw_support_is_not_dropped(self):
        inference, truth = _fixture(rich=True)
        truth.target_visible_masks['actor'][:, 10:] = False
        truth.target_fully_opaque_masks['actor'][:, 10:] = False
        truth.target_occluded_masks['actor'][:, 10:] = True
        inference.evidence.labels[:, 10:] = UNOBSERVED
        scopes = _scopes(inference, truth)
        self.assertEqual(scopes['all_visible']['eligible_pixels'], 80)
        self.assertEqual(scopes['raw_support']['eligible_pixels'], 96)
        self.assertEqual(scopes['occluded']['eligible_pixels'], 16)
        self.assertEqual(scopes['occluded']['unobserved_pixels'], 16)

    def test_unique_labels_and_abstentions_partition_each_scope(self):
        inference, truth = _fixture(candidates=(0., 3.))
        labels = inference.evidence.labels
        labels[:, 0] = AMBIGUOUS
        labels[:, 1] = UNEXPLAINED
        labels[:, 2] = UNOBSERVED
        labels[:, 3:5] = 1
        scope = _scopes(inference, truth)['all_visible']
        self.assertEqual(scope['unique_correct_pixels'], 56)
        self.assertEqual(scope['unique_wrong_pixels'], 16)
        self.assertEqual(sum(scope[key] for key in ('unique_correct_pixels', 'unique_wrong_pixels',
                         'unique_unsupported_pixels', 'ambiguous_pixels', 'unexplained_pixels', 'unobserved_pixels')), 96)

    def test_unidentifiable_layer_and_unmeasured_null_cannot_earn_correctness(self):
        for unsupported in ('unidentifiable', 'null', 'unvalidated', 'unmeasured'):
            with self.subTest(unsupported=unsupported):
                inference, truth = _fixture()
                if unsupported == 'unidentifiable':
                    truth.clean_motion_identifiable = {'actor': False}
                elif unsupported == 'null':
                    inference.candidate_indices[0] = None
                elif unsupported == 'unvalidated':
                    inference.discovery.hypotheses[0].validated = False
                else:
                    inference.evidence.measured[0] = False
                scope = _scopes(inference, truth)['all_visible']
                self.assertEqual(scope['unique_unsupported_pixels'], 96)
                self.assertEqual(scope['unique_correct_pixels'], 0)

    def test_geometry_error_is_measured_in_target_pixels_under_scale(self):
        inference, truth = _fixture()
        truth.transforms['actor'] = _matrix(scale=2)
        proposed = _matrix(1.5, scale=2)
        inference.evidence.matrices[0] = proposed
        inference.discovery.hypotheses[0].matrix = proposed.copy()
        scope = _scopes(inference, truth)['all_visible']
        self.assertEqual(scope['unique_wrong_pixels'], 96)
        self.assertAlmostEqual(scope['target_geometry_error']['mean'], 1.5)

    def test_detail_redraw_and_visible_denominators_are_not_intersected(self):
        inference, truth = _fixture()
        truth.faint_ink_masks = {'actor': np.zeros((8, 12), bool)}
        truth.faint_ink_masks['actor'][:, 1] = True
        truth.redraw_masks = {'actor': np.zeros((8, 12), bool)}
        truth.redraw_masks['actor'][2:4, :3] = True
        truth.target_masks['actor'][:] = False
        inference.evidence.labels[:] = UNEXPLAINED
        scopes = _scopes(inference, truth)
        self.assertEqual(scopes['unchanged_visible']['eligible_pixels'], 0)
        self.assertEqual(scopes['faint_ink']['unexplained_pixels'], 8)
        self.assertEqual(scopes['redraw']['unexplained_pixels'], 6)
        self.assertEqual(scopes['all_visible']['unexplained_pixels'], 96)

    def test_metrics_do_not_mutate_labels_or_masks(self):
        inference, truth = _fixture(rich=True)
        before_inference, before_truth = deepcopy(inference), deepcopy(truth)
        report = evaluate_boundary_pair(inference, truth)
        np.testing.assert_array_equal(inference.evidence.labels, before_inference.evidence.labels)
        np.testing.assert_array_equal(truth.fully_opaque_masks['actor'], before_truth.fully_opaque_masks['actor'])
        json.dumps(report, allow_nan=False)

    def test_bad_mapping_masks_and_partition_fail_explicitly(self):
        inference, truth = _fixture(rich=True)
        inference.evidence.matrices[0, 0, 2] = 3
        with self.assertRaisesRegex(ValueError, 'mapping differs'):
            evaluate_boundary_pair(inference, truth)
        inference, truth = _fixture()
        with self.assertRaisesRegex(ValueError, 'boolean'):
            evaluate_boundary_pair(inference, truth, source_opaque={'actor': np.ones((8, 12), np.float32)})
        inference, truth = _fixture(rich=True)
        truth.target_alpha_mixture_masks['actor'][0, 1] = True
        with self.assertRaisesRegex(ValueError, 'partition'):
            evaluate_boundary_pair(inference, truth)

    def test_actual_boundary_suite_rich_truth_keeps_every_visible_contribution(self):
        from eval.boundary_fixture import make_boundary_suite

        for case in make_boundary_suite():
            with self.subTest(case=case.name):
                truth = case.truth.pair(0, 1)
                shape = case.observations.pair(0, 1).source.shape[:2]
                inference = SimpleNamespace(
                    candidate_indices=[], discovery=SimpleNamespace(hypotheses=[]),
                    evidence=SimpleNamespace(labels=np.full(shape, UNOBSERVED, np.int16),
                                             matrices=np.empty((0, 3, 3)), measured=np.empty(0, bool)))
                report = evaluate_boundary_pair(inference, truth)
                json.dumps(report, allow_nan=False)
                for name, layer in report['layers'].items():
                    scopes = layer['scopes']
                    visible = int(truth.target_visible_masks[name].sum())
                    self.assertEqual(scopes['all_visible']['unobserved_pixels'], visible)
                    self.assertEqual(scopes['opaque']['eligible_pixels'] + scopes['mixed']['eligible_pixels'], visible)
                    self.assertEqual(scopes['mutually_opaque']['eligible_pixels'] +
                                     scopes['target_opaque_source_hidden']['eligible_pixels'],
                                     scopes['opaque']['eligible_pixels'])
                    self.assertEqual(visible + scopes['occluded']['eligible_pixels'],
                                     scopes['raw_support']['eligible_pixels'])


if __name__ == '__main__':
    unittest.main()
