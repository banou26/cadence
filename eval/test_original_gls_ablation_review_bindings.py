"""Tiny actual-runner graphs; no full loader, frame arithmetic or video decode."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from eval import test_original_gls_ablation_trial as controls
from probes import original_gls_ablation_review_bindings as subject
from probes.accepted_context_stream import _plain
from probes.run_regression import atomic_json


class OriginalGLSReviewBindingsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = controls.OriginalGLSAblationTrialTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.bad_cases = {'coast-clean', 'platform-grain'}
        original = self.fixture.auditor

        def auditor(inputs, key, output):
            report = original(inputs, key, output)
            model = subject.model_contract(inputs['original_gls_cases'][key], key, inputs)
            source = subject.read(self.fixture.out/'source-preflight'/(key+'.json'))
            report.update(role='regression', fixture_kwargs=inputs['cases'][key][7]['fixture_kwargs'],
                source_replay=source['inherited_source_replay'],
                canonical_scope='original GLS ablation coefficients, no prior-state labels',
                original_gls_array_hashes=model['array_hashes'], original_gls_outside_known=model['outside_known'],
                original_gls_source_bindings=model['bindings'], candidate_received_only_identity_view=True)
            for variant in ('exports', 'previews'):
                for role, item in report[variant].items():
                    h, w = (52, 12) if role == 'comparison' else (4, 6)
                    item.update(height=h, width=w, codec='h264',
                        pixel_format='gbrp' if variant == 'exports' else 'yuv420p',
                        decoded_pixel_sha256='1'*64, decoded_pixels_exact=variant == 'exports')
                    if variant == 'exports':
                        item['input_pixel_sha256'] = '1'*64
                    else:
                        item.update(source_decoded_pixel_sha256='1'*64,
                            frame_count_preserved=True, timing_preserved=True)
            atomic_json(output/'report.json', report)
            return report

        self.fixture.execute(auditor=auditor)
        self.trial, self.inputs = self.fixture.out, self.fixture.inputs
        self.review = self.trial/'review'

    def bind(self):
        with patch.object(subject, 'NATIVE_PRODUCERS', frozenset({'eval/test_original_gls_ablation_trial.py'})):
            return subject.bind_trial(self.trial, subject.sha(self.trial/'report.json'), self.inputs)

    def publish_summary(self, report):
        path = self.review/'report.json'
        atomic_json(path, report)
        atomic_json(self.trial/'report.json', dict(report,
            review_report=dict(path=str(path), sha256=subject.sha(path))))

    def publish_case(self, key, report, *, changed_outputs=()):
        path = self.review/key/'report.json'
        atomic_json(path, report)
        summary = subject.read(self.review/'report.json')
        summary['cases'][key].update(report_sha256=subject.sha(path),
            applied_pixel_occurrences=report['applied_pixel_occurrences'],
            changed_pixel_occurrences=report['changed_pixel_occurrences'],
            reference_comparison=report['reference_comparison'], regression_detected=report['regression_detected'])
        for target in (path, *changed_outputs):
            summary['verified_output_bindings'][str(target)] = subject.sha(target)
        self.publish_summary(summary)

    def publish_marker(self, marker):
        marker_path = self.trial/'all-sources-frozen.json'
        atomic_json(marker_path, marker)
        audit_path = self.review/'audit-inputs-frozen.json'
        audit = subject.read(audit_path)
        audit['files'] = dict(marker['bindings'], **{str(marker_path): subject.sha(marker_path)})
        atomic_json(audit_path, audit)
        summary = subject.read(self.review/'report.json')
        summary['audit_inputs_sha256'] = subject.sha(audit_path)
        summary['input_bindings'] = dict(audit['files'], **{str(audit_path): subject.sha(audit_path)})
        self.publish_summary(summary)

    def test_complete_actual_runner_graph_with_quality_failures_is_immutable(self):
        pack = self.bind()
        self.assertEqual(pack['trial'], self.trial)
        self.assertEqual(pack['review'], self.review)
        self.assertEqual(set(pack['cases']), set(self.inputs['cases']))
        self.assertEqual(pack['summary']['regression_failed_cases'], ('coast-clean', 'platform-grain'))
        self.assertEqual(len(pack['outputs']), 1560)
        self.assertEqual(sum(path.endswith('.mp4') for path in pack['outputs']), 72)
        self.assertEqual(sum('/maps/' in path for path in pack['outputs']), 1452)
        self.assertTrue(pack['native_source_first_graph_authenticated'])
        self.assertFalse(pack['fresh_source_replay_performed'])
        self.assertFalse(pack['native_arithmetic_verified'])
        self.assertFalse(pack['decoded_media_verified'])
        self.assertIn(str(self.review/'audit-inputs-frozen.json'), pack['bindings'])
        self.assertIn(str(self.review/'report.json'), pack['bindings'])
        self.assertIn(str(self.trial/'report.json'), pack['bindings'])
        for key in pack['cases']:
            self.assertEqual(pack['case_paths'][key], self.review/key/'report.json')
            self.assertEqual(pack['reports'][key], pack['cases'][key][1])
            self.assertEqual(pack['source_preflights'][key], pack['sources'][key]['report'])
            self.assertEqual(pack['stage_contracts'][key], pack['models'][key])
        with self.assertRaises(TypeError):
            pack['summary']['policy']['selection'] = 'changed'
        with self.assertRaises(TypeError):
            pack['bindings']['new'] = '0'*64
        self.inputs['original_gls_cases']['coast-clean']['source_roster']['0'] = 'b'
        self.assertEqual(pack['models']['coast-clean']['source_roster']['0'], 'a')

    def test_wrong_top_pin_and_incomplete_status_refuse(self):
        with self.assertRaises(ValueError):
            subject.bind_trial(self.trial, '0'*64, self.inputs)
        top = subject.read(self.trial/'report.json')
        top['status'] = 'running'
        atomic_json(self.trial/'report.json', top)
        with self.assertRaisesRegex(ValueError, 'completed current'):
            self.bind()

    def test_top_body_mismatch_and_external_summary_role_refuse(self):
        path = self.trial/'report.json'
        original = subject.read(path)
        top = deepcopy(original)
        top['automatically_promoted'] = True
        atomic_json(path, top)
        with self.assertRaisesRegex(ValueError, 'differs from its bound review'):
            self.bind()
        external = self.fixture.root/'external-summary.json'
        external.write_bytes((self.review/'report.json').read_bytes())
        top = deepcopy(original)
        top['review_report'] = dict(path=str(external), sha256=subject.sha(external))
        atomic_json(path, top)
        with self.assertRaisesRegex(ValueError, 'own current review'):
            self.bind()

    def test_missing_final_case_and_extra_output_graph_entry_refuse(self):
        original = subject.read(self.review/'report.json')
        summary = deepcopy(original)
        del summary['cases']['platform-grain']
        self.publish_summary(summary)
        with self.assertRaises(ValueError):
            self.bind()
        summary = deepcopy(original)
        summary['verified_output_bindings'][str(self.trial/'noncase.bin')] = '0'*64
        self.publish_summary(summary)
        with self.assertRaisesRegex(ValueError, 'output graph'):
            self.bind()

    def test_missing_last_map_from_output_graph_refuses(self):
        summary = subject.read(self.review/'report.json')
        del summary['verified_output_bindings'][str(self.review/'platform-grain/maps/00120.npz')]
        self.publish_summary(summary)
        with self.assertRaisesRegex(ValueError, 'output graph'):
            self.bind()

    def test_source_marker_union_omission_refuses_even_when_rebound(self):
        marker = subject.read(self.trial/'all-sources-frozen.json')
        del marker['bindings'][str(self.trial/'source-preflight/platform-grain.json')]
        self.publish_marker(marker)
        with self.assertRaisesRegex(ValueError, 'source-marker binding union'):
            self.bind()

    def test_source_receipt_embedded_mismatch_and_wrong_model_refuse(self):
        marker = subject.read(self.trial/'all-sources-frozen.json')
        key = 'platform-grain'
        item = marker['cases'][key]
        path = Path(item['path'])
        body = subject.read(path)
        body['target_access'] = True
        atomic_json(path, body)
        item['sha256'] = subject.sha(path)
        marker['bindings'][str(path)] = subject.sha(path)
        self.publish_marker(marker)
        with self.assertRaisesRegex(ValueError, 'source receipt body'):
            self.bind()
        item['report'] = body
        body['target_access'] = False
        body['original_gls']['outside_known']['a'] = False
        atomic_json(path, body)
        item['sha256'] = subject.sha(path)
        marker['bindings'][str(path)] = subject.sha(path)
        self.publish_marker(marker)
        with self.assertRaisesRegex(ValueError, 'source receipt body'):
            self.bind()

    def test_audit_self_binding_must_be_present_only_in_final_input_union(self):
        summary = subject.read(self.review/'report.json')
        del summary['input_bindings'][str(self.review/'audit-inputs-frozen.json')]
        self.publish_summary(summary)
        with self.assertRaisesRegex(ValueError, 'also include the audit'):
            self.bind()

    def test_rebound_canonical_prior_state_or_changed_coefficients_refuse(self):
        key = 'coast-clean'
        path = self.review/key/'current-a.npz'
        original = {name: value.copy() for name, value in self.inputs['original_gls_cases'][key]['drawings']['a'].items()}
        for mode in ('state', 'alpha'):
            with self.subTest(mode=mode):
                fields = dict(original)
                if mode == 'state':
                    fields['state'] = np.ones((2, 3), np.uint8)
                else:
                    fields['alpha'] = np.full((2, 3), .25, np.float32)
                np.savez(path, **fields)
                report = subject.read(self.review/key/'report.json')
                report['canonical_files']['a']['sha256'] = subject.sha(path)
                self.publish_case(key, report, changed_outputs=(path,))
                with self.assertRaisesRegex(ValueError, 'canonical bytes'):
                    self.bind()

    def test_original_model_role_cannot_be_conditioned_stage(self):
        self.inputs['original_gls_cases']['coast-clean']['stage'] = 'conditioned_gls'
        with self.assertRaisesRegex(ValueError, 'original-GLS model'):
            self.bind()

    def test_wrong_video_source_clock_and_source_case_refuse(self):
        key = 'coast-clean'
        path = self.review/key/'report.json'
        original = subject.read(path)
        report = deepcopy(original)
        report['exports']['original']['frames'] = 121
        self.publish_case(key, report)
        with self.assertRaisesRegex(ValueError, 'rational clock'):
            self.bind()
        report = deepcopy(original)
        report['previews']['comparison']['source'] = str(self.review/'desk-clean/comparison-rgb8.mp4')
        self.publish_case(key, report)
        with self.assertRaisesRegex(ValueError, 'own current RGB8'):
            self.bind()

    def test_false_quality_summary_and_inconsistent_case_totals_refuse(self):
        summary = subject.read(self.review/'report.json')
        summary['regression_failed_cases'] = []
        self.publish_summary(summary)
        with self.assertRaisesRegex(ValueError, 'quality failures'):
            self.bind()
        key = 'coast-clean'
        report = subject.read(self.review/key/'report.json')
        report['applied_pixel_occurrences'] = 95
        self.publish_case(key, report)
        with self.assertRaisesRegex(ValueError, 'aggregation'):
            self.bind()

    def test_producer_snapshot_extra_or_changed_bytes_refuse(self):
        path = self.trial/'producers/extra.py'
        path.write_bytes(b'extra temporary file')
        with self.assertRaisesRegex(ValueError, 'snapshot roster'):
            self.bind()
        path.unlink()
        path = self.trial/'producers/eval/test_original_gls_ablation_trial.py'
        path.write_bytes(b'changed temporary producer copy')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.bind()

    def test_bound_native_media_and_input_mutations_refuse(self):
        path = self.review/'platform-grain/result-preview.mp4'
        original = path.read_bytes()
        path.write_bytes(b'changed current media')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.bind()
        path.write_bytes(original)
        self.fixture.source.write_bytes(b'changed accepted inputs')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.bind()


if __name__ == '__main__':
    unittest.main()
