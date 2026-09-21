"""Isolated adapter graph and delegation controls; no actual core review."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probes import review_paired_mean_trial_launch_v2 as subject
from probes.run_regression import atomic_json


class ReviewLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.trial = self.root/'trial'; self.trial.mkdir()
        self.pins, self.input_review = self.root/'pins.json', self.root/'input-review.json'
        self.sentinel, self.oracle = self.root/'sentinel.json', self.root/'oracle.py'
        for path in (self.pins, self.input_review, self.sentinel, self.trial/'report.json'):
            atomic_json(path, {'synthetic': path.name})
        self.oracle.write_bytes(b'# isolated oracle fixture, never imported\n')
        self.bound = {str(path): subject.sha(path) for path in
            (self.pins, self.input_review, self.sentinel, self.oracle, self.trial/'report.json')}
        self.args = SimpleNamespace(out=self.root/'review-launch', trial=self.trial,
            trial_sha256=subject.sha(self.trial/'report.json'), pins=self.pins,
            oracle_sha256=subject.sha(self.oracle), input_readiness=self.input_review,
            input_readiness_sha256=subject.sha(self.input_review))
        self.inputs = dict(bindings=dict(self.bound), sentinel_object={'must_remain': 'exact'})
        self.original_inputs = deepcopy(self.inputs)
        self.loader_calls, self.core_calls = [], []
        self.fault = None

    def loader(self, pins, *, readiness_path, readiness_sha256):
        self.loader_calls.append((pins, readiness_path, readiness_sha256))
        self.assertEqual(pins, subject.read(self.pins))
        self.assertEqual(readiness_path, self.input_review)
        self.assertEqual(readiness_sha256, self.args.input_readiness_sha256)
        return self.inputs

    def core(self, args, *, input_loader):
        self.core_calls.append(args)
        self.assertEqual(args.out, self.args.out/'core')
        self.assertTrue((self.args.out/'launch-inputs-frozen.json').exists())
        self.assertFalse(args.out.exists())
        result = input_loader(subject.read(args.pins))
        self.assertIs(result, self.inputs)
        self.assertEqual(result, self.original_inputs)
        args.out.mkdir()
        frozen_path = args.out/'inputs-frozen.json'
        atomic_json(frozen_path, dict(status='all24_native_cases_bound_before_independent_replay',
            trial=str(self.trial), trial_report_sha256=args.trial_sha256, bindings=dict(self.bound),
            accepted_input_loader_calls=1, source_archive_all12_independent_proof_required=True))
        bindings = dict(self.bound, **{str(frozen_path): subject.sha(frozen_path)})
        cases, failures = {}, {}
        for name in subject.core.POLICIES:
            cases[name], failures[name] = {}, []
            for key in sorted(subject.core.CASES):
                bad = key == 'coast-grain' and name == 'conservative'
                path = args.out/(key+'-'+name+'.json')
                value = dict(key=key, policy=name, added_pixel_occurrences=10,
                    added_nonzero_error=2, added_bad=int(bad), baseline_comparison={'current_unknown': 3},
                    regression_detected=bad)
                atomic_json(path, value)
                bindings[str(path)] = subject.sha(path)
                cases[name][key] = dict(path=str(path), sha256=subject.sha(path), added_pixels=10,
                    added_nonzero=2, added_bad=int(bad), current_unknown=3, regression_detected=bad)
                if bad: failures[name].append(key)
        report = dict(status='complete_independent_two_policy_native_mean_review',
            trial=str(self.trial), trial_report_sha256=args.trial_sha256,
            full_float32_frames_verified=2904, error_support_maps_verified=2904,
            native_videos_verified=144, accepted_v26_case_replays=12,
            all_bound_files_unchanged=True, artifact_free_claim=False,
            cases=cases, cases_with_regressions=failures, bindings=bindings)
        if self.fault == 'incomplete': report['status'] = 'running'
        if self.fault == 'missing_case': del report['cases']['permissive']['platform-grain']
        if self.fault == 'wrong_trial': report['trial'] = str(self.root/'old-trial')
        if self.fault == 'wrong_case_path':
            report['cases']['permissive']['platform-grain']['path'] = report['cases']['conservative']['platform-grain']['path']
        if self.fault == 'unreported_extra_binding':
            extra = self.root/'unreported.json'; atomic_json(extra, {'unreported': True})
            report['bindings'][str(extra)] = subject.sha(extra)
        atomic_json(args.out/'report.json', report)
        if self.fault == 'return_mismatch': report = dict(report, native_videos_verified=1)
        if self.fault == 'final_input_change': atomic_json(self.sentinel, {'changed': True})
        if self.fault == 'late_exception': raise ValueError('synthetic late core exception')
        return report

    def run_adapter(self):
        with patch.object(subject.core, 'ORACLE', self.oracle):
            return subject.run(self.args, core_runner=self.core, native_loader=self.loader,
                readiness_loader=lambda: {str(self.sentinel): self.bound[str(self.sentinel)]})

    def test_exact_native_input_identity_single_load_and_separate_final_evidence(self):
        report = self.run_adapter()
        self.assertEqual((len(self.core_calls), len(self.loader_calls)), (1, 1))
        self.assertEqual(self.inputs, self.original_inputs)
        self.assertFalse(report['native_input_loader_result_modified'])
        self.assertTrue(report['wrapper_did_not_execute_an_extra_input_load'])
        self.assertEqual(report['cases_with_regressions']['conservative'], ['coast-grain'])
        frozen = subject.read(self.args.out/'core/inputs-frozen.json')
        self.assertEqual(frozen['bindings'], self.bound)
        self.assertNotIn(str(self.args.out/'launch-inputs-frozen.json'), frozen['bindings'])
        self.assertIn(str(self.args.out/'launch-inputs-frozen.json'), report['bindings'])
        self.assertEqual(subject.read(self.args.out/'report.json'), report)
        subject.verify_files(report['bindings'])

    def test_wrong_initial_input_readiness_pin_refuses_before_core_and_output(self):
        self.args.input_readiness_sha256 = '0'*64
        with self.assertRaisesRegex(ValueError, 'bound file changed'): self.run_adapter()
        self.assertFalse(self.core_calls)
        self.assertFalse(self.args.out.exists())

    def test_incomplete_wrong_or_missing_core_case_never_publishes_adapter(self):
        for fault in ('incomplete', 'missing_case', 'wrong_trial', 'wrong_case_path', 'return_mismatch'):
            with self.subTest(fault=fault):
                self.fault = fault; self.args.out = self.root/('out-'+fault)
                with self.assertRaises(ValueError): self.run_adapter()
                self.assertTrue((self.args.out/'core/report.json').exists())
                self.assertFalse((self.args.out/'report.json').exists())

    def test_extra_core_graph_binding_refuses_instead_of_being_silently_merged(self):
        self.fault = 'unreported_extra_binding'
        with self.assertRaisesRegex(ValueError, 'core review closure'): self.run_adapter()
        self.assertFalse((self.args.out/'report.json').exists())

    def test_final_bound_input_change_refuses_after_complete_core(self):
        self.fault = 'final_input_change'
        with self.assertRaisesRegex(ValueError, 'bound file changed'): self.run_adapter()
        self.assertTrue((self.args.out/'core/report.json').exists())
        self.assertFalse((self.args.out/'report.json').exists())

    def test_late_core_exception_keeps_partial_evidence_without_adapter_success(self):
        self.fault = 'late_exception'
        with self.assertRaisesRegex(ValueError, 'late core exception'): self.run_adapter()
        self.assertTrue((self.args.out/'launch-inputs-frozen.json').exists())
        self.assertTrue((self.args.out/'core/report.json').exists())
        self.assertFalse((self.args.out/'report.json').exists())

    def test_existing_output_is_never_overwritten(self):
        self.args.out.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh independent'): self.run_adapter()
        self.assertFalse(self.core_calls)


class ReadinessTests(unittest.TestCase):
    def test_actual_readiness_metadata_and_snapshots_only(self):
        bound = subject.readiness_bindings()
        self.assertEqual(bound[str(subject.OUTER)], subject.OUTER_SHA)
        self.assertEqual(bound[str(subject.NATIVE_REVIEW)], subject.NATIVE_REVIEW_SHA)
        self.assertEqual(bound[str(subject.PERMANENT)], subject.PERMANENT_SHA)
        self.assertEqual(bound[str(subject.ROOT/'probes/review_paired_mean_trial.py')], subject.CORE_SHA)

    def test_changed_literal_parent_pin_refuses(self):
        with patch.object(subject, 'OUTER_SHA', '0'*64):
            with self.assertRaisesRegex(ValueError, 'bound file changed'): subject.readiness_bindings()


if __name__ == '__main__':
    unittest.main()
