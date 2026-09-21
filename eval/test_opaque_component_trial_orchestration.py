"""Outer trial ordering and failure closure, without sources or native video."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probes import run_opaque_component_trial as trial
from probes.audit_regression import CASE_KEYS


class OpaqueTrialOrchestrationTests(unittest.TestCase):
    def exercise(self, base, *, quality_failure=False, worker_failure=None,
                 mutate_final_input=False):
        output = base/'trial'
        initial = base/'accepted-source.bin'
        initial.write_bytes(b'bound original evidence')
        initial_hash = trial.sha(initial)
        events, closure_files = [], {}
        inputs = dict(cases={key: () for key in CASE_KEYS},
            opaque_cases={key: {} for key in CASE_KEYS},
            references={stage: {key: {} for key in CASE_KEYS} for stage in ('v16', 'v21', 'v23', 'v24')},
            reference_bindings={}, bindings={str(initial): initial_hash},
            producers={'probes/inherited.py': 'a'*64}, corpus_sha256='c'*64)
        original_verify = trial.verify_files
        original_completion = trial.completion_failures
        original_json = trial.atomic_json

        def workers(function, tasks, count):
            self.assertEqual(count, 2)
            self.assertEqual({task[0] for task in tasks}, set(CASE_KEYS))
            self.assertEqual(len(tasks), 12)
            if function is trial.source_preflight:
                events.append('source_pool_started')
                reports = {}
                for index, (key, _, _, directory) in enumerate(tasks):
                    self.assertFalse((output/'all-sources-replayed.json').exists())
                    path = Path(directory)/(key+'.json')
                    original_json(path, dict(status='complete_source_only_replay', key=key), exclusive=True)
                    reports[key] = dict(path=str(path), sha256=trial.sha(path), report=dict(key=key))
                    events.append(('source_finished', key))
                    if worker_failure == 'source' and index == 3:
                        raise ValueError('structural source worker failure')
                events.append('source_pool_finished')
                return reports
            self.assertIs(function, trial.audit_case)
            self.assertEqual(sum(isinstance(e, tuple) and e[0] == 'source_finished' for e in events), 12)
            self.assertIn('source_pool_finished', events)
            marker = json.loads((output/'all-sources-replayed.json').read_text())
            self.assertEqual(marker['status'], 'complete_before_any_query')
            self.assertEqual(set(marker['cases']), set(CASE_KEYS))
            self.assertEqual(marker['original_replay_occurrences'], 5880)
            self.assertIn('producer_check_after_source', events)
            self.assertTrue((output/'review/audit-inputs-frozen.json').exists())
            events.append('audit_pool_started')
            reports = {}
            for index, task in enumerate(tasks):
                key, directory = task[0], Path(task[-2])
                directory.mkdir()
                failed = quality_failure and index == 0
                report = dict(status='complete', baseline_comparison={}, reference_comparison={},
                    regression_detected=False, regression_reasons=[], full_render_supported=False,
                    worst=dict(maximum=1 if failed else 0), added_pixel_occurrences=7,
                    added_nonzero_error=int(failed), added_max_error=int(failed),
                    added_exactness_failed=failed, added_source_anchor_occurrences=2,
                    added_intermediate_occurrences=5)
                original_json(directory/'report.json', report, exclusive=True)
                files = {str(directory/'report.json'): trial.sha(directory/'report.json')}
                for role in ('original', 'result', 'comparison'):
                    for kind in ('rgb8', 'preview'):
                        path = directory/(role+'-'+kind+'.mp4')
                        path.write_bytes(b'orchestration fixture, not real video')
                        files[str(path)] = trial.sha(path)
                closure_files[key] = files
                reports[key] = report
                events.append(('audit_finished', key))
                if worker_failure == 'audit' and index == 3:
                    raise ValueError('structural audit worker failure')
            events.append('audit_pool_finished')
            return reports

        def video_closure(directory, report, *, video_requested):
            self.assertIs(video_requested, True)
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(sum(isinstance(e, tuple) and e[0] == 'audit_finished' for e in events), 12)
            key = Path(directory).name
            events.append(('video_closure_checked', key))
            files = closure_files[key]
            self.assertEqual(sum(path.endswith('.mp4') for path in files), 6)
            if mutate_final_input and sum(isinstance(e, tuple) and e[0] == 'video_closure_checked' for e in events) == 12:
                initial.write_bytes(b'mutated after all worker outputs')
            return files

        def verify_files(files):
            if 'audit_pool_finished' in events:
                events.append('final_input_check' if str(initial) in files else 'final_output_check')
            original_verify(files)

        def producers(directory, expected):
            self.assertEqual(expected, inputs['producers'])
            events.append('producer_check_final' if 'audit_pool_finished' in events else 'producer_check_after_source')

        def completion(reports):
            self.assertEqual(sum(isinstance(e, tuple) and e[0] == 'video_closure_checked' for e in events), 12)
            for event in ('final_input_check', 'final_output_check', 'producer_check_final'):
                self.assertIn(event, events)
            events.append('quality_status_computed')
            return original_completion(reports)

        def atomic_json(path, value, **kwargs):
            if Path(path) == output/'review/report.json':
                events.append('top_complete_report_written')
            return original_json(path, value, **kwargs)

        error = None
        with patch.object(trial, 'load_trial_inputs', return_value=inputs), \
                patch.object(trial, 'freeze_producers', return_value=inputs['producers']), \
                patch.object(trial, 'verify_producers', side_effect=producers), \
                patch.object(trial, '_parallel', side_effect=workers), \
                patch.object(trial, 'verify_case_outputs', side_effect=video_closure), \
                patch.object(trial, 'verify_files', side_effect=verify_files), \
                patch.object(trial, 'completion_failures', side_effect=completion), \
                patch.object(trial, 'atomic_json', side_effect=atomic_json):
            try:
                trial.run(SimpleNamespace(out=output, workers=2))
            except (RuntimeError, ValueError) as caught:
                error = caught
        return output, events, closure_files, error

    def test_quality_failure_finishes_all12_and72_closures_before_raising(self):
        with TemporaryDirectory() as temporary:
            output, events, files, error = self.exercise(Path(temporary), quality_failure=True)
            self.assertIsInstance(error, RuntimeError)
            self.assertIn('failed quality checks', str(error))
            report = json.loads((output/'review/report.json').read_text())
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(set(report['cases']), set(CASE_KEYS))
            self.assertEqual(len(report['cases_with_nonexact_additions']), 1)
            self.assertEqual(sum(path.endswith('.mp4') for row in files.values() for path in row), 72)
            self.assertLess(events.index('source_pool_finished'), events.index('audit_pool_started'))
            self.assertLess(events.index('producer_check_final'), events.index('quality_status_computed'))
            self.assertLess(events.index('quality_status_computed'), events.index('top_complete_report_written'))

    def test_structural_worker_failure_never_writes_successful_top_report(self):
        for phase in ('source', 'audit'):
            with self.subTest(phase=phase), TemporaryDirectory() as temporary:
                output, events, _, error = self.exercise(Path(temporary), worker_failure=phase)
                self.assertIsInstance(error, ValueError)
                self.assertIn('structural '+phase+' worker failure', str(error))
                self.assertFalse((output/'review/report.json').exists())
                self.assertNotIn('top_complete_report_written', events)
                if phase == 'source':
                    self.assertFalse((output/'all-sources-replayed.json').exists())
                    self.assertNotIn('audit_pool_started', events)

    def test_final_input_mutation_fails_closed_after_all_outputs(self):
        with TemporaryDirectory() as temporary:
            output, events, _, error = self.exercise(Path(temporary), mutate_final_input=True)
            self.assertIsInstance(error, ValueError)
            self.assertEqual(sum(isinstance(e, tuple) and e[0] == 'video_closure_checked' for e in events), 12)
            self.assertIn('final_input_check', events)
            self.assertNotIn('quality_status_computed', events)
            self.assertFalse((output/'review/report.json').exists())

    def test_success_requires_the_same_all12_global_closure(self):
        with TemporaryDirectory() as temporary:
            output, events, _, error = self.exercise(Path(temporary))
            self.assertIsNone(error)
            report = json.loads((output/'review/report.json').read_text())
            self.assertEqual(report['cases_with_regressions'], [])
            self.assertEqual(report['cases_with_nonexact_additions'], [])
            self.assertIn('producer_check_final', events)


if __name__ == '__main__':
    unittest.main()
