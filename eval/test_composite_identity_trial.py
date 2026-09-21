import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval.test_accepted_context_stream import resources
from eval.test_composite_identity_audit import controlled_pairs, identity
from probes.audit_regression import CASE_KEYS
from probes import run_composite_identity_trial as trial


def case_report(nonzero=0):
    return dict(status='complete', baseline_comparison={}, reference_comparison={},
        regression_detected=False, regression_reasons=[], full_render_supported=False,
        worst=dict(maximum=nonzero), added_pixel_occurrences=7, added_nonzero_error=nonzero,
        added_max_error=nonzero, added_exactness_failed=nonzero != 0,
        added_source_anchor_occurrences=2, added_intermediate_occurrences=5)


class CompositeIdentityTrialTests(unittest.TestCase):
    def test_complete_pack_accounting_and_flags_are_mandatory(self):
        reports = {key: case_report() for key in CASE_KEYS}
        self.assertEqual(trial.completion_failures(reports), ([], []))
        reports['platform-grain'] = case_report(1)
        self.assertEqual(trial.completion_failures(reports), ([], ['platform-grain']))
        reports['platform-grain']['added_exactness_failed'] = False
        with self.assertRaises(ValueError):
            trial.completion_failures(reports)
        reports['platform-grain'] = case_report()
        reports['platform-grain']['added_intermediate_occurrences'] = 0
        with self.assertRaises(ValueError):
            trial.completion_failures(reports)
        del reports['platform-grain']
        with self.assertRaises(ValueError):
            trial.completion_failures(reports)

    def test_candidate_matches_restricted_primitive_and_has_no_captured_target(self):
        with TemporaryDirectory() as directory:
            data = resources(Path(directory), clean=False)
            for index, (_frame, packet) in enumerate(controlled_pairs(data)):
                if index > 5:
                    break
                actual, expected = trial.identity_candidate(packet), identity(packet)
                for name in ('image', 'supported', 'applied'):
                    self.assertEqual(getattr(actual, name).tobytes(), getattr(expected, name).tobytes())
        self.assertFalse(trial.identity_candidate.__code__.co_freevars)

    def test_existing_output_bad_workers_and_missing_v25_fail_before_sources(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            with patch.object(trial, 'load_trial_inputs', side_effect=AssertionError('no input load')):
                for output, workers in ((path, 2), (path/'fresh', 0), (path/'fresh', True)):
                    with self.assertRaises(ValueError):
                        trial.run(SimpleNamespace(out=output, workers=workers))
            inputs = dict(cases={key: () for key in CASE_KEYS}, references={})
            with patch.object(trial, 'load_trial_inputs', return_value=inputs), \
                    patch.object(trial, 'freeze_producers', side_effect=AssertionError('no freeze')):
                with self.assertRaises(ValueError):
                    trial.run(SimpleNamespace(out=path/'fresh', workers=2))
            self.assertFalse((path/'fresh').exists())
            with patch.object(trial, 'prepare_trial_case', side_effect=AssertionError('no sources')):
                with self.assertRaises(ValueError):
                    trial.audit_case(('entry-clean', (), {}, {}, {}, path/'case', 'c'*64))

    def exercise(self, root, *, bad_case=None, ordinary=False, failure=None):
        output = root/'trial'
        source = root/'source.bin'
        source.write_bytes(b'bound original evidence')
        inputs = dict(cases={key: () for key in CASE_KEYS}, opaque_cases={key: {} for key in CASE_KEYS},
            references={stage: {key: (stage, key) for key in CASE_KEYS}
                for stage in ('v16', 'v21', 'v23', 'v24', 'v25')},
            reference_bindings={}, bindings={str(source): trial.sha(source)},
            producers={'inherited.py': 'a'*64}, corpus_sha256='c'*64)
        events, files = [], {}
        json_write = trial.atomic_json

        def workers(function, tasks, count):
            self.assertEqual(count, 2)
            self.assertEqual({task[0] for task in tasks}, set(CASE_KEYS))
            self.assertEqual(len(tasks), 12)
            result = {}
            if function is trial.source_preflight:
                for index, (key, _row, _opaque, directory) in enumerate(tasks):
                    self.assertFalse((output/'all-sources-replayed.json').exists())
                    path = Path(directory)/(key+'.json')
                    report = dict(status='complete_source_only_replay', key=key)
                    json_write(path, report, exclusive=True)
                    result[key] = dict(path=str(path), sha256=trial.sha(path), report=report)
                    events.append(('source', key))
                    if failure == 'source' and index == 3:
                        raise ValueError('source worker failure')
                return result
            self.assertIs(function, trial.audit_case)
            self.assertEqual(sum(event[0] == 'source' for event in events), 12)
            marker = json.loads((output/'all-sources-replayed.json').read_text())
            self.assertEqual(set(marker['cases']), set(CASE_KEYS))
            self.assertEqual(marker['original_replay_occurrences'], 5880)
            self.assertTrue((output/'review/audit-inputs-frozen.json').is_file())
            for index, task in enumerate(tasks):
                key, directory = task[0], Path(task[-2])
                self.assertEqual(set(task[3]), {'v16', 'v21', 'v23', 'v24', 'v25'})
                directory.mkdir()
                report = case_report(int(key == bad_case and not ordinary))
                if key == bad_case and ordinary:
                    report.update(regression_detected=True, regression_reasons=['controlled ordinary regression'])
                json_write(directory/'report.json', report, exclusive=True)
                bound = {str(directory/'report.json'): trial.sha(directory/'report.json')}
                for role in ('original', 'result', 'comparison'):
                    for kind in ('rgb8', 'preview'):
                        path = directory/(role+'-'+kind+'.mp4')
                        path.write_bytes(b'unit orchestration, not native video')
                        bound[str(path)] = trial.sha(path)
                files[key], result[key] = bound, report
                events.append(('audit', key))
                if failure == 'audit' and index == 3:
                    raise ValueError('audit worker failure')
            return result

        def closure(directory, report, *, video_requested):
            self.assertIs(video_requested, True)
            self.assertEqual(sum(event[0] == 'audit' for event in events), 12)
            events.append(('exports', directory.name))
            if failure == 'late_input' and sum(e[0] == 'exports' for e in events) == 12:
                source.write_bytes(b'changed input after all workers')
            return files[directory.name]

        def producers(directory, expected):
            self.assertEqual(expected, inputs['producers'])
            events.append(('producer_check', len(files)))

        def write(path, value, **kwargs):
            if Path(path) == output/'review/report.json':
                self.assertEqual(sum(event[0] == 'exports' for event in events), 12)
                self.assertIn(('producer_check', 12), events)
                events.append(('complete', None))
            return json_write(path, value, **kwargs)

        error = None
        with patch.object(trial, 'load_trial_inputs', return_value=inputs), \
                patch.object(trial, 'freeze_producers', return_value=inputs['producers']), \
                patch.object(trial, 'verify_producers', side_effect=producers), \
                patch.object(trial, '_parallel', side_effect=workers), \
                patch.object(trial, 'verify_case_outputs', side_effect=closure), \
                patch.object(trial, 'atomic_json', side_effect=write):
            try:
                trial.run(SimpleNamespace(out=output, workers=2))
            except (ValueError, RuntimeError) as caught:
                error = caught
        return output, events, files, error

    def test_success_and_clean_or_grain_quality_failures_all_finish12_and72(self):
        cases = ((None, False), ('coast-clean', False), ('platform-grain', False),
                 ('coast-clean', True), ('platform-grain', True))
        for bad_case, ordinary in cases:
            with self.subTest(bad_case=bad_case, ordinary=ordinary), TemporaryDirectory() as temporary:
                output, events, files, error = self.exercise(Path(temporary), bad_case=bad_case, ordinary=ordinary)
                if bad_case is None:
                    self.assertIsNone(error)
                else:
                    self.assertIsInstance(error, RuntimeError)
                report = json.loads((output/'review/report.json').read_text())
                self.assertEqual(report['status'], 'complete')
                self.assertEqual(set(report['cases']), set(CASE_KEYS))
                self.assertEqual(report['cases_with_nonexact_additions'], [] if bad_case is None or ordinary else [bad_case])
                self.assertEqual(report['cases_with_regressions'], [bad_case] if ordinary else [])
                self.assertEqual(sum(path.endswith('.mp4') for row in files.values() for path in row), 72)
                self.assertIn(('complete', None), events)

    def test_integrity_failures_cannot_publish_global_completion(self):
        for failure in ('source', 'audit', 'late_input'):
            with self.subTest(failure=failure), TemporaryDirectory() as temporary:
                output, events, _, error = self.exercise(Path(temporary), failure=failure)
                self.assertIsInstance(error, ValueError)
                self.assertFalse((output/'review/report.json').exists())
                self.assertNotIn(('complete', None), events)
                if failure == 'source':
                    self.assertFalse((output/'all-sources-replayed.json').exists())
                    self.assertFalse(any(e[0] == 'audit' for e in events))


if __name__ == '__main__':
    unittest.main()
