from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probes import run_paired_mean_trial as subject
from probes.run_regression import atomic_json


SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')


class PairedMeanTrialTests(unittest.TestCase):
    """Real disk/closure orchestration, stubbed numerical stages, no actual corpus."""

    def setUp(self):
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root/'trial'
        self.pins = self.root/'pins.json'; atomic_json(self.pins, {'synthetic': True})
        self.source = self.root/'source.json'; atomic_json(self.source, {'synthetic': True})
        keys = sorted(scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain'))
        self.inputs = dict(cases={key: [None]*7+[dict(screen_shape=[4, 7], local_shape=[2, 3])]
            for key in keys}, populations={key: (None, {'groups': []}) for key in keys},
            references={stage: {} for stage in ('v16', 'v21', 'v23', 'v24', 'v25', 'v26')},
            reference_bindings={}, policies=dict(conservative={'threshold': .5}, permissive={'threshold': .7}),
            bindings={str(self.source): subject.sha(self.source)}, producers={}, corpus_sha256='1'*64)
        self.events = []

    def loader(self, pins):
        self.assertEqual(pins, {'synthetic': True})
        self.events.append(('loader',))
        return self.inputs

    def preflight(self, inputs, key, output):
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.events.append(('preflight', key))
        results = {}
        for name in subject.POLICIES:
            root = output/name; directory = root/'membership'; directory.mkdir(parents=True)
            decision_path = root/'decisions.json'
            decision = dict(status='complete_fixed_source_decisions', key=key,
                detail=dict(threshold=inputs['policies'][name]['threshold']), native_target_access=False,
                decisions={str(i): [] for i in range(121)})
            atomic_json(decision_path, decision)
            decision_item = dict(path=str(decision_path), sha256=subject.sha(decision_path), report=decision)
            frames, outputs = [], {}
            for i in range(121):
                path = directory/f'{i:05d}.json'; array = directory/f'{i:05d}.npz'
                array.write_bytes(b'synthetic stage array; payload is deliberately not decoded here')
                detail = dict(output_index=i, selected_occurrences=0,
                    archive=dict(path=array.name, sha256=subject.sha(array)))
                atomic_json(path, detail)
                frames.append(dict(output_index=i, path=path.name, sha256=subject.sha(path), selected_occurrences=0))
                outputs[str(path)] = subject.sha(path); outputs[str(array)] = subject.sha(array)
            report = dict(status='complete_paired_mean_membership_archive', key=key,
                native_target_access=False, decisions=decision_item, frames=frames,
                membership=dict(status='complete_source_context_membership_join', frames=121,
                    original_fingerprints_verified=49),
                input_bindings={str(decision_path): decision_item['sha256'], **inputs['bindings']},
                output_bindings=outputs)
            path = directory/'report.json'; atomic_json(path, report)
            results[name] = dict(path=str(path), sha256=subject.sha(path), report=report)
        return results

    def auditor(self, inputs, key, name, item, output, bindings):
        self.assertEqual(sum(event[0] == 'preflight' for event in self.events), 12)
        self.assertTrue((self.out/'both-policies-all-memberships-frozen.json').exists())
        self.assertEqual(set(subject.read(self.out/'both-policies-all-memberships-frozen.json')['cases']),
            set(self.inputs['cases']))
        self.assertEqual(item['report']['decisions']['report']['detail']['threshold'],
            inputs['policies'][name]['threshold'])
        subject.verify_files(bindings)
        self.events.append(('audit', name, key))
        output.mkdir()
        # Focused stage/auditor suites exercise RGB, maps and real codec contract.
        report = dict(status='complete', added_pixel_occurrences=3, added_nonzero_error=1,
            added_bad=1 if name == 'conservative' and key == 'coast-grain' else 0,
            full_render_supported=False)
        atomic_json(output/'report.json', report)
        atomic_json(output/'membership-replay.json', dict(frames=121,
            saved_source_membership_matched=True, membership_report_sha256=item['sha256']))
        return report

    def verify_outputs(self, path, report, *, video_requested):
        self.assertTrue(video_requested)
        self.assertEqual(subject.read(path/'report.json'), report)
        return {str(path/'report.json'): subject.sha(path/'report.json')}

    def execute(self, **changes):
        with patch.object(subject, 'NEW_PRODUCERS', set()), \
                patch.object(subject, 'verify_case_outputs', side_effect=self.verify_outputs), \
                patch.object(subject, 'completion_failures',
                    side_effect=lambda reports: [key for key, r in reports.items() if r['added_bad']]):
            return subject.run(SimpleNamespace(out=self.out, pins=self.pins), input_loader=self.loader,
                preflight=changes.get('preflight', self.preflight), auditor=changes.get('auditor', self.auditor))

    def test_both_all12_preflights_before_any_native_and_failure_does_not_skip_other_policy(self):
        report = self.execute()
        self.assertEqual(self.events[0], ('loader',))
        self.assertEqual(sum(event[0] == 'loader' for event in self.events), 1)
        self.assertEqual(len(self.events), 37)
        self.assertEqual(report['cases_with_regressions'], dict(conservative=['coast-grain'], permissive=[]))
        self.assertEqual(report['native_frames'], 2904)
        self.assertEqual(report['native_videos'], 144)
        self.assertTrue(report['independent_native_review_pending'])
        self.assertEqual(subject.read(self.out/'report.json'), report)

    def test_missing_second_policy_refuses_before_target(self):
        def missing(*args):
            result = self.preflight(*args); del result['permissive']; return result
        with self.assertRaises(ValueError): self.execute(preflight=missing)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.assertFalse((self.out/'report.json').exists())

    def test_disk_receipt_must_equal_returned_report(self):
        def changed(*args):
            result = self.preflight(*args)
            result['conservative']['report']['key'] = 'wrong-clean'
            return result
        with self.assertRaises(ValueError): self.execute(preflight=changed)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))

    def test_last_frame_membership_archive_change_refuses_before_target(self):
        def changed(*args):
            result = self.preflight(*args)
            path = Path(result['permissive']['path']).parent/'00120.npz'
            path.write_bytes(b'changed')
            return result
        with self.assertRaises(ValueError): self.execute(preflight=changed)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))

    def test_source_policy_cannot_change_during_preflight(self):
        def changed(inputs, *args):
            inputs['policies']['conservative']['threshold'] = .6
            return self.preflight(inputs, *args)
        with self.assertRaises(ValueError): self.execute(preflight=changed)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))

    def test_source_policy_cannot_change_after_first_native_case(self):
        def changed(inputs, *args):
            result = self.auditor(inputs, *args)
            inputs['policies']['permissive']['threshold'] = .9
            return result
        with self.assertRaises(ValueError): self.execute(auditor=changed)
        self.assertEqual(sum(event[0] == 'audit' for event in self.events), 1)
        self.assertFalse((self.out/'report.json').exists())

    def test_last_native_case_cannot_mutate_policy_and_escape_completion_guard(self):
        def changed(inputs, key, name, *args):
            result = self.auditor(inputs, key, name, *args)
            if name == 'permissive' and key == sorted(inputs['cases'])[-1]:
                inputs['policies']['permissive']['threshold'] = .9
            return result
        with self.assertRaises(ValueError): self.execute(auditor=changed)
        self.assertEqual(sum(event[0] == 'audit' for event in self.events), 24)
        self.assertFalse((self.out/'report.json').exists())

    def test_incomplete_or_wrong_membership_replay_receipt_refuses(self):
        def changed(inputs, key, name, item, output, bindings):
            result = self.auditor(inputs, key, name, item, output, bindings)
            atomic_json(output/'membership-replay.json', dict(frames=120,
                saved_source_membership_matched=True, membership_report_sha256='0'*64))
            return result
        with self.assertRaises(ValueError): self.execute(auditor=changed)
        self.assertFalse((self.out/'report.json').exists())

    def test_resource_refusal_happens_before_source_or_target(self):
        with patch.object(subject, 'MAX_MEMORY', 1), self.assertRaises(ValueError): self.execute()
        self.assertEqual(self.events, [('loader',)])
        self.assertFalse(self.out.exists())

    def test_source_binding_mutation_after_native_prevents_completion(self):
        def changed(*args):
            result = self.auditor(*args)
            self.source.write_bytes(b'changed after target')
            return result
        with self.assertRaises(ValueError): self.execute(auditor=changed)
        self.assertFalse((self.out/'report.json').exists())

    def test_same_thresholds_are_allowed_but_missing_or_reversed_policies_refuse(self):
        baseline = deepcopy(self.inputs['policies'])
        for fault in ('reversed', 'missing'):
            self.inputs['policies'] = deepcopy(baseline)
            if fault == 'reversed': self.inputs['policies']['conservative']['threshold'] = .8
            else: del self.inputs['policies']['permissive']
            with self.subTest(fault=fault), self.assertRaises(ValueError): self.execute()
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
