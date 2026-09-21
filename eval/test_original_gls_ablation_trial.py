"""Tiny disk orchestration controls; no accepted loader, native render or codec."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_original_gls_ablation_inputs import arrays
from probes import run_original_gls_ablation as subject
from probes.audit_regression import combined_regression_status, pair_counts
from probes.run_regression import atomic_json, specs


class OriginalGLSAblationTrialTests(unittest.TestCase):
    """Keep runner gates and artifact hashing real; inject only tiny workers."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root/'trial'
        self.source = self.root/'accepted-input.json'
        atomic_json(self.source, {'synthetic': True})
        self.expected_policy = deepcopy(subject.POLICY)
        self.events = []
        self.bad_cases = set()
        self.inputs = dict(cases={}, opaque_cases={}, original_gls_cases={},
            references={name: {} for name in ('v16', 'v21', 'v23', 'v24', 'v25', 'v26')},
            bindings={str(self.source): subject.sha(self.source)},
            reference_bindings={str(self.source): subject.sha(self.source)},
            producers={}, corpus_sha256='c'*64)
        for spec in specs(screen_shape=(4, 6)):
            key = spec['key']
            roster = {str(i): 'a' if i < 25 else 'b' for i in range(49)}
            hashes = {str(i): hashlib.sha256((key+str(i)).encode()).hexdigest() for i in range(49)}
            drawings = {art: arrays() for art in ('a', 'b')}
            stage_bindings = {}
            directory = self.root/'models'/key
            directory.mkdir(parents=True)
            for art, fields in drawings.items():
                path = directory/('original-'+art+'.npz')
                np.savez(path, **fields)
                stage_bindings[str(path)] = subject.sha(path)
            stage = dict(key=key, stage='original_gls', source_ids=tuple(range(49)),
                source_hashes=hashes, source_roster=roster, drawings=drawings,
                local_shape=(2, 3), screen_shape=(4, 6), outside_known={'a': True, 'b': False},
                bindings=stage_bindings)
            fit = dict(spec, source_hashes=hashes, local_shape=[2, 3], screen_shape=[4, 6])
            self.inputs['cases'][key] = [None]*7+[fit]
            self.inputs['opaque_cases'][key] = {'synthetic': key}
            self.inputs['original_gls_cases'][key] = stage
            self.inputs['bindings'].update(stage_bindings)
            for name, entries in self.inputs['references'].items():
                entries[key] = (name, key)

    def loader(self):
        self.events.append(('load',))
        return self.inputs

    def preflight(self, inputs, key, path):
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.assertTrue((self.out/'suite-design.json').is_file())
        self.assertFalse((self.out/'all-sources-frozen.json').exists())
        stage = inputs['original_gls_cases'][key]
        report = dict(status='complete_original_gls_source_preflight', key=key,
            source_ids=list(range(49)), source_hashes=dict(stage['source_hashes']),
            source_roster=dict(stage['source_roster']), original_gls=subject.stage_contract(stage),
            target_access=False, inherited_source_replay={'synthetic': True},
            bindings=dict(inputs['bindings']))
        atomic_json(path, report, exclusive=True)
        self.events.append(('preflight', key))
        return dict(path=str(path.resolve()), sha256=subject.sha(path), report=report)

    def auditor(self, inputs, key, output):
        self.assertEqual(sum(event[0] == 'preflight' for event in self.events), 12)
        marker = subject.read(self.out/'all-sources-frozen.json')
        self.assertEqual(set(marker['cases']), set(inputs['cases']))
        self.assertTrue((self.out/'review/audit-inputs-frozen.json').is_file())
        self.events.append(('audit', key))
        output.mkdir()
        (output/'maps').mkdir()
        stage = inputs['original_gls_cases'][key]
        canonical = {}
        for art, fields in stage['drawings'].items():
            path = output/('current-'+art+'.npz')
            np.savez(path, **fields)
            canonical[art] = dict(path=path.name, sha256=subject.sha(path))
        known = np.ones((4, 6), bool)
        zero = np.zeros((4, 6), np.float32)
        damaged = zero.copy()
        damaged[0, 0] = 6
        clean_counts = pair_counts(zero, zero, known, known)
        bad_counts = pair_counts(damaged, zero, known, known)
        totals, rows = Counter(), []
        for index in range(121):
            anchor = index % 5 == 0
            bad = key in self.bad_cases and not anchor
            counts = bad_counts if bad else clean_counts
            totals.update(counts)
            path = output/'maps'/f'{index:05d}.npz'
            # Payload decoding is the evaluator's separate test contract.
            path.write_bytes(('synthetic map '+str(index)).encode())
            rows.append(dict(output_index=index, source_id=index*24//60,
                coincident_original=anchor, applied_pixels=int(not anchor), changed_pixels=int(not anchor),
                applied_nonzero=int(bad), applied_bad=int(bad),
                applied_max_error=None if anchor else (6. if bad else 0.),
                baseline_comparison=dict(counts), reference_comparison=dict(counts),
                error_map=dict(path='maps/'+path.name, sha256=subject.sha(path))))
        scene, condition = key.rsplit('-', 1)
        bad_occurrences = 96 if key in self.bad_cases else 0
        report = dict(status='complete', scene_id=scene, condition=condition,
            policy=deepcopy(subject.POLICY), corpus_sha256=inputs['corpus_sha256'],
            source_hashes=dict(stage['source_hashes']), canonical_files=canonical, frames=rows,
            clock=dict(source_frames=49, source_fps=24, output_frames=121, output_fps=60),
            applied_pixel_occurrences=96, changed_pixel_occurrences=96,
            applied_nonzero_error=bad_occurrences, applied_bad=bad_occurrences,
            applied_max_error=6. if bad_occurrences else 0., full_render_supported=True,
            applied_source_anchor_occurrences=0, accepted_support_unchanged=True,
            rgb_outside_replacement_exact=True, original_anchors_exact=True,
            coincident_originals_verified=25, all49_original_sources_verified=True,
            all121_accepted_frames_consumed=True,
            source_anchors=[dict(source_id=i, original_export_exact=True) for i in range(49)],
            baseline_comparison=dict(totals), reference_comparison=dict(totals),
            regression_policy=subject.REGRESSION_POLICY,
            **combined_regression_status(totals, totals), exports={}, previews={})
        for kind, suffix in (('exports', 'rgb8'), ('previews', 'preview')):
            for role in ('original', 'result', 'comparison'):
                path = output/(role+'-'+suffix+'.mp4')
                path.write_bytes(('synthetic '+key+' '+role+' '+kind).encode())
                item = dict(path=str(path), file_sha256=subject.sha(path),
                    frames=49 if role == 'original' else 121,
                    rate='24' if role == 'original' else '60')
                if kind == 'previews':
                    raw = report['exports'][role]
                    item.update(source=raw['path'], source_file_sha256=raw['file_sha256'])
                report[kind][role] = item
        atomic_json(output/'report.json', report, exclusive=True)
        return report

    def execute(self, *, preflight=None, auditor=None, input_loader=None):
        # This suite tests lifecycle producer checks, not inherited loader closure.
        with patch.object(subject, 'NEW_PRODUCERS', {'eval/test_original_gls_ablation_trial.py'}), \
                patch.object(subject, 'load_inputs', side_effect=AssertionError('no real loader')), \
                redirect_stdout(StringIO()):
            return subject.run(SimpleNamespace(out=self.out), input_loader=input_loader or self.loader,
                preflight=preflight or self.preflight, auditor=auditor or self.auditor)

    def assert_incomplete(self):
        self.assertFalse((self.out/'report.json').exists())
        self.assertFalse((self.out/'review/report.json').exists())

    def test_complete_fixed_all12_current_only_output_graph(self):
        result = self.execute()
        self.assertEqual(len(result['cases']), 12)
        self.assertEqual(result['policy'], self.expected_policy)
        self.assertEqual(result['regression_failed_cases'], [])
        self.assertTrue(result['all12_sources_before_targets'])
        self.assertTrue(result['independent_native_review_required'])
        self.assertFalse(result['automatically_promoted'])
        self.assertEqual([event[0] for event in self.events], ['load']+['preflight']*12+['audit']*12)
        self.assertEqual(len(list(self.out.glob('review/*/maps/*.npz'))), 1452)
        self.assertEqual(len(list(self.out.glob('review/*/*.mp4'))), 72)
        self.assertEqual(len(result['verified_output_bindings']), 12*(1+2+121+6))
        subject.verify_files(result['verified_output_bindings'])
        top = subject.read(self.out/'report.json')
        self.assertEqual(top['review_report']['sha256'], subject.sha(self.out/'review/report.json'))
        self.assertEqual(subject.read(self.out/'suite-design.json')['policy'], self.expected_policy)
        self.assertEqual(subject.read(self.out/'all-sources-frozen.json')['policy'], self.expected_policy)
        for key in result['cases']:
            report = subject.read(self.out/'review'/key/'report.json')
            self.assertEqual(report['policy'], self.expected_policy)
            self.assertNotIn('added_pixel_occurrences', report)

    def test_clean_and_grain_quality_failures_still_finish_all12_and72(self):
        self.bad_cases = {'coast-clean', 'platform-grain'}
        result = self.execute()
        self.assertEqual(result['regression_failed_cases'], sorted(self.bad_cases))
        self.assertEqual(len(result['cases']), 12)
        self.assertEqual(len(list(self.out.glob('review/*/*.mp4'))), 72)
        self.assertEqual(len(list(self.out.glob('review/*/maps/*.npz'))), 1452)
        self.assertEqual(result['source_preservation_failed_cases'], [])

    def test_existing_output_refuses_before_loader(self):
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.execute(input_loader=lambda: self.fail('must not load'))
        self.assertEqual(self.events, [])

    def test_missing_case_or_model_or_reference_stage_refuses_before_preflight(self):
        for kind in ('cases', 'original_gls_cases', 'references'):
            with self.subTest(kind=kind):
                name = 'v26' if kind == 'references' else 'coast-clean'
                original = self.inputs[kind].pop(name)
                try:
                    with self.assertRaises(ValueError):
                        self.execute()
                    self.assertFalse(self.out.exists())
                    self.assertFalse(any(event[0] == 'preflight' for event in self.events))
                finally:
                    self.inputs[kind][name] = original

    def test_resource_and_initial_input_failures_precede_sources(self):
        for name, replacement in (('MAX_MEMORY', 1), ('MAX_OUTPUT', 1)):
            with self.subTest(name=name), patch.object(subject, name, replacement):
                with self.assertRaisesRegex(ValueError, 'planning bound'):
                    self.execute()
                self.assertFalse(self.out.exists())
        with patch.object(subject.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, 'planning bound'):
                self.execute()
        self.source.write_bytes(b'changed before load')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.execute()
        self.assertFalse(self.out.exists())
        self.assertFalse(any(event[0] == 'preflight' for event in self.events))

    def test_source_worker_failure_preserves_partial_without_target_start(self):
        def preflight(inputs, key, path):
            item = self.preflight(inputs, key, path)
            if sum(event[0] == 'preflight' for event in self.events) == 4:
                raise ValueError('controlled source integrity failure')
            return item
        with self.assertRaisesRegex(ValueError, 'source integrity'):
            self.execute(preflight=preflight)
        self.assertFalse((self.out/'all-sources-frozen.json').exists())
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.assert_incomplete()

    def test_rebound_preflight_target_or_model_mismatch_refuses(self):
        def preflight(inputs, key, path):
            item = self.preflight(inputs, key, path)
            item['report']['target_access'] = True
            atomic_json(path, item['report'])
            item['sha256'] = subject.sha(path)
            return item
        with self.assertRaisesRegex(ValueError, 'source and model association'):
            self.execute(preflight=preflight)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.assert_incomplete()

    def test_native_integrity_failure_keeps_prior_case_but_no_completion(self):
        def auditor(inputs, key, output):
            if any(event[0] == 'audit' for event in self.events):
                raise ValueError('controlled native integrity failure')
            return self.auditor(inputs, key, output)
        with self.assertRaisesRegex(ValueError, 'native integrity'):
            self.execute(auditor=auditor)
        self.assertEqual(len(list(self.out.glob('review/*/report.json'))), 1)
        self.assert_incomplete()

    def test_short_case_is_rejected_by_real_completion_checks(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            report['frames'].pop()
            atomic_json(output/'report.json', report)
            return report
        with self.assertRaisesRegex(ValueError, 'complete .*frame'):
            self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_wrong_current_preview_source_is_rejected(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            report['previews']['comparison']['source'] = report['exports']['result']['path']
            atomic_json(output/'report.json', report)
            return report
        with self.assertRaisesRegex(ValueError, 'video role or preview-source'):
            self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_case_fixed_policy_mismatch_refuses(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            report['policy']['supported_rgb_changes_intentional'] = False
            atomic_json(output/'report.json', report)
            return report
        with self.assertRaisesRegex(ValueError, 'identity or fixed policy'):
            self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_late_bound_input_mutation_after_all_cases_refuses_completion(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            if sum(event[0] == 'audit' for event in self.events) == 12:
                self.source.write_bytes(b'late changed accepted evidence')
            return report
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.execute(auditor=auditor)
        self.assertEqual(len(list(self.out.glob('review/*/report.json'))), 12)
        self.assert_incomplete()

    def test_late_previous_case_media_mutation_refuses_completion(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            if sum(event[0] == 'audit' for event in self.events) == 12:
                path = self.out/'review/coast-clean/comparison-preview.mp4'
                path.write_bytes(b'changed previous current preview')
            return report
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_producer_snapshot_mutation_refuses_before_targets(self):
        def preflight(inputs, key, path):
            item = self.preflight(inputs, key, path)
            if sum(event[0] == 'preflight' for event in self.events) == 12:
                snapshot = self.out/'producers/eval/test_original_gls_ablation_trial.py'
                snapshot.write_bytes(b'changed only the temporary producer copy')
            return item
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.execute(preflight=preflight)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.assert_incomplete()

    def test_stage_array_mutation_during_source_phase_refuses_before_targets(self):
        def preflight(inputs, key, path):
            item = self.preflight(inputs, key, path)
            if sum(event[0] == 'preflight' for event in self.events) == 12:
                inputs['original_gls_cases']['coast-clean']['drawings']['a']['alpha'][0, 0] = .25
            return item
        with self.assertRaisesRegex(ValueError, 'fixed original models changed'):
            self.execute(preflight=preflight)
        self.assertFalse(any(event[0] == 'audit' for event in self.events))
        self.assert_incomplete()

    def test_stage_array_mutation_during_native_phase_refuses_completion(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            if sum(event[0] == 'audit' for event in self.events) == 12:
                inputs['original_gls_cases']['coast-clean']['drawings']['a']['alpha'][0, 0] = .25
            return report
        with self.assertRaisesRegex(ValueError, 'fixed original models changed'):
            self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_fixed_policy_cannot_change_after_source_design(self):
        def preflight(inputs, key, path):
            item = self.preflight(inputs, key, path)
            if sum(event[0] == 'preflight' for event in self.events) == 12:
                subject.POLICY['selection'] = 'changed after source design'
            return item
        with patch.object(subject, 'POLICY', deepcopy(subject.POLICY)):
            with self.assertRaisesRegex(ValueError, 'policy'):
                self.execute(preflight=preflight)
        self.assert_incomplete()

    def test_stage_binding_registry_mutation_during_native_phase_refuses(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            if sum(event[0] == 'audit' for event in self.events) == 12:
                inputs['original_gls_cases']['coast-clean']['bindings'].clear()
            return report
        with self.assertRaisesRegex(ValueError, 'fixed original models changed'):
            self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_regression_policy_cannot_change_during_native_phase(self):
        def auditor(inputs, key, output):
            report = self.auditor(inputs, key, output)
            subject.REGRESSION_POLICY['error_threshold'] = 99
            return report
        with patch.object(subject, 'REGRESSION_POLICY', deepcopy(subject.REGRESSION_POLICY)):
            with self.assertRaisesRegex(ValueError, 'policy'):
                self.execute(auditor=auditor)
        self.assert_incomplete()

    def test_source_preflight_binds_actual_original_stage_without_target_iterator(self):
        key = 'coast-clean'
        stage = self.inputs['original_gls_cases'][key]
        prepared = SimpleNamespace(fit={'source_hashes': stage['source_hashes']},
            identities=tuple(stage['source_roster'][str(i)] for i in range(49)),
            source=SimpleNamespace(local_shape=(2, 3), screen_shape=(4, 6)),
            source_report={'synthetic_original_replay': True},
            input_bindings={str(self.source): subject.sha(self.source)})
        path = self.root/'source-proof.json'
        with patch.object(subject, 'prepare_trial_case', return_value=(object(), prepared, object(), {})) as prepare, \
                patch.object(subject, 'iter_accepted_opaque', side_effect=AssertionError('no targets')), \
                patch.object(subject, 'iter_accepted_identity', side_effect=AssertionError('no targets')):
            item = subject.source_preflight(self.inputs, key, path)
        prepare.assert_called_once_with(self.inputs['cases'][key], self.inputs['opaque_cases'][key])
        self.assertFalse(item['report']['target_access'])
        self.assertEqual(item['report']['source_ids'], list(range(49)))
        self.assertEqual(item['report']['original_gls'], subject.stage_contract(stage))
        self.assertEqual(item['report']['inherited_source_replay'], prepared.source_report)
        bound = subject.verify_preflight(item, key, path, stage)
        self.assertTrue(set(stage['bindings']) <= set(bound))
        self.assertIn(str(path), bound)

    def test_audit_wiring_uses_original_gls_not_prepared_standing_baseline(self):
        key = 'coast-grain'
        stage = self.inputs['original_gls_cases'][key]
        baseline = {'a': {'alpha': np.zeros((2, 3), np.float32)}}
        prepared = SimpleNamespace(drawings={'baseline': baseline})
        case = SimpleNamespace(truth=object())
        proposals, older, frames = object(), object(), object()
        output = self.root/'wiring'
        observed = {}

        def audit(actual_prepared, actual_frames, candidate, actual_stage, path, **kwargs):
            self.assertIs(actual_prepared, prepared)
            self.assertIs(actual_frames, frames)
            self.assertIs(actual_stage, stage)
            self.assertEqual(path, output)
            self.assertIs(kwargs['video'], True)
            self.assertEqual(kwargs['policy'], self.expected_policy)
            for art in ('a', 'b'):
                np.testing.assert_array_equal(candidate.drawings[art]['alpha'], stage['drawings'][art]['alpha'])
            self.assertFalse(np.array_equal(candidate.drawings['a']['alpha'], baseline['a']['alpha']))
            observed['candidate'] = candidate
            return {'synthetic': 'audited'}

        with patch.object(subject, 'prepare_trial_case', return_value=(case, prepared, proposals, {})) as prepare, \
                patch.object(subject, 'iter_accepted_opaque', return_value=older) as opaque, \
                patch.object(subject, 'iter_accepted_identity', return_value=frames) as identity, \
                patch.object(subject, 'audit_original_gls_case', side_effect=audit):
            self.assertEqual(subject.audit_case(self.inputs, key, output), {'synthetic': 'audited'})
        prepare.assert_called_once_with(self.inputs['cases'][key], self.inputs['opaque_cases'][key])
        self.assertEqual(set(opaque.call_args.args[2]), {'v16', 'v21', 'v23', 'v24'})
        self.assertEqual(opaque.call_args.kwargs['v25_reference'], ('v25', key))
        self.assertIs(identity.call_args.args[1], older)
        self.assertEqual(identity.call_args.kwargs['v26_reference'], ('v26', key))
        self.assertIn('candidate', observed)


if __name__ == '__main__':
    unittest.main()
