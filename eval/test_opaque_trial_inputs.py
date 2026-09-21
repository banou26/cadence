"""Synthetic pin, archive-closure and complete original-evidence controls."""
from contextlib import ExitStack, contextmanager
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_opaque_component_collection import archive_fixture, contract, fixture
from probes import opaque_trial_inputs as subject


KEYS = {scene+'-'+condition for scene in (
    'entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift') for condition in ('clean', 'grain')}
REAL_REQUIRE_PIN = subject.require_pin


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def loader_fixture(root):
    accepted, collection = root/'v24', root/'collection'
    independent, exports = root/'independent/report.json', root/'exports/report.json'
    source_path = root/'source-dependency.json'
    write(source_path, {'original': True})
    source_bindings = {str(source_path): subject.sha(source_path)}
    references, reference_bindings = {}, {}
    for stage in ('v16', 'v21', 'v23', 'v24'):
        path = root/stage/'review/report.json'
        if stage != 'v24':
            write(path, {'stage': stage})
        references[str(path.parent)] = {key: (path, {}) for key in KEYS}
    v21_design = root/'v21/suite-design.json'
    write(v21_design, {'reference': str(root/'v16/review')})
    source_bindings[str(v21_design)] = subject.sha(v21_design)
    cases = {key: (root/key/'context.json', {}, root/key/'prior.json', {},
        root/key/'bucket.json', {}, root/key/'base.json', {'key': key}) for key in KEYS}
    design = dict(v21_reference=str(root/'v21/review'), reference=str(root/'v23/review'),
        accepted_run=str(root/'v23'), corpus_sha256='c'*64)
    audit_path = accepted/'review/audit-inputs-frozen.json'
    write(audit_path, dict(files=source_bindings, producers={},
        all_twelve_fits_bound_before_oracle=True, video_requested=True))
    native = dict(status='complete', cases_with_regressions=[], cases_with_nonexact_context_additions=[],
        policy=subject.accepted_runner.POLICY, audit_inputs_sha256=subject.sha(audit_path),
        verified_output_bindings={})
    write(accepted/'review/report.json', native)
    for directory in references:
        path = Path(directory)/'report.json'
        reference_bindings[str(path)] = subject.sha(path)
    required = subject.merge_bindings(source_bindings, reference_bindings,
        {str(audit_path): subject.sha(audit_path)})
    independent_cases = {}
    independent_bindings = dict(required)
    for key in KEYS:
        path = independent.parent/(key+'.json')
        write(path, {'key': key})
        independent_cases[key] = dict(path=path.name, sha256=subject.sha(path))
        independent_bindings[str(path)] = subject.sha(path)
    write(independent, dict(status='complete', review=str(accepted/'review'),
        bindings=independent_bindings, cases=independent_cases))
    write(independent.parent/'inputs-frozen.json', dict(bindings=required))
    write(exports, dict(status='complete', review=str(accepted/'review'), bindings={}, artifact_bindings={}))
    expected, opaque_cases, opaque_outputs = {}, {}, {}
    for key in KEYS:
        expected[key] = dict(key=key, source_roster={str(i): 'a' if i < 25 else 'b' for i in range(49)},
            clean_confirmed=key.endswith('-clean'))
        path = collection/key/'report.json'
        write(path, expected[key])
        opaque_cases[key] = dict(key=key, report_path=str(path), report_sha256=subject.sha(path))
        opaque_outputs[str(path)] = subject.sha(path)
    collection_design = dict(policy=subject.collection.POLICY, input_run=design['accepted_run'],
        corpus_sha256=design['corpus_sha256'], cases=copy.deepcopy(expected), producers={}, input_files={})
    write(collection/'suite-design.json', collection_design)
    collection_report = dict(status='complete', policy=subject.collection.POLICY,
        suite_design_sha256=subject.sha(collection/'suite-design.json'), cases=opaque_cases,
        output_bindings=opaque_outputs)
    write(collection/'report.json', collection_report)
    pins = {str(path): subject.sha(path) for path in (
        accepted/'review/report.json', independent, exports, collection/'report.json')}
    return SimpleNamespace(accepted=accepted, collection=collection, independent=independent,
        exports=exports, source_path=source_path, source_bindings=source_bindings,
        references=references, reference_bindings=reference_bindings, cases=cases, design=design,
        expected=expected, pins=pins, collection_design=collection_design,
        collection_report=collection_report)


@contextmanager
def loader_stubs(data):
    def reference(directory, _cases, **kwargs):
        path = Path(directory)/'report.json'
        return data.references[str(directory)], {str(path): data.reference_bindings[str(path)]}
    def case_design(key, row):
        if row != data.cases[key][2:]:
            raise AssertionError('not the original V23 six-item tuple')
        return data.expected[key]
    def outputs(item, expected):
        if expected != data.expected[item['key']]:
            raise AssertionError('wrong frozen source expectation')
        return {item['report_path']: item['report_sha256']}
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(subject, ACCEPTED=data.accepted, COLLECTION=data.collection,
            INDEPENDENT=data.independent, EXPORTS=data.exports, PINS=data.pins))
        stack.enter_context(patch.object(subject, 'require_pin', side_effect=lambda p: REAL_REQUIRE_PIN(p, data.pins)))
        stack.enter_context(patch.object(subject.accepted_runner, 'verify_suite',
            return_value=({'producers': {}}, data.design, data.cases, data.source_bindings)))
        stack.enter_context(patch.object(subject, 'verify_reference', side_effect=reference))
        stack.enter_context(patch.object(subject.collection, 'case_design', side_effect=case_design))
        stack.enter_context(patch.object(subject.collection, 'verify_case_outputs', side_effect=outputs))
        stack.enter_context(patch.object(subject, 'verify_producers'))
        stack.enter_context(patch.object(subject, 'producer_bindings', return_value={}))
        stack.enter_context(patch('eval.regression_fixture.make_regression_case',
            side_effect=AssertionError('metadata loader must not construct sources or queries')))
        yield


def rewrite_collection(data):
    write(data.collection/'suite-design.json', data.collection_design)
    data.collection_report['suite_design_sha256'] = subject.sha(data.collection/'suite-design.json')
    write(data.collection/'report.json', data.collection_report)
    data.pins[str(data.collection/'report.json')] = subject.sha(data.collection/'report.json')


def replay_archive(root):
    case, _, _, kwargs = fixture()
    proposals = subject.collection.collect_sources(case, **kwargs)
    report = {'files': {}}
    for identity, proposal in proposals.items():
        evidence, detail = root/('evidence-'+identity+'.npz'), root/('evidence-'+identity+'.json')
        np.savez_compressed(evidence, **proposal.to_arrays())
        write(detail, proposal.report)
        report['files'][identity] = dict(evidence=dict(path=evidence.name, sha256=subject.sha(evidence)),
            report=dict(path=detail.name, sha256=subject.sha(detail)))
    path = root/'report.json'
    write(path, report)
    return proposals, path, report


class OpaqueTrialInputTests(unittest.TestCase):
    def test_explicit_pin_accepts_only_its_original_bytes(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'report.json'
            write(path, {'status': 'complete'})
            pins = {str(path): subject.sha(path)}
            self.assertEqual(REAL_REQUIRE_PIN(path, pins), {'status': 'complete'})
            with self.assertRaisesRegex(ValueError, 'fixed independently accepted'):
                REAL_REQUIRE_PIN(path, {})
            with self.assertRaisesRegex(ValueError, 'fixed independently accepted'):
                REAL_REQUIRE_PIN(path, {str(path): '0'*64})
            write(path, {'status': 'complete', 'substituted': True})
            with self.assertRaisesRegex(ValueError, 'fixed independently accepted'):
                REAL_REQUIRE_PIN(path, pins)

    def test_all_four_pins_and_all_twelve_cases_load_without_source_construction(self):
        with TemporaryDirectory() as temporary:
            data = loader_fixture(Path(temporary))
            with loader_stubs(data):
                loaded = subject.load_trial_inputs()
            self.assertEqual(set(loaded['cases']), KEYS)
            self.assertEqual(set(loaded['references']), {'v16', 'v21', 'v23', 'v24'})
            self.assertTrue(set(data.pins).issubset(loaded['bindings']))
            subject.verify_files(loaded['bindings'])

    def test_each_missing_required_pin_prevents_loading(self):
        with TemporaryDirectory() as temporary:
            data = loader_fixture(Path(temporary))
            original = dict(data.pins)
            for path in original:
                data.pins = {p: digest for p, digest in original.items() if p != path}
                with self.subTest(path=path), loader_stubs(data), self.assertRaisesRegex(
                        ValueError, 'fixed independently accepted'):
                    subject.load_trial_inputs()

    def test_independent_review_cannot_omit_a_source_binding_even_with_refreshed_pin(self):
        with TemporaryDirectory() as temporary:
            data = loader_fixture(Path(temporary))
            report = subject.read(data.independent)
            report['bindings'].pop(str(data.source_path))
            write(data.independent, report)
            data.pins[str(data.independent)] = subject.sha(data.independent)
            with loader_stubs(data), self.assertRaisesRegex(ValueError, 'full accepted closure'):
                subject.load_trial_inputs()

    def test_changed_source_file_and_collection_output_closure_are_rejected(self):
        with TemporaryDirectory() as temporary:
            data = loader_fixture(Path(temporary))
            data.source_path.write_bytes(b'changed dependency')
            with loader_stubs(data), self.assertRaises(ValueError):
                subject.load_trial_inputs()
        with TemporaryDirectory() as temporary:
            data = loader_fixture(Path(temporary))
            data.collection_report['output_bindings'].pop(next(iter(data.collection_report['output_bindings'])))
            rewrite_collection(data)
            with loader_stubs(data), self.assertRaisesRegex(ValueError, 'output closure'):
                subject.load_trial_inputs()

    def test_collection_roster_and_source_run_must_match_accepted_v24(self):
        for field in ('source_roster', 'input_run', 'corpus_sha256'):
            with self.subTest(field=field), TemporaryDirectory() as temporary:
                data = loader_fixture(Path(temporary))
                if field == 'source_roster':
                    data.collection_design['cases']['entry-clean']['source_roster'].pop('48')
                else:
                    data.collection_design[field] = 'different compatible-looking archive'
                rewrite_collection(data)
                with loader_stubs(data), self.assertRaisesRegex(ValueError, 'compatible|evidence differs'):
                    subject.load_trial_inputs()

    def test_all_source_evidence_and_reports_replay_exactly(self):
        with TemporaryDirectory() as temporary:
            proposals, path, report = replay_archive(Path(temporary))
            bound = subject.verify_replayed_opaque(proposals, path, report)
            self.assertEqual(len(bound), 5)
            subject.verify_files(bound)
            with self.assertRaisesRegex(ValueError, 'complete same-art'):
                subject.verify_replayed_opaque({'a': proposals['a']}, path, report)

    def test_refreshed_evidence_corruption_outside_proposals_is_rejected(self):
        with TemporaryDirectory() as temporary:
            proposals, path, report = replay_archive(Path(temporary))
            self.assertFalse(proposals['a'].proposal[0, 0])
            evidence = path.parent/report['files']['a']['evidence']['path']
            with np.load(evidence, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            arrays['observation_count'][0, 0] += 1
            np.savez_compressed(evidence, **arrays)
            report['files']['a']['evidence']['sha256'] = subject.sha(evidence)
            write(path, report)
            with self.assertRaisesRegex(ValueError, 'replay evidence differs'):
                subject.verify_replayed_opaque(proposals, path, report)

    def test_missing_evidence_field_and_refreshed_helper_report_are_rejected(self):
        for mode in ('array', 'report'):
            with self.subTest(mode=mode), TemporaryDirectory() as temporary:
                proposals, path, report = replay_archive(Path(temporary))
                if mode == 'array':
                    evidence = path.parent/report['files']['a']['evidence']['path']
                    arrays = proposals['a'].to_arrays()
                    arrays.pop('first_source')
                    np.savez_compressed(evidence, **arrays)
                    report['files']['a']['evidence']['sha256'] = subject.sha(evidence)
                else:
                    detail = path.parent/report['files']['a']['report']['path']
                    value = subject.read(detail)
                    value['source_ids'] = value['source_ids'][:-1]
                    write(detail, value)
                    report['files']['a']['report']['sha256'] = subject.sha(detail)
                write(path, report)
                with self.assertRaisesRegex(ValueError, 'schema differs|replay report differs'):
                    subject.verify_replayed_opaque(proposals, path, report)

    def test_preparation_replays_seven_plus_three_source_passes_before_return(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            case, _, calls, _, prior_row = archive_fixture(root)
            with patch.object(subject.collection, 'case_contract', side_effect=contract):
                expected = subject.collection.case_design('platform-clean', prior_row)
                with patch.object(subject.collection, '_source_case', return_value=case):
                    _, opaque_item = subject.collection.collect_case(('platform-clean', prior_row,
                        expected, root/'opaque'))
                calls.clear()
                row = (root/'context.json', {}, *prior_row)
                def prepare(actual, facade):
                    self.assertEqual(actual, row)
                    for name in ('truth', 'render', 'background_at'):
                        self.assertFalse(hasattr(facade, name))
                    for _ in range(7):
                        for sid in facade.source_ids:
                            facade.source_observation(sid)
                    return SimpleNamespace(source=facade)
                with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                        patch.object(subject, 'prepare_accepted_context', side_effect=prepare):
                    referee, prepared, proposals, bound = subject.prepare_trial_case(row, opaque_item)
            self.assertIs(referee, case)
            self.assertEqual(calls, {i: 10 for i in range(49)})
            self.assertEqual(set(proposals), {'a', 'b'})
            subject.verify_files(bound)


if __name__ == '__main__':
    unittest.main()
