"""Genuinely collected tiny all12 census, with explicitly synthetic provenance.

Only test fixtures inject original/query providers. The loader authenticates
real generated source/census files and real producer snapshots, but this toy
accepted receipt graph is not numerical or native V26 acceptance evidence.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_context_population_v26_collection import toy_inputs
from probes import supported_mean_inputs as loader


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding='ascii')
    return loader.sha(path)


def collect_tiny(root):
    inputs, facades, originals, _, dependency = toy_inputs(root)
    accepted = Path(inputs['accepted_run'])
    accepted.mkdir()
    paths = (accepted/'suite-design.json', accepted/'review/report.json', accepted/'independent.json')
    payloads = ({'producers': {}, 'testing_provenance': True},
        {'status': 'synthetic_acceptance_control', 'testing_provenance': True},
        {'status': 'synthetic_independent_control', 'testing_provenance': True})
    for path, body in zip(paths, payloads, strict=True):
        inputs['bindings'][str(path)] = write_json(path, body)
    inputs['corpus_sha256'] = loader.sha(dependency)
    inputs['accepted_receipts'] = {str(path): inputs['bindings'][str(path)] for path in paths[1:]}

    def sources(spec, directory):
        return loader.census.primitive.collect_sources(spec, directory,
            source_factory=lambda _: facades[spec['key']])

    def cases(spec, source_item, directory, rows):
        provider = SimpleNamespace(visibility=np.ones(spec['screen_shape'], bool),
            background=lambda index: originals[spec['key']][index*24//60].background)
        return loader.case_leaf.collect_case(spec, source_item, directory, rows=rows,
            source_factory=lambda _: facades[spec['key']], query_factory=lambda _: provider)

    with patch.object(loader.census, 'print', create=True):
        report = loader.census.run(argparse.Namespace(out=root/'census', rows=1),
            input_loader=lambda: inputs, source_collector=sources, case_collector=cases)
    path = root/'census/report.json'
    return path, loader.sha(path), report


class SupportedMeanInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.path, cls.original_pin, _ = collect_tiny(Path(cls.temp.name))

    def setUp(self):
        self.root = self.path.parent
        self.pin = self.original_pin
        self.report = loader._read(self.path)
        self.design_path = self.root/'suite-design.json'
        self.marker_path = self.root/'all-sources-frozen.json'
        self.design = loader._read(self.design_path)
        self.marker = loader._read(self.marker_path)
        self.key = sorted(self.report['cases'])[0]
        self.case_path = Path(self.report['cases'][self.key]['path'])
        self.case = loader._read(self.case_path)
        self.restores = {}
        self.addCleanup(self.restore)

    def restore(self):
        for path, content in self.restores.items():
            Path(path).write_bytes(content)

    def write(self, path, value):
        path = Path(path)
        self.restores.setdefault(str(path), path.read_bytes())
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        return loader.sha(path)

    def seal(self):
        self.pin = self.write(self.path, self.report)

    def seal_case(self):
        digest = self.write(self.case_path, self.case)
        self.report['cases'][self.key]['sha256'] = digest
        self.report['output_bindings'][str(self.case_path)] = digest
        self.seal()

    def seal_marker(self):
        self.report['output_bindings'][str(self.marker_path)] = self.write(self.marker_path, self.marker)
        self.seal()

    def seal_design(self):
        digest = self.write(self.design_path, self.design)
        self.report['suite_design_sha256'] = digest
        self.report['output_bindings'][str(self.design_path)] = digest
        self.marker['suite_design_sha256'] = digest
        self.marker['bindings'][str(self.design_path)] = digest
        self.seal_marker()

    def load(self):
        return loader.load_inputs(self.path, expected_sha256=self.pin)

    def refuse_before_decoder(self):
        with patch.object(loader.census, 'verify_source_output',
                side_effect=AssertionError('source decoder preceded complete graph authentication')):
            with self.assertRaises((ValueError, KeyError)):
                self.load()

    def test_real_all12_sources_1452_frames_complete_graph_and_detached_return(self):
        allowed = {item['arrays_path'] for item in self.report['source_cases'].values()}
        native = {mask['path'] for spec in self.design['cases'].values() for mask in spec['masks']}
        original_load, accesses = np.load, []

        def source_only(path, *args, **kwargs):
            path = str(Path(path).resolve())
            self.assertIn(path, allowed)
            self.assertNotIn(path, native)
            accesses.append(path)
            return original_load(path, *args, **kwargs)

        with patch.object(np, 'load', side_effect=source_only):
            result = self.load()
        self.assertEqual(set(accesses), allowed)
        self.assertEqual(len(result['cases']), 12)
        self.assertEqual(sum(len(body['frames']) for body in result['case_reports'].values()), 1452)
        self.assertEqual(sum(len(spec['source_roster']) for spec in result['cases'].values()), 588)
        self.assertEqual(result['counts'], self.report['counts'])
        self.assertEqual(result['case_receipts'], self.report['cases'])
        self.assertEqual(result['source_cases'], self.report['source_cases'])
        self.assertFalse(result['native_arrays_decoded'])
        self.assertFalse(result['originals_or_queries_replayed'])
        self.assertFalse(result['classification_arrays_recounted'])
        self.assertIn(str(self.path), result['bindings'])
        self.assertTrue(native.issubset(result['bindings']))
        self.assertTrue(loader.census.NEW_PRODUCERS.issubset(result['producers']))
        self.assertIn('probes/supported_mean_inputs.py', loader.NEW_PRODUCERS)
        result['cases'][self.key]['source_hashes'].clear()
        result['source_cases'][self.key]['key'] = 'changed return only'
        self.assertEqual(loader._read(self.path), self.report)
        self.assertEqual(loader._read(self.design_path), self.design)

    def test_explicit_root_pin_and_legacy_policy_refuse(self):
        with self.assertRaisesRegex(ValueError, 'explicit census'):
            loader.load_inputs(self.path, expected_sha256=None)
        with self.assertRaises(ValueError):
            loader.load_inputs(self.path, expected_sha256='0'*64)
        self.report['policy']['accepted_revision'] = 'V25'
        self.seal()
        self.refuse_before_decoder()

    def test_missing_last_case_refuses_before_source_decoding(self):
        self.report['cases'].pop(sorted(self.report['cases'])[-1])
        self.seal()
        self.refuse_before_decoder()

    def test_missing_last_frame_refuses_before_source_decoding(self):
        key = sorted(self.report['cases'])[-1]
        path = Path(self.report['cases'][key]['path'])
        body = loader._read(path)
        body['frames'].pop()
        digest = self.write(path, body)
        self.report['cases'][key]['sha256'] = digest
        self.report['output_bindings'][str(path)] = digest
        self.seal()
        self.refuse_before_decoder()

    def test_missing_marker_binding_refuses(self):
        self.marker['bindings'].pop(next(name for name in self.marker['bindings'] if name.endswith('.npz')))
        self.seal_marker()
        self.refuse_before_decoder()

    def test_extra_root_output_binding_refuses(self):
        extra = str(self.root.parent/'source-dependency.txt')
        self.report['output_bindings'][extra] = self.report['input_bindings'][extra]
        self.seal()
        self.refuse_before_decoder()

    def test_missing_native_container_input_binding_refuses(self):
        path = self.design['cases'][self.key]['masks'][0]['path']
        self.report['input_bindings'].pop(path)
        self.design['source_dependency_bindings'].pop(path)
        self.seal_design()
        self.refuse_before_decoder()

    def test_false_root_total_refuses_before_decoding(self):
        self.report['counts']['candidate_occurrences'] += 1
        self.seal()
        self.refuse_before_decoder()

    def test_boolean_frame_count_is_not_an_integer_count(self):
        self.case['frames'][0]['counts']['candidate_occurrences'] = False
        self.seal_case()
        self.refuse_before_decoder()

    def test_changed_source_marker_case_association_refuses(self):
        self.marker['cases'][self.key]['key'] = 'different'
        self.seal_marker()
        self.refuse_before_decoder()

    def test_changed_producer_snapshot_refuses_before_decoder(self):
        path = self.root/'producers/probes/collect_supported_context_population_v26.py'
        self.write(path, b'changed temporary producer snapshot')
        self.refuse_before_decoder()

    def test_missing_declared_producer_refuses_before_decoder(self):
        self.design['producers'].pop('probes/collect_supported_context_population_v26.py')
        self.seal_design()
        self.refuse_before_decoder()

    def test_accepted_receipt_must_be_bound_in_input_registry(self):
        name = next(iter(self.design['accepted_receipts']))
        self.report['input_bindings'].pop(name)
        self.design['source_dependency_bindings'].pop(name)
        self.seal_design()
        self.refuse_before_decoder()

    def test_wrong_resource_plan_refuses_before_decoder(self):
        self.report['resource_plan']['peak_planning_bytes'] += 1
        self.design['resource_plan'] = deepcopy(self.report['resource_plan'])
        self.seal_design()
        self.refuse_before_decoder()

    def test_wrong_frame_current_support_hash_fails_structural_verifier(self):
        self.case['frames'][0]['supported_sha256'] = '0'*64
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'frame current support'):
            self.load()

    def test_late_bound_input_mutation_prevents_return(self):
        original = loader.census.verify_case_outputs
        calls = []
        dependency = self.root.parent/'source-dependency.txt'

        def late(item, spec, source):
            result = original(item, spec, source)
            calls.append(spec['key'])
            if len(calls) == 12:
                self.write(dependency, b'late bound input mutation')
            return result

        with patch.object(loader.census, 'verify_case_outputs', side_effect=late):
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                self.load()
        self.assertEqual(len(calls), 12)

    def test_verifier_metadata_alias_mutation_prevents_return(self):
        original = loader.census.verify_case_outputs

        def mutate(item, spec, source):
            result = original(item, spec, source)
            spec['fixture_kwargs']['testing_late_mutation'] = True
            return result

        with patch.object(loader.census, 'verify_case_outputs', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                self.load()


if __name__ == '__main__':
    unittest.main()
