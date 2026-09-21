"""Real tiny default-interface recipe packs with synthetic acceptance provenance.

These tests authenticate generated all12 files, not native V26 accuracy.
Only the upstream tiny census helper injects original/query providers; the
recipe producer uses its default loader and freezer, with explicit false hooks.
"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_mean_inputs import collect_tiny
from probes import supported_mean_recipe_inputs as loader


class SupportedMeanRecipeInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        census, pin, _ = collect_tiny(root)
        with patch.object(loader.pack, 'print', create=True):
            loader.pack.run(census, root/'recipes', expected_sha256=pin, rows=1)
        cls.path = root/'recipes/report.json'
        cls.original_pin = loader.sha(cls.path)

    def setUp(self):
        self.root = self.path.parent
        self.pin = self.original_pin
        self.report = loader._read(self.path)
        self.design_path = self.root/'suite-design.json'
        self.design = loader._read(self.design_path)
        self.key = sorted(self.report['cases'])[-1]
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
        path.write_bytes(value if isinstance(value, bytes) else loader._json(value).encode('ascii'))
        return loader.sha(path)

    def seal(self):
        self.pin = self.write(self.path, self.report)

    def seal_case(self):
        digest = self.write(self.case_path, self.case)
        self.report['cases'][self.key]['sha256'] = digest
        self.report['output_bindings'][str(self.case_path)] = digest
        self.seal()

    def seal_design(self):
        digest = self.write(self.design_path, self.design)
        self.report['suite_design_sha256'] = digest
        self.report['output_bindings'][str(self.design_path)] = digest
        self.seal()

    def load(self):
        return loader.load_inputs(self.path, expected_sha256=self.pin)

    def refuse_before_decode(self):
        with patch.object(np, 'load', side_effect=AssertionError('array decode before full graph refusal')):
            with self.assertRaises((ValueError, KeyError)):
                self.load()

    def test_complete_default_all12_pack_returns_detached_full_population(self):
        native = {mask['path'] for spec in self.design['cases'].values() for mask in spec['masks']}
        allowed = {item['arrays_path'] for item in self.design['source_cases'].values()}
        for item in self.report['cases'].values():
            body = loader._read(item['path'])
            allowed.add(body['source_geometry']['arrays_path'])
            allowed.update(chunk['arrays_path'] for frame in body['frames'] for chunk in frame['chunks'])
        actual_load, opened = np.load, []
        def guarded(path, *args, **kwargs):
            name = str(Path(path).resolve())
            self.assertNotIn(name, native)
            self.assertIn(name, allowed)
            opened.append(name)
            return actual_load(path, *args, **kwargs)
        with patch.object(np, 'load', side_effect=guarded), patch.object(loader.leaf,
                'materialize_chunk', side_effect=AssertionError('anchors materialized')), \
                patch.object(loader.leaf.geometry.SupportedMeanGeometry, 'freeze_group',
                    side_effect=AssertionError('anchor search')):
            result = self.load()
        self.assertEqual(set(opened), allowed)
        self.assertEqual(len(result['cases']), 12)
        self.assertEqual(sum(len(body['frames']) for body in result['case_reports'].values()), 1452)
        self.assertEqual(result['counts'], self.report['counts'])
        self.assertEqual(result['case_items'], self.report['cases'])
        self.assertEqual(result['census_source_items'], self.design['source_cases'])
        self.assertEqual(result['census_case_items'], self.design['case_receipts'])
        self.assertEqual(result['source_items'][self.key], self.case['source_geometry'])
        self.assertFalse(result['anchors_materialized'])
        self.assertFalse(result['native_arrays_decoded'])
        self.assertFalse(result['original_residuals_accessed'])
        self.assertIsNone(result['anchor_statistics'])
        self.assertTrue(native <= set(result['bindings']))
        self.assertIn(str(self.path), result['bindings'])
        self.assertTrue(all(spec['fixture_kwargs']['synthetic'] for spec in result['cases'].values()))
        self.assertTrue(loader._read(Path(result['accepted_run'])/'suite-design.json')['testing_provenance'])
        result['cases'][self.key]['source_hashes'].clear()
        result['case_reports'][self.key]['frames'].clear()
        result['source_items'][self.key]['path'] = 'changed detached return'
        self.assertEqual(loader._read(self.path), self.report)
        self.assertEqual(loader._read(self.case_path), self.case)

    def test_explicit_root_pin_required(self):
        for pin in (None, '', '0'*64):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                loader.load_inputs(self.path, expected_sha256=pin)

    def test_partial_or_materialized_pack_refuses(self):
        self.report['status'] = 'incomplete'
        self.seal()
        self.refuse_before_decode()

    def test_injected_recipe_pack_refuses(self):
        self.report['testing_injections']['case_freezer'] = True
        self.seal()
        self.refuse_before_decode()

    def test_runtime_or_policy_mismatch_refuses(self):
        for name in ('runtime', 'policy'):
            with self.subTest(name=name):
                self.report = loader._read(self.path)
                if name == 'runtime':
                    self.report['runtime']['numpy'] = 'not this runtime'
                else:
                    self.report['policy']['all12_required'] = False
                self.seal()
                self.refuse_before_decode()
                self.write(self.path, self.restores[str(self.path)])
                self.pin = self.original_pin

    def test_missing_final_case_refuses_before_any_array(self):
        self.report['cases'].pop(self.key)
        self.seal()
        self.refuse_before_decode()

    def test_missing_last_frame_refuses_before_any_array(self):
        self.case['frames'].pop()
        self.seal_case()
        self.refuse_before_decode()

    def test_missing_group_chunk_refuses_before_any_array(self):
        next(frame for frame in self.case['frames'] if frame['chunks'])['chunks'].clear()
        self.seal_case()
        self.refuse_before_decode()

    def test_wrong_frame_geometry_refuses_before_any_array(self):
        self.case['frames'][-1]['contract']['query_position'][0] += 1
        self.seal_case()
        self.refuse_before_decode()

    def test_wrong_source_geometry_case_association_refuses(self):
        first = self.report['cases'][sorted(self.report['cases'])[0]]
        self.case['source_geometry'] = loader._read(first['path'])['source_geometry']
        self.seal_case()
        self.refuse_before_decode()

    def test_changed_producer_snapshot_refuses(self):
        name = sorted(self.report['producers'])[0]
        path = self.root/'producers'/name
        self.write(path, path.read_bytes()+b'\n# changed snapshot\n')
        self.refuse_before_decode()

    def test_incomplete_producer_registry_refuses(self):
        name = sorted(self.report['producers'])[0]
        del self.report['producers'][name]
        del self.design['producers'][name]
        self.seal_design()
        self.refuse_before_decode()

    def test_extra_or_missing_output_binding_refuses(self):
        original = deepcopy(self.report)
        extra = str(Path(self.report['accepted_run'])/'suite-design.json')
        for fault in ('extra', 'missing'):
            with self.subTest(fault=fault):
                self.report = deepcopy(original)
                if fault == 'extra':
                    self.report['output_bindings'][extra] = loader.sha(extra)
                else:
                    chunk = next(chunk for frame in self.case['frames'] for chunk in frame['chunks'])
                    del self.report['output_bindings'][chunk['arrays_path']]
                self.seal()
                self.refuse_before_decode()

    def test_extra_source_binding_cannot_be_hidden_in_design(self):
        path = Path(self.case['source_geometry']['arrays_path'])
        self.report['input_bindings'][str(path)] = loader.sha(path)
        self.design['input_bindings'] = self.report['input_bindings']
        self.seal_design()
        self.refuse_before_decode()

    def test_aggregate_count_or_claimed_anchor_statistics_refuses(self):
        self.report['counts']['groups'] += 1
        self.seal()
        self.refuse_before_decode()
        self.report['counts']['groups'] -= 1
        self.report['anchor_statistics'] = {'training_anchors': 0}
        self.seal()
        self.refuse_before_decode()

    def test_case_verifier_must_return_exact_complete_closure(self):
        actual = loader.leaf.verify_case_outputs
        def omit(*args, **kwargs):
            result = actual(*args, **kwargs)
            result.pop(next(iter(result)))
            return result
        with patch.object(loader.leaf, 'verify_case_outputs', side_effect=omit), \
                self.assertRaisesRegex(ValueError, 'verifier returned a different file closure'):
            self.load()

    def test_late_input_mutation_is_detected(self):
        actual = loader.leaf.verify_case_outputs
        source = Path(self.design['source_cases'][self.key]['arrays_path'])
        def changed(*args, **kwargs):
            result = actual(*args, **kwargs)
            self.write(source, source.read_bytes()+b'late source mutation')
            return result
        with patch.object(loader.leaf, 'verify_case_outputs', side_effect=changed), self.assertRaises(ValueError):
            self.load()

    def test_late_recipe_output_mutation_is_detected(self):
        actual = loader.leaf.verify_case_outputs
        first = Path(self.report['cases'][sorted(self.report['cases'])[0]]['path'])
        def changed(*args, **kwargs):
            result = actual(*args, **kwargs)
            self.write(first, first.read_bytes()+b' ')
            return result
        with patch.object(loader.leaf, 'verify_case_outputs', side_effect=changed), self.assertRaises(ValueError):
            self.load()


if __name__ == '__main__':
    unittest.main()
