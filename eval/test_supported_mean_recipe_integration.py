"""Complete tiny census -> default compact recipe interfaces, not native proof.

The census helper injects synthetic original/query providers and explicitly
synthetic acceptance receipts. This test then uses the default loader/freezer
interfaces with no runtime injections. Its small screen cannot establish
nonempty anchor equivalence; a separate 40x200 geometry control covers that.
No native RGB/error array or original residual is accessed by recipe freezing.
"""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_mean_inputs import collect_tiny
from eval.test_supported_mean_geometry import fixture as geometry_fixture
from probes import freeze_supported_mean_pack as runner
from probes import freeze_supported_mean_case as leaf
from probes import supported_mean_inputs as inputs
from probes.supported_mean_geometry import SupportedMeanGeometry


class SupportedMeanRecipeIntegrationTests(unittest.TestCase):
    def assert_exact(self, actual, expected):
        if isinstance(expected, np.ndarray):
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual((actual.dtype, actual.shape, actual.tobytes()),
                (expected.dtype, expected.shape, expected.tobytes()))
        elif is_dataclass(expected):
            self.assertIs(type(actual), type(expected))
            for field in fields(expected):
                self.assert_exact(getattr(actual, field.name), getattr(expected, field.name))
        elif isinstance(expected, Mapping):
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assert_exact(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected, strict=True):
                self.assert_exact(a, b)
        else:
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(actual, expected)

    def compare_chunk(self, item, source):
        recipe = leaf.load_chunk(item)
        actual = leaf.materialize_chunk(item, source)
        self.assertLessEqual(len(actual), 500)
        expected = tuple(source.freeze_group(recipe['contract'], key, int(mass),
            group_id=recipe['first_group_id']+index)
            for index, (key, mass) in enumerate(zip(recipe['group_keys'], recipe['group_counts'], strict=True)))
        self.assert_exact(actual, expected)
        self.assertFalse(recipe['anchors_materialized'])
        self.assertIsNone(recipe['anchor_statistics'])
        self.assertFalse(recipe['group_keys'].flags.writeable)
        self.assertFalse(recipe['group_counts'].flags.writeable)
        return recipe, actual

    def test_full_all12_default_loader_and_freezer_preserve_complete_census(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            census_path, census_pin, census_report = collect_tiny(root)
            source_inputs = inputs.load_inputs(census_path, expected_sha256=census_pin)
            native_paths = {mask['path'] for spec in source_inputs['cases'].values() for mask in spec['masks']}
            original_load, opened = np.load, []

            def no_native_arrays(path, *args, **kwargs):
                path = str(Path(path).resolve())
                self.assertNotIn(path, native_paths)
                opened.append(path)
                return original_load(path, *args, **kwargs)

            def no_original_or_query(*args, **kwargs):
                raise AssertionError('recipe freezing accessed original/query/residual production')

            output = root/'recipes'
            with patch.object(np, 'load', side_effect=no_native_arrays), \
                    patch.object(inputs.census.primitive, '_source_factory', side_effect=no_original_or_query), \
                    patch.object(inputs.census.primitive, '_query_factory', side_effect=no_original_or_query), \
                    patch.object(runner, 'print', create=True):
                report = runner.run(census_path, output, expected_sha256=census_pin, rows=1)
            self.assertTrue(opened)
            self.assertEqual(report['testing_injections'], dict(input_loader=False, case_freezer=False))
            self.assertEqual(set(report['cases']), set(source_inputs['cases']))
            self.assertFalse(report['anchors_materialized'])
            self.assertIsNone(report['anchor_statistics'])
            self.assertFalse(report['original_residual_replay_performed'])
            self.assertFalse(report['calibration_performed'])
            self.assertFalse(report['native_render_performed'])
            self.assertFalse(report['artifact_free_claim'])
            self.assertEqual({name: report['counts'][name] for name in runner.CENSUS_COUNTS},
                census_report['counts'])
            self.assertEqual(report['counts']['frames'], 12*121)
            self.assertEqual(report['counts']['disabled_frames'], 6*121+6*25)
            self.assertGreater(report['counts']['candidate_occurrences'], 0)
            self.assertGreater(report['counts']['groups'], 0)
            self.assertIn('eval/test_supported_mean_recipe_integration.py', report['producers'])
            self.assertTrue(all(spec['fixture_kwargs']['synthetic']
                for spec in source_inputs['cases'].values()))
            accepted = Path(report['accepted_run'])/'suite-design.json'
            self.assertTrue(inputs._read(accepted)['testing_provenance'])
            total_groups = total_mass = total_chunks = 0
            sample = None
            for key, item in sorted(report['cases'].items()):
                case = inputs._read(item['path'])
                census_case = source_inputs['case_reports'][key]
                self.assertEqual(len(case['frames']), 121)
                self.assertEqual(case['chunk_size'], 500)
                self.assertFalse(case['anchors_materialized'])
                self.assertIsNone(case['anchor_statistics'])
                next_group = 0
                for frame, original in zip(case['frames'], census_case['frames'], strict=True):
                    self.assertEqual(frame['output_index'], original['output_index'])
                    self.assertEqual(frame['counts'], original['counts'])
                    self.assertEqual(frame['contract'], original['contract'])
                    if frame['contract']['clean'] or frame['contract']['anchor']:
                        self.assertEqual(frame['chunks'], [])
                        self.assertEqual(frame['counts']['candidate_occurrences'], 0)
                    groups = mass = 0
                    for chunk in frame['chunks']:
                        self.assertLessEqual(chunk['group_count'], 500)
                        self.assertEqual(chunk['first_group_id'], next_group)
                        self.assertEqual(chunk['last_group_id'], next_group+chunk['group_count']-1)
                        groups += chunk['group_count']
                        mass += chunk['candidate_occurrences']
                        next_group += chunk['group_count']
                        total_chunks += 1
                        if sample is None:
                            sample = chunk, case['source_geometry']
                    self.assertEqual(groups, frame['counts']['groups'])
                    self.assertEqual(mass, frame['counts']['candidate_occurrences'])
                    total_groups += groups
                    total_mass += mass
                self.assertEqual(next_group, case['counts']['groups'])
            self.assertEqual(total_groups, report['counts']['groups'])
            self.assertEqual(total_mass, report['counts']['candidate_occurrences'])
            self.assertEqual(total_chunks, report['counts']['chunks'])
            self.assertIsNotNone(sample)
            item, geometry_item = sample
            source = leaf.load_source_geometry(geometry_item)
            self.compare_chunk(item, source)
            runner.verify_files(source_inputs['bindings'])
            runner.verify_files(report['input_bindings'])
            runner.verify_files(report['output_bindings'])
            self.assertEqual(runner.sha(census_path), census_pin)

    def test_nonempty_anchors_and_cancellation_materialize_exactly_from_compact_recipe(self):
        t, ids, known, contract, key = geometry_fixture()
        source = SupportedMeanGeometry(contract['case_id'], t, ids, known)
        self.assertEqual(known.shape, (40, 200))
        varied = key.copy()
        varied[:2] = [(1 << 0) | (1 << 12), (1 << 0) | (1 << 48)]
        keys = np.stack((key, varied, np.array([0, 0, 1, 1], np.uint64)))
        masses = np.array([19, 23, 29], np.int64)
        spec = dict(source_hashes={str(i): '0'*64 for i in range(49)},
            source_roster={str(i): str(ids[i]) for i in range(49)})
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            geometry_item = leaf._save_source(output, source, spec,
                {'testing_provenance': 'geometry-only fixture; not a native source receipt'})
            item = leaf._save_chunk(output, 0, 17, keys, masses, contract,
                geometry_item, leaf.selector_binding(), source)
            before = {path: runner.sha(path) for path in (
                item['path'], item['arrays_path'], geometry_item['path'], geometry_item['arrays_path'])}
            restored_source = leaf.load_source_geometry(geometry_item)
            self.assert_exact(restored_source.translations, source.translations)
            self.assert_exact(restored_source.drawing_ids, source.drawing_ids)
            self.assert_exact(restored_source.known_bits, source.known_bits)
            recipe, groups = self.compare_chunk(item, restored_source)
            self.assertEqual(recipe['candidate_occurrences'], 71)
            self.assertEqual([group.group_id for group, _, _ in groups], [17, 18, 19])
            self.assertEqual([group.occurrences for group, _, _ in groups], [19, 23, 29])
            first, second, exterior = [group for group, _, _ in groups]
            self.assertEqual((first.training, len(first.anchors)-first.training), (256, 128))
            self.assertEqual((second.training, len(second.anchors)-second.training), (256, 128))
            self.assertGreater(len(first.stencils[0].weights), 0)
            self.assertEqual(len(first.stencils[1].weights), 0)
            self.assertEqual(len(first.stencils[2].weights), 0)
            self.assertEqual(len(exterior.anchors), 0)
            self.assertTrue(all(len(stencil.weights) == 0 for stencil in exterior.stencils))
            self.assertTrue(groups[2][1]['algebraic_cancellation'])
            self.assertEqual(groups[2][2]['exterior'], [True, True])
            for group, _, identity in groups:
                self.assertFalse(group.anchors.flags.writeable)
                self.assertFalse(group.available.flags.writeable)
                self.assertFalse(identity['empty_noise_stencil_is_native_identity'])
            runner.verify_files(before)


if __name__ == '__main__':
    unittest.main()
