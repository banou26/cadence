"""Tiny genuine V26 census-to-recipe tests, without native data or residuals."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.clean_opaque_components import _array_sha
from eval.test_supported_context_v26_case import fixture
from probes import freeze_supported_mean_case as freezer
from probes import supported_context_v26_case as census
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json


class SupportedMeanCaseRecipeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.case, _, _, self.spec, self.source, provider, _ = fixture(self.root)
        self.receipt = census.collect_case(self.spec, self.source, self.root/'census', rows=1,
            source_factory=lambda _: self.case, query_factory=lambda _: provider)
        self.output = self.root/'recipes'

    def freeze(self, **kwargs):
        return freezer.freeze_case(self.spec, self.source, self.receipt, self.output, **kwargs)

    def first_chunk(self, item):
        return next(chunk for frame in read(item['path'])['frames'] for chunk in frame['chunks'])

    def test_all121_real_frames_exact_mass_without_search_or_native_decode(self):
        before = deepcopy((self.spec, self.source, self.receipt))
        actual_load = np.load
        native = {row['path'] for row in self.spec['masks']}
        selected = []
        source_fields = {'translations', 'drawing_ids', 'known_bits', 'a_source_ids', 'b_source_ids'}

        class Archive:
            def __init__(inner, archive, original):
                inner.archive, inner.original = archive, original
            def __enter__(inner):
                return inner
            def __exit__(inner, *args):
                return inner.archive.__exit__(*args)
            def __getattr__(inner, name):
                return getattr(inner.archive, name)
            def __getitem__(inner, key):
                if inner.original:
                    self.assertIn(key, source_fields)
                    selected.append(key)
                return inner.archive[key]

        def guarded(path, *args, **kwargs):
            self.assertNotIn(str(path), native, 'native known/error NPZ must never be decoded')
            return Archive(actual_load(path, *args, **kwargs), str(path) == self.source['arrays_path'])

        with patch.object(freezer.np, 'load', side_effect=guarded), patch.object(
                freezer.geometry.SupportedMeanGeometry, 'freeze_group', side_effect=AssertionError('anchors materialized')):
            item = self.freeze(rows=1, chunk_size=1)
            bound = freezer.verify_case_outputs(item, self.spec, self.source, self.receipt)
        report, original = read(item['path']), read(self.receipt['path'])
        self.assertEqual((self.spec, self.source, self.receipt), before)
        self.assertEqual(len(report['frames']), 121)
        self.assertEqual(report['counts']['disabled_frames'], 25)
        self.assertFalse(report['anchors_materialized'])
        self.assertIsNone(report['anchor_statistics'])
        self.assertTrue(all(type(value) is int for value in report['counts'].values()))
        self.assertEqual([row['counts'] for row in report['frames']], [row['counts'] for row in original['frames']])
        for name in census.TOTALS:
            self.assertEqual(report['counts'][name], original['counts'][name])
        self.assertGreater(report['counts']['both_exterior_candidates'], 0)
        self.assertGreater(report['counts']['non_both_exterior_candidates'], 0)
        self.assertEqual(report['counts']['groups'], sum(row['counts']['groups'] for row in original['frames']))
        self.assertEqual(set(selected), source_fields)
        self.assertFalse(set(item['output_bindings']) & set(item['input_bindings']))
        self.assertTrue(set(item['output_bindings']) <= set(bound))
        self.assertTrue(all(Path(path).is_relative_to(self.output) for path in item['output_bindings']))

    def test_clean_recipe_retains_disabled_mass_and_has_no_chunks(self):
        self.spec['clean_confirmed'] = True
        self.receipt = census.collect_case(self.spec, self.source, self.root/'clean-census', rows=1,
            source_factory=lambda _: self.fail('disabled source opened'),
            query_factory=lambda _: self.fail('disabled query opened'))
        item = self.freeze()
        report = read(item['path'])
        self.assertEqual(report['counts']['frames'], 121)
        self.assertEqual(report['counts']['disabled_frames'], 121)
        self.assertEqual(report['counts']['groups'], 0)
        self.assertEqual(report['counts']['candidate_occurrences'], 0)
        self.assertEqual(report['counts']['chunks'], 0)
        self.assertEqual(len(item['output_bindings']), 2)
        self.assertIsNone(report['anchor_statistics'])
        freezer.verify_case_outputs(item, self.spec, self.source, self.receipt)

    def test_chunk_roundtrip_keeps_cancelled_exterior_and_noanchor_groups(self):
        item = self.freeze(chunk_size=500)
        report = read(item['path'])
        source = freezer.load_source_geometry(report['source_geometry'])
        chunk = self.first_chunk(item)
        recipe = freezer.load_chunk(chunk)
        result = freezer.materialize_chunk(chunk, source)
        self.assertEqual(len(result), chunk['group_count'])
        for i, (group, search, identity) in enumerate(result):
            expected = source.freeze_group(recipe['contract'], recipe['group_keys'][i],
                int(recipe['group_counts'][i]), group_id=recipe['first_group_id']+i)
            self.assertEqual((group.group_id, group.occurrences), (expected[0].group_id, expected[0].occurrences))
            self.assertEqual((search, identity), expected[1:])
            np.testing.assert_array_equal(group.anchors, expected[0].anchors)
            np.testing.assert_array_equal(group.available, expected[0].available)
            for actual_stencil, expected_stencil in zip(group.stencils, expected[0].stencils):
                for field in ('source_ids', 'offsets', 'weights'):
                    np.testing.assert_array_equal(getattr(actual_stencil, field), getattr(expected_stencil, field))
        self.assertTrue(any(all(identity['exterior']) for _, _, identity in result))
        self.assertTrue(any(search['algebraic_cancellation'] for _, search, _ in result))
        # The real tiny census has constant placement and identical Q/H sets;
        # it supplies cancellation evidence, not a nonempty-no-anchor witness.
        self.assertTrue(all(not len(group.stencils[0].weights) for group, _, _ in result))
        for array in (recipe['group_keys'], recipe['group_counts'], source.translations, source.known_bits):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        self.assertEqual(sum(group.occurrences for group, _, _ in result), chunk['candidate_occurrences'])

    def test_explicit_synthetic_nonempty_recipe_retains_noanchor_mass(self):
        source = freezer._source(self.spec, self.source)
        output = self.root/'synthetic-recipe'
        output.mkdir()
        geometry_item = freezer._save_source(output, source, self.spec, self.source)
        contract = read(self.receipt['path'])['frames'][1]['contract']
        # This is a geometry-only recipe control, not a claim that the census
        # observed this alternate query context. Both IDs are the held artwork.
        keys = np.array([[1 << 2, 1 << 0, 0, 0]], np.uint64)
        chunk = freezer._save_chunk(output, 0, 0, keys, np.array([7], np.int64),
            contract, geometry_item, freezer.selector_binding(), source)
        result = freezer.materialize_chunk(chunk, source)
        self.assertEqual(len(result), 1)
        group, search, identity = result[0]
        self.assertEqual(group.occurrences, 7)
        self.assertEqual(identity['occurrences'], 7)
        self.assertGreater(len(group.stencils[0].weights), 0)
        self.assertFalse(search['algebraic_cancellation'])
        self.assertEqual(len(group.anchors), 0)

    def test_chunk_size_does_not_change_group_order_or_population(self):
        first = self.freeze(chunk_size=1)
        self.output = self.root/'other-recipes'
        second = self.freeze(chunk_size=500)

        def population(item):
            return [(recipe['contract']['output_index'], recipe['first_group_id']+i,
                key.tolist(), int(mass)) for frame in read(item['path'])['frames'] for chunk in frame['chunks']
                for recipe in [freezer.load_chunk(chunk)]
                for i, (key, mass) in enumerate(zip(recipe['group_keys'], recipe['group_counts']))]
        self.assertEqual(population(first), population(second))
        self.assertEqual(first['counts']['candidate_occurrences'], second['counts']['candidate_occurrences'])

    def test_missing_final_census_frame_refused_before_output(self):
        report = read(self.receipt['path'])
        report['frames'].pop()
        atomic_json(Path(self.receipt['path']), report)
        self.receipt['sha256'] = sha(self.receipt['path'])
        with self.assertRaises(ValueError):
            self.freeze()
        self.assertFalse(self.output.exists())

    def test_missing_frozen_group_cannot_pass_rebound_report(self):
        item = self.freeze(chunk_size=500)
        report = read(item['path'])
        next(frame for frame in report['frames'] if frame['chunks'])['chunks'].clear()
        atomic_json(Path(item['path']), report)
        item['sha256'] = sha(item['path'])
        with self.assertRaisesRegex(ValueError, 'missing recipe group'):
            freezer.verify_case_outputs(item, self.spec, self.source, self.receipt)

    def test_chunk_array_corruption_cannot_pass_rebound_container_hash(self):
        item = self.freeze()
        chunk = deepcopy(self.first_chunk(item))
        recipe = freezer.load_chunk(chunk)
        masses = recipe['group_counts'].copy()
        masses[0] += 1
        np.savez_compressed(chunk['arrays_path'], group_keys=recipe['group_keys'], group_counts=masses)
        chunk['arrays_sha256'] = sha(chunk['arrays_path'])
        metadata = read(chunk['path'])
        metadata['arrays_sha256'] = chunk['arrays_sha256']
        atomic_json(Path(chunk['path']), metadata)
        chunk['sha256'] = sha(chunk['path'])
        with self.assertRaisesRegex(ValueError, 'array fingerprints'):
            freezer.load_chunk(chunk)

    def test_source_certification_hash_and_high_source_bits_refused(self):
        with np.load(self.source['arrays_path'], allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays['known_bits'] = arrays['known_bits'].copy()
        arrays['known_bits'][0, 0] |= np.uint64(1 << 49)
        np.savez_compressed(self.source['arrays_path'], **arrays)
        self.source['arrays_sha256'] = sha(self.source['arrays_path'])
        report = read(self.source['path'])
        report['context_archive']['sha256'] = self.source['arrays_sha256']
        atomic_json(Path(self.source['path']), report)
        self.source['sha256'] = sha(self.source['path'])
        with self.assertRaisesRegex(ValueError, 'certification array fingerprint'):
            freezer._source(self.spec, self.source)
        report['array_hashes']['known_bits'] = _array_sha(arrays['known_bits'])
        atomic_json(Path(self.source['path']), report)
        self.source['sha256'] = sha(self.source['path'])
        with self.assertRaisesRegex(ValueError, 'only49 source bits'):
            freezer._source(self.spec, self.source)

    def test_selector_runtime_change_refuses_materialization(self):
        item = self.freeze()
        source = freezer.load_source_geometry(read(item['path'])['source_geometry'])
        actual = freezer.selector_binding
        with patch.object(freezer, 'selector_binding', side_effect=lambda: dict(actual(), numpy='changed')):
            with self.assertRaisesRegex(ValueError, 'selector code, search or NumPy'):
                freezer.materialize_chunk(self.first_chunk(item), source)

    def test_wrong_source_geometry_refuses_materialization(self):
        item = self.freeze()
        source = freezer.load_source_geometry(read(item['path'])['source_geometry'])
        wrong = freezer.geometry.SupportedMeanGeometry(source.case_id, source.translations+1,
            source.drawing_ids, source.known_bits)
        with self.assertRaisesRegex(ValueError, 'exact frozen source geometry'):
            freezer.materialize_chunk(self.first_chunk(item), wrong)

    def test_rebound_recipe_bad_position_bits_or_group_id_refused(self):
        item = self.freeze()
        source = freezer.load_source_geometry(read(item['path'])['source_geometry'])
        original_chunk = self.first_chunk(item)
        original_recipe = freezer.load_chunk(original_chunk)
        original_metadata = read(original_chunk['path'])
        for fault in ('position', 'source_bit', 'group_id_overflow'):
            with self.subTest(fault=fault):
                chunk, metadata = deepcopy(original_chunk), deepcopy(original_metadata)
                keys = original_recipe['group_keys'].copy()
                masses = original_recipe['group_counts']
                if fault == 'position':
                    metadata['contract']['query_position'][0] += 1
                elif fault == 'source_bit':
                    keys[0, 0] = np.uint64(1 << 63)
                else:
                    chunk['first_group_id'] = metadata['first_group_id'] = (1 << 63)-1
                    chunk['last_group_id'] = chunk['first_group_id']+chunk['group_count']-1
                np.savez_compressed(chunk['arrays_path'], group_keys=keys, group_counts=masses)
                chunk['arrays_sha256'] = metadata['arrays_sha256'] = sha(chunk['arrays_path'])
                metadata['array_hashes'] = dict(group_keys=_array_sha(keys), group_counts=_array_sha(masses))
                atomic_json(Path(chunk['path']), metadata)
                chunk['sha256'] = sha(chunk['path'])
                with self.assertRaises(ValueError):
                    freezer.materialize_chunk(chunk, source)

    def test_late_input_mutation_prevents_completion(self):
        actual = freezer.frames.load_frame_groups
        original = read(self.receipt['path'])['frames'][0]['arrays_path']
        def changed(frame, *args, **kwargs):
            result = actual(frame, *args, **kwargs)
            if frame['output_index'] == 120:
                Path(original).write_bytes(Path(original).read_bytes()+b'late mutation')
            return result
        with patch.object(freezer.frames, 'load_frame_groups', side_effect=changed), self.assertRaises(ValueError):
            self.freeze()
        self.assertFalse((self.output/'report.json').exists())
        self.assertEqual(read(self.output/'partial.json')['status'], 'incomplete')

    def test_late_output_mutation_prevents_completion(self):
        actual = freezer.frames.load_frame_groups
        def changed(frame, *args, **kwargs):
            result = actual(frame, *args, **kwargs)
            if frame['output_index'] == 120:
                path = self.output/'chunks/00000.npz'
                path.write_bytes(path.read_bytes()+b'late mutation')
            return result
        with patch.object(freezer.frames, 'load_frame_groups', side_effect=changed), self.assertRaises(ValueError):
            self.freeze()
        self.assertFalse((self.output/'report.json').exists())

    def test_caller_metadata_change_is_detected(self):
        actual = freezer.frames.load_frame_groups
        def changed(frame, *args, **kwargs):
            result = actual(frame, *args, **kwargs)
            if frame['output_index'] == 120:
                self.spec['unbound_mutation'] = True
            return result
        with patch.object(freezer.frames, 'load_frame_groups', side_effect=changed), \
                self.assertRaisesRegex(ValueError, 'caller census/source metadata'):
            self.freeze()
        self.assertFalse((self.output/'report.json').exists())

    def test_fresh_output_and_integer_limits(self):
        for options in ({'chunk_size': 0}, {'chunk_size': 501}, {'chunk_size': True},
                        {'rows': False}, {'rows': 257}, {'rows': 2**70}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.freeze(**options)
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh recipe'):
            self.freeze()

    def test_extreme_source_offset_refused_before_numpy_wrap(self):
        source = freezer._source(self.spec, self.source)
        positions = np.full((49, 2), 1 << 62, np.int64)
        extreme = freezer.geometry.SupportedMeanGeometry(source.case_id, positions,
            source.drawing_ids, source.known_bits)
        contract = read(self.receipt['path'])['frames'][0]['contract']
        contract['query_position'] = [-(1 << 62), 0]
        with self.assertRaisesRegex(ValueError, 'offset exceeds int64'):
            freezer._validate_keys(np.empty((0, 4), np.uint64), np.empty(0, np.int64), contract, extreme)


if __name__ == '__main__':
    unittest.main()
