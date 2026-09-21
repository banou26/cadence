"""Tiny real-source V26 census controls; never load accepted/native datasets."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_context_population_collection import source_spec
from probes import supported_context_v26_case as census
from probes.audit_v15_scenes import geometry
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json
from probes.supported_context_population import REASONS


def fixture(root, clean=False):
    case, originals, calls, spec = source_spec(clean)
    source = census.collect_sources(spec, root/'sources', source_factory=lambda _: case)
    shape = tuple(spec['screen_shape'])
    current = np.ones(shape, bool)
    incoming = current.copy()
    incoming[0, 0] = False
    for name, known in (('anchor', current), ('intermediate', incoming)):
        np.savez_compressed(root/(name+'.npz'), known=known, error=np.array([object()], object))
    matrices = np.stack([source.local_to_screen for source in originals])
    identities = [source.drawing_id for source in originals]
    masks = []
    for index in range(121):
        sid, art, position = geometry(index, matrices, identities)
        path = root/('anchor.npz' if index % 5 == 0 else 'intermediate.npz')
        known = current if index % 5 == 0 else incoming
        masks.append(dict(output_index=index, path=str(path), sha256=sha(path), array='known',
            expected_support_sha256=census._array_sha(known), source_id=sid,
            drawing_id=art, query_translation=list(map(int, position))))
    spec['masks'] = masks
    queries = []

    def background(index):
        queries.append(index)
        return originals[index*24//60].background

    provider = SimpleNamespace(visibility=np.ones(shape, bool), background=background)
    return case, originals, calls, spec, source, provider, queries


class SupportedContextV26CaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.case, self.originals, self.calls, self.spec, self.source,
            self.provider, self.queries) = fixture(self.root)
        self.output = self.root/'frames'

    def collect(self, **kwargs):
        return census.collect_case(self.spec, self.source, self.output, rows=1,
            source_factory=lambda _: self.case, query_factory=lambda _: self.provider, **kwargs)

    def test_fresh_v26_full121_current_masks_and_all_disabled_anchor_mass(self):
        with patch('probes.collect_supported_context_population.collect_case',
                side_effect=AssertionError('old V25 collection must not run')):
            item = self.collect()
        report = read(item['path'])
        bound = census.verify_case_outputs(item, self.spec, self.source)
        self.assertEqual(report['status'], census.STATUS)
        self.assertEqual(report['policy']['accepted_revision'], 'V26')
        self.assertFalse(report['policy']['reused_v25_query_archives'])
        self.assertEqual(self.queries, [i for i in range(121) if i % 5])
        self.assertEqual(len(report['frames']), 121)
        self.assertEqual(sum(frame['contract']['anchor'] for frame in report['frames']), 25)
        size = int(np.prod(self.spec['screen_shape']))
        self.assertEqual(report['counts']['total_pixels'], 121*size)
        self.assertEqual(report['counts']['accepted_supported'], 25*size+96*(size-1))
        self.assertGreater(report['counts']['both_exterior_candidates'], 0)
        for index, frame in enumerate(report['frames']):
            self.assertEqual(frame['supported_sha256'], self.spec['masks'][index]['expected_support_sha256'])
            self.assertEqual(sum(frame['counts']['reasons'].values()), size)
            self.assertEqual(frame['held_original_fingerprint'], self.spec['source_hashes'][str(index*24//60)])
            if index % 5 == 0:
                self.assertEqual(frame['counts']['accepted_supported'], size)
                self.assertEqual(frame['counts']['candidate_occurrences'], 0)
                self.assertEqual(frame['counts']['reasons']['unsupported'], 0)
                with np.load(frame['arrays_path'], allow_pickle=False) as archive:
                    self.assertEqual(set(archive.files), {'reason', 'packed_states', 'group_keys', 'group_counts'})
            else:
                self.assertEqual(frame['counts']['reasons']['unsupported'], 1)
        self.assertEqual(len(item['output_bindings']), 121)
        self.assertTrue(set(report['input_bindings']).issubset(bound))
        with np.load(self.root/'anchor.npz', allow_pickle=False) as archive:
            with self.assertRaises(ValueError):
                archive['error']

    def test_current_hash_not_incoming_support_hash_is_mandatory(self):
        self.spec['masks'][0]['expected_support_sha256'] = self.spec['masks'][1]['expected_support_sha256']
        with self.assertRaisesRegex(ValueError, 'CURRENT V26 support_sha256'):
            self.collect()
        self.assertFalse(self.queries)
        self.assertFalse((self.output/'report.json').exists())

    def test_clean_frame_census_uses_current_masks_without_source_or_query_factory(self):
        self.spec['clean_confirmed'] = True
        item = census.collect_case(self.spec, self.source, self.output, rows=1,
            source_factory=lambda _: self.fail('disabled clean frame opened source'),
            query_factory=lambda _: self.fail('disabled clean frame opened query'))
        report = read(item['path'])
        self.assertEqual(report['counts']['candidate_occurrences'], 0)
        self.assertEqual(sum(frame['contract']['anchor'] for frame in report['frames']), 25)
        self.assertEqual(sum(frame['counts']['reasons']['unsupported'] for frame in report['frames']), 96)
        census.verify_case_outputs(item, self.spec, self.source)

    def test_metadata_clock_artwork_geometry_and_missing_final_frame_fail_before_query(self):
        original = deepcopy(self.spec)
        for fault in ('missing', 'index', 'source', 'art', 'geometry', 'array', 'hash_field'):
            self.spec = deepcopy(original)
            if fault == 'missing':
                self.spec['masks'].pop()
            elif fault == 'index':
                self.spec['masks'][1]['output_index'] = 2
            elif fault == 'source':
                self.spec['masks'][1]['source_id'] = 4
            elif fault == 'art':
                self.spec['masks'][1]['drawing_id'] = 'missing'
            elif fault == 'geometry':
                self.spec['masks'][1]['query_translation'][0] += 1
            elif fault == 'array':
                self.spec['masks'][1]['array'] = 'error'
            else:
                self.spec['masks'][1]['accepted_support_sha256'] = self.spec['masks'][1].pop('expected_support_sha256')
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.collect()
            self.assertFalse(self.output.exists())
            self.assertFalse(self.queries)

    def test_corrupted_held_original_is_refused_before_query(self):
        self.originals[0].image[0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'held original changed'):
            self.collect()
        self.assertFalse(self.queries)
        self.assertFalse((self.output/'report.json').exists())

    def test_incomplete_held_self_membership_cannot_reduce_candidate_cohort(self):
        actual = census._context

        def damaged(*args, **kwargs):
            value = actual(*args, **kwargs)
            visible = value['visible'] & census.contexts.canvas(args[2], args[4], value['visible'].shape)
            value['bits'][visible] &= ~np.uint64(1)
            return value

        with patch.object(census, '_context', side_effect=damaged), self.assertRaisesRegex(ValueError, 'held-self'):
            self.collect()
        self.assertFalse(self.queries)
        self.assertFalse((self.output/'report.json').exists())

    def test_late_source_input_change_prevents_completed_report(self):
        actual = self.provider.background

        def change(index):
            value = actual(index)
            if index == 119:
                with Path(self.source['path']).open('a') as stream:
                    stream.write(' ')
            return value

        self.provider.background = change
        with self.assertRaises(ValueError):
            self.collect()
        self.assertTrue((self.output/'00120.npz').exists())
        self.assertFalse((self.output/'report.json').exists())

    def test_late_used_mask_change_prevents_completed_report(self):
        calls = []

        def reader(path, shape):
            value = census.known_only(path, shape)
            calls.append(path)
            if len(calls) == 121:
                np.savez_compressed(self.root/'intermediate.npz', known=np.zeros(shape, bool))
            return value

        with self.assertRaises(ValueError):
            self.collect(mask_reader=reader)
        self.assertEqual(len(calls), 121)
        self.assertFalse((self.output/'report.json').exists())

    def test_late_early_output_change_prevents_completed_report(self):
        calls = []

        def reader(path, shape):
            value = census.known_only(path, shape)
            calls.append(path)
            if len(calls) == 121:
                np.savez_compressed(self.output/'00000.npz', reason=np.array([0], np.uint8))
            return value

        with self.assertRaises(ValueError):
            self.collect(mask_reader=reader)
        self.assertFalse((self.output/'report.json').exists())

    def test_late_caller_registry_mutation_is_not_accepted_as_new_contract(self):
        calls = []

        def reader(path, shape):
            value = census.known_only(path, shape)
            calls.append(path)
            if len(calls) == 121:
                self.spec['masks'][0]['expected_support_sha256'] = '0'*64
            return value

        with self.assertRaisesRegex(ValueError, 'metadata'):
            self.collect(mask_reader=reader)
        self.assertFalse((self.output/'report.json').exists())

    def test_final_query_exception_retains_partial_outputs_without_success(self):
        actual = self.provider.background

        def fail(index):
            if index == 119:
                raise ValueError('late query failure')
            return actual(index)

        self.provider.background = fail
        with self.assertRaisesRegex(ValueError, 'late query failure'):
            self.collect()
        self.assertTrue((self.output/'00118.npz').exists())
        self.assertFalse((self.output/'report.json').exists())

    def test_rebound_report_wrong_geometry_mask_counts_or_artifact_is_refused(self):
        item = self.collect()
        original = read(item['path'])
        for fault in ('missing', 'held_position', 'query_position', 'support_hash', 'count', 'artifact'):
            report = deepcopy(original)
            if fault == 'missing':
                report['frames'].pop()
            elif fault == 'held_position':
                report['frames'][1]['contract']['held_position'][0] += 1
            elif fault == 'query_position':
                report['frames'][1]['contract']['query_position'][0] += 1
            elif fault == 'support_hash':
                report['frames'][0]['supported_sha256'] = '0'*64
            elif fault == 'count':
                report['frames'][0]['counts']['reasons']['unsupported'] += 1
            else:
                report['frames'][0]['arrays_path'] = report['frames'][1]['arrays_path']
            atomic_json(Path(item['path']), report)
            changed = dict(item, sha256=sha(item['path']))
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                census.verify_case_outputs(changed, self.spec, self.source)

    def test_verifier_rehashes_previously_completed_inputs_and_outputs(self):
        item = self.collect()
        original = (self.root/'intermediate.npz').read_bytes()
        np.savez_compressed(self.root/'intermediate.npz', known=np.zeros(self.spec['screen_shape'], bool))
        with self.assertRaises(ValueError):
            census.verify_case_outputs(item, self.spec, self.source)
        with (self.root/'intermediate.npz').open('wb') as stream:
            stream.write(original)
        np.savez_compressed(self.output/'00000.npz', reason=np.array([0], np.uint8))
        with self.assertRaises(ValueError):
            census.verify_case_outputs(item, self.spec, self.source)


if __name__ == '__main__':
    unittest.main()
