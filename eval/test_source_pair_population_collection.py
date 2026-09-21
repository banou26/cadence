"""Full archive-to-pair census controls using all49 tiny originals/all12 cases."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.clean_opaque_components import _array_sha
from probes import collect_source_pair_population as census
from probes.moving_context_validation import read, save_arrays, sha
from probes.run_regression import atomic_json, SCENE_IDS


def archive_case(root, key):
    directory = root/'sources'/key
    directory.mkdir(parents=True)
    roster = {str(i): 'a' if i < 25 else 'b' for i in range(49)}
    hashes = {str(i): hashlib.sha256((key+str(i)).encode()).hexdigest() for i in range(49)}
    spec = dict(key=key, local_shape=[3, 4], screen_shape=[8, 10], source_hashes=hashes, source_roster=roster)
    poses = np.asarray([[2+i % 2, 2] for i in range(49)], np.int64)
    arrays = dict(translations=poses, drawing_ids=np.asarray(list(roster.values()), dtype='<U1'),
        known_bits=np.zeros((8, 10), np.uint64))
    for art in ('a', 'b'):
        ids = np.asarray([i for i in range(49) if roster[str(i)] == art], np.int64)
        backgrounds = np.broadcast_to((40+ids % 3).astype(np.float32)[:, None, None, None],
            (len(ids), 3, 4, 3)).copy()
        arrays.update({art+'_source_ids': ids, art+'_background_bits': backgrounds.view(np.uint32),
            art+'_visible': np.ones((len(ids), 3, 4), bool),
            art+'_censored': np.zeros((len(ids), 3, 4), bool)})
    payload = save_arrays(directory/'source-contexts.npz', **arrays)
    body = dict(key=key, status='complete_original_contexts_before_queries', source_hashes=hashes,
        source_roster=roster, source_passes=3, query_access=False, context_archive=payload,
        array_hashes={name: _array_sha(value) for name, value in arrays.items()})
    path = directory/'source-report.json'
    atomic_json(path, body, exclusive=True)
    item = dict(key=key, path=str(path), sha256=sha(path),
        arrays_path=str(directory/'source-contexts.npz'), arrays_sha256=payload['sha256'])
    return spec, item


def archive_suite(root):
    cases, sources, bindings = {}, {}, {}
    for scene in SCENE_IDS:
        for condition in ('clean', 'grain'):
            key = scene+'-'+condition
            cases[key], sources[key] = archive_case(root, key)
            item = sources[key]
            bindings.update({item['path']: item['sha256'], item['arrays_path']: item['arrays_sha256']})
    design = dict(status='all_twelve_frozen_before_original_access', policy=census.archived.POLICY,
        cases=cases, producers={})
    atomic_json(root/'suite-design.json', design, exclusive=True)
    marker = dict(status='all_twelve_complete_before_any_query', cases=sources, bindings=bindings,
        suite_design_sha256=sha(root/'suite-design.json'))
    atomic_json(root/'all-sources-frozen.json', marker, exclusive=True)
    report = dict(status='complete_source_only_supported_census', policy=census.archived.POLICY,
        source_cases=sources, suite_design_sha256=sha(root/'suite-design.json'),
        output_bindings={**bindings, str(root/'all-sources-frozen.json'): sha(root/'all-sources-frozen.json')})
    atomic_json(root/'report.json', report, exclusive=True)
    return root/'report.json'


class SourcePairPopulationCollectionTests(unittest.TestCase):
    def test_complete_case_maps_and_disk_catalog_conserve_full_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, item = archive_case(root, 'coast-grain')
            result = census.collect_case(spec, item, root/'case')
            report = read(result['path'])
            self.assertEqual(len(report['pairs']), 48)
            self.assertEqual(result['counts']['total_pixels'], 48*80)
            self.assertEqual(sum(report['partitions'].values()), 48*80)
            self.assertEqual(report['partitions']['artwork_change'], 80)
            self.assertGreater(result['counts']['eligible'], 0)
            groups = {}
            for pair in report['pairs']:
                self.assertEqual(pair['query_source_id'], pair['held_source_id']+1)
                with np.load(pair['arrays_path'], allow_pickle=False) as data:
                    self.assertEqual(set(data.files), {'query_bits', 'held_bits', 'flags', 'fold_keys', 'fold_counts'})
                    self.assertEqual(pair['array_hashes'], {name: _array_sha(data[name]) for name in data.files})
                    for key, mass in zip(data['fold_keys'], data['fold_counts']):
                        groups[int(key)] = groups.get(int(key), 0)+int(mass)
            self.assertEqual(result['catalog'], dict(distinct_folds=len(groups), occurrences=sum(groups.values())))
            for path, expected in result['output_bindings'].items():
                self.assertEqual(sha(path), expected)
            self.assertEqual(len(result['output_bindings']), 50)
            with self.assertRaises(FileExistsError):
                census.collect_case(spec, item, root/'case')

    def test_source_archive_mutation_refuses_before_case_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec, item = archive_case(root, 'desk-clean')
            Path(item['arrays_path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                census.collect_case(spec, item, root/'case')
            self.assertFalse((root/'case').exists())

    def test_source_only_subset_load_does_not_open_native_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = archive_suite(Path(tmp))
            result = census.load_source_census(path, sha(path))
            self.assertEqual(len(result['cases']), 12)
            self.assertEqual(len(result['bindings']), 27)
            self.assertTrue(all('/maps/' not in name for name in result['bindings']))
            self.assertFalse(census.POLICY['inherited_native_graph_rechecked'])
            self.assertFalse(census.POLICY['v26_population_claim'])
            self.assertFalse(census.POLICY['source_pairs_are_native_validation'])

    def test_source_marker_graph_mismatch_and_wrong_report_pin_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = archive_suite(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                census.load_source_census(path, '0'*64)
            marker_path = path.parent/'all-sources-frozen.json'
            marker = read(marker_path)
            marker['bindings'].pop(next(iter(marker['bindings'])))
            atomic_json(marker_path, marker)
            report = read(path)
            report['output_bindings'][str(marker_path)] = sha(marker_path)
            atomic_json(path, report)
            with self.assertRaisesRegex(ValueError, 'archive graph'):
                census.load_source_census(path, sha(path))

    def test_all_twelve_end_to_end_then_fresh_output_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = archive_suite(root/'source')
            args = SimpleNamespace(source_census=path, source_census_sha256=sha(path), out=root/'out')
            result = census.run(args)
            self.assertEqual(result['status'], 'complete_all12_original_pair_census')
            self.assertEqual(len(result['cases']), 12)
            self.assertEqual(result['counts']['total_pixels'], 12*48*80)
            self.assertEqual(len(list(args.out.glob('cases/*/pair-*.npz'))), 576)
            self.assertEqual(len(list(args.out.glob('cases/*/folds.sqlite3'))), 12)
            self.assertEqual(len(result['output_bindings']), 601)
            self.assertEqual(result['counts']['eligible']+result['counts']['unavailable'], 12*48*80)
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                census.run(args)

    def test_final_input_change_leaves_partial_without_complete_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = archive_suite(root/'source')
            args = SimpleNamespace(source_census=path, source_census_sha256=sha(path), out=root/'out')
            inputs = census.load_source_census(path, sha(path))
            visits = []
            def collect(spec, item, directory):
                result = census.collect_case(spec, item, directory)
                visits.append(spec['key'])
                if len(visits) == 12:
                    path.write_bytes(b'changed after census')
                return result
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                census.run(args, input_loader=lambda *a: inputs, case_collector=collect)
            self.assertEqual(len(visits), 12)
            self.assertFalse((args.out/'report.json').exists())
            self.assertEqual(len(list(args.out.glob('cases/*/pair-*.npz'))), 576)


if __name__ == '__main__':
    unittest.main()
