from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval.test_accepted_context_stream import resources, prepare_control
from probes import collect_paired_mean_sources as pack
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json


KEYS = tuple(scene+'-'+condition for scene in
    ('coast', 'courtyard-lift', 'desk', 'entry', 'forest-scout', 'platform') for condition in ('clean', 'grain'))


class PairedMeanSourcePackTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.roster = {str(i): 'a' if i < 25 else 'b' for i in range(49)}
        self.hashes = {str(i): format(i, '064x') for i in range(49)}
        self.cases = {key: (None, dict(source_roster=self.roster))+(None,)*5+(
            dict(screen_shape=[2, 3], local_shape=[2, 4], source_hashes=self.hashes),) for key in KEYS}
        leaf = self.root/'input.json'
        atomic_json(leaf, dict(original='unit only'))
        self.inputs = dict(cases=self.cases, bindings={str(leaf): sha(leaf)}, producers={},
            references={name: {} for name in ('v16', 'v21', 'v23', 'v24', 'v25', 'v26')},
            corpus_sha256='1'*64, opaque_cases={key: {} for key in KEYS})
        self.calls = []
        self.args = SimpleNamespace(out=self.root/'pack')

    def fake_case(self, key, row, opaque, directory):
        self.assertTrue((self.args.out/'suite-design.json').exists())
        self.assertFalse((self.args.out/'all-original-means-frozen.json').exists())
        self.calls.append(key)
        directory.mkdir(parents=True)
        entries, archive_bindings = {}, {}
        for art in ('a', 'b'):
            path = directory/(art+'.npz')
            path.write_bytes(b'unit only source archive, not real npz')
            ids = [i for i in range(49) if self.roster[str(i)] == art]
            entries[art] = dict(path=str(path), sha256=sha(path), drawing_id=art, source_ids=ids,
                source_fingerprints=[self.hashes[str(i)] for i in ids],
                screen_shape=[2, 3], local_shape=[2, 4])
            archive_bindings[str(path)] = sha(path)
        source_path = directory/'report.json'
        source_report = dict(status='complete_original_only_context_means', key=key,
            source_hashes=self.hashes, source_roster=self.roster, originals_per_pass=49,
            additional_original_passes=1, query_target_access=False, tables=entries,
            evidence_bindings=self.inputs['bindings'], output_bindings=archive_bindings)
        atomic_json(source_path, source_report)
        source_item = dict(path=str(source_path), sha256=sha(source_path), report=source_report)
        detail = dict(status='complete_original_only_mean_case', key=key, policy=pack.POLICY,
            query_target_access=False, original_frames_per_pass=49, inherited_original_passes=10,
            additional_mean_original_passes=1, source_hashes=self.hashes, source_roster=self.roster,
            source_tables=source_item, opaque_bindings={}, bindings={**self.inputs['bindings'],
                **archive_bindings, str(source_path): source_item['sha256']})
        path = directory/'case-report.json'
        atomic_json(path, detail)
        return dict(path=str(path), sha256=sha(path), report=detail)

    def run_pack(self, collector=None):
        return pack.run(self.args, input_loader=lambda: self.inputs,
            case_collector=self.fake_case if collector is None else collector)

    def test_all12_sources_globally_freeze_before_completion(self):
        report = self.run_pack()
        self.assertEqual(sorted(self.calls), sorted(KEYS))
        self.assertEqual(report['status'], 'complete_all12_original_mean_evidence')
        self.assertFalse(report['policy']['native_candidate'])
        self.assertEqual(read(self.args.out/'report.json'), report)
        self.assertEqual(len(report['cases']), 12)

    def test_resource_plan_and_refusal_before_first_case(self):
        plan = pack.resource_plan(self.cases)
        self.assertEqual(plan['workers'], 1)
        self.assertLess(plan['peak_planning_bytes'], pack.MAX_MEMORY)
        with patch.object(pack, 'MAX_MEMORY', 1), self.assertRaisesRegex(ValueError, 'resource'):
            self.run_pack()
        self.assertFalse(self.calls)
        self.assertFalse(self.args.out.exists())

    def test_incomplete_roster_or_missing_v26_refuses_before_source(self):
        del self.inputs['references']['v26']
        with self.assertRaises(ValueError):
            self.run_pack()
        self.assertFalse(self.calls)
        with self.assertRaises(ValueError):
            pack.resource_plan({key: row for key, row in self.cases.items() if key != 'coast-clean'})

    def test_interruption_preserves_partial_cases_without_global_success(self):
        def interrupted(*args):
            if len(self.calls) == 5:
                raise RuntimeError('source interruption')
            return self.fake_case(*args)
        with self.assertRaisesRegex(RuntimeError, 'source interruption'):
            self.run_pack(interrupted)
        self.assertEqual(len(self.calls), 5)
        self.assertFalse((self.args.out/'report.json').exists())
        self.assertFalse((self.args.out/'all-original-means-frozen.json').exists())

    def test_late_input_mutation_refuses_complete_report(self):
        def changed(*args):
            item = self.fake_case(*args)
            if len(self.calls) == 12:
                Path(next(iter(self.inputs['bindings']))).write_bytes(b'changed')
            return item
        with self.assertRaises(ValueError):
            self.run_pack(changed)
        self.assertFalse((self.args.out/'report.json').exists())

    def test_real_tiny_source_case_collects_and_reloads_all_originals(self):
        data = resources(self.root, clean=False)
        prepared = prepare_control(data)
        before = dict(data.sources.calls)
        with patch.object(pack, 'prepare_trial_case', return_value=(None, prepared, {}, {})):
            item = pack.collect_case('entry-grain', data.row, {}, self.root/'tiny')
        self.assertTrue(all(data.sources.calls[i] == before[i]+1 for i in range(49)))
        self.assertEqual(item['report']['source_hashes'], dict(prepared.fit['source_hashes']))
        self.assertEqual(read(item['path']), item['report'])
        bindings = pack.verify_case_receipt(item, 'entry-grain', data.row,
            self.root/'tiny', dict(prepared.input_bindings))
        self.assertIn(item['path'], bindings)

    def test_disk_receipt_must_match_returned_complete_metadata(self):
        def changed(*args):
            item = self.fake_case(*args)
            atomic_json(Path(item['path']), dict(item['report'], status='not complete'))
            item['sha256'] = sha(item['path'])
            return item
        with self.assertRaisesRegex(ValueError, 'disk-bound'):
            self.run_pack(changed)
        self.assertFalse((self.args.out/'report.json').exists())

    def test_rebound_wrong_source_counts_cannot_complete(self):
        def changed(*args):
            item = self.fake_case(*args)
            item['report']['original_frames_per_pass'] = 48
            atomic_json(Path(item['path']), item['report'])
            item['sha256'] = sha(item['path'])
            return item
        with self.assertRaisesRegex(ValueError, 'disk-bound'):
            self.run_pack(changed)
        self.assertFalse((self.args.out/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
