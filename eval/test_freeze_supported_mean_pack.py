"""Explicit synthetic orchestration controls, not native geometry evidence."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from probes import freeze_supported_mean_pack as runner
from probes.run_regression import SCENE_IDS, atomic_json, read, sha


def inputs_at(root):
    census = root/'census.json'
    dependency = root/'dependency.txt'
    dependency.write_text('synthetic source-only input')
    atomic_json(census, {'synthetic': True})
    cases, reports, sources, receipts = {}, {}, {}, {}
    totals = {name: 0 for name in runner.CENSUS_COUNTS}
    for scene in SCENE_IDS:
        for condition in ('clean', 'grain'):
            key = scene+'-'+condition
            clean = condition == 'clean'
            cases[key] = dict(key=key, screen_shape=[8, 8], clean_confirmed=clean)
            frames = []
            for index in range(121):
                active = not clean and index % 5 != 0
                counts = dict(total_pixels=64, accepted_supported=62,
                    candidate_occurrences=8 if active else 0,
                    both_exterior_candidates=3 if active else 0,
                    non_both_exterior_candidates=5 if active else 0,
                    groups=2 if active else 0)
                frames.append(dict(output_index=index, counts=counts))
            counts = {name: sum(frame['counts'][name] for frame in frames)
                      for name in runner.CENSUS_COUNTS}
            reports[key] = dict(frames=frames, counts=counts)
            sources[key] = dict(key=key, synthetic=True)
            receipts[key] = dict(key=key, synthetic=True)
            for name, count in counts.items():
                totals[name] += count
    return dict(census_report=str(census), census_sha256=sha(census),
        cases=cases, source_cases=sources, case_receipts=receipts, case_reports=reports,
        bindings={str(census): sha(census), str(dependency): sha(dependency)},
        producers={}, counts=totals, accepted_run=str(root/'synthetic-v26'),
        accepted_receipts={'explicit_synthetic': True}, corpus_sha256='0'*64)


class SupportedMeanPackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = inputs_at(self.root)
        self.output = self.root/'geometry'
        self.calls = []
        for name, kwargs in (
                ('print', {'create': True}),
                ('freeze_producers', {'return_value': {}}),
                ('verify_producers', {})):
            mocked = patch.object(runner, name, **kwargs)
            mocked.start(); self.addCleanup(mocked.stop)
        mocked = patch.object(runner.leaf, 'verify_case_outputs', side_effect=self.verify_case)
        mocked.start(); self.addCleanup(mocked.stop)

    def freeze_case(self, spec, source, receipt, directory, *, rows, chunk_size):
        self.assertTrue((self.output/'suite-design.json').exists())
        self.assertEqual(source, self.inputs['source_cases'][spec['key']])
        self.assertEqual(receipt, self.inputs['case_receipts'][spec['key']])
        self.calls.append(spec['key'])
        directory.mkdir(parents=True)
        body = self.inputs['case_reports'][spec['key']]
        counts = dict(body['counts'], groups=sum(f['counts']['groups'] for f in body['frames']))
        path = directory/'report.json'
        report = dict(key=spec['key'], counts=counts, output_bindings={},
            input_bindings=self.inputs['bindings'], explicit_synthetic_leaf=True)
        atomic_json(path, report, exclusive=True)
        return dict(key=spec['key'], path=str(path), sha256=sha(path), counts=counts,
                    output_bindings={}, input_bindings=self.inputs['bindings'])

    def verify_case(self, item, spec, source, receipt):
        report = read(item['path'])
        self.assertEqual(report['counts'], item['counts'])
        bound = {item['path']: item['sha256']}
        runner.verify_files(bound)
        return bound

    def run_pack(self, *, loader=None, freezer=None, **kwargs):
        return runner.run(self.inputs['census_report'], self.output,
            expected_sha256=self.inputs['census_sha256'],
            input_loader=loader or (lambda *a, **k: self.inputs),
            case_freezer=freezer or self.freeze_case, **kwargs)

    def test_complete12_fixed_before_leaf_and_full_occurrence_mass(self):
        report = self.run_pack()
        self.assertEqual(report['status'], 'complete_supported_mean_geometry_recipes_before_residuals')
        self.assertEqual(self.calls, sorted(self.inputs['cases']))
        self.assertEqual({n: report['counts'][n] for n in runner.CENSUS_COUNTS}, self.inputs['counts'])
        self.assertEqual(report['counts']['groups'], 6*96*2)
        self.assertEqual(report['testing_injections'], {'input_loader': True, 'case_freezer': True})
        self.assertFalse(report['anchors_materialized'])
        self.assertIsNone(report['anchor_statistics'])
        self.assertFalse(report['original_residual_replay_performed'])
        self.assertFalse(report['calibration_performed'])
        self.assertFalse(report['native_render_performed'])
        runner.verify_files(report['output_bindings'])
        self.assertEqual(report, read(self.output/'report.json'))
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.run_pack()

    def test_missing_case_refused_before_geometry(self):
        for name in ('cases', 'source_cases', 'case_reports', 'case_receipts'):
            original = self.inputs[name]
            self.inputs[name] = dict(list(original.items())[:-1])
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.run_pack()
            self.inputs[name] = original
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls)

    def test_wrong_root_or_missing_clock_refused_before_geometry(self):
        for mode in ('root', 'clock'):
            original = deepcopy(self.inputs)
            if mode == 'root':
                self.inputs['census_report'] = str(self.root/'wrong.json')
                def loader(*args, **kwargs):
                    self.inputs['census_report'] = original['census_report']
                    return self.inputs
            else:
                self.inputs['case_reports'][next(iter(self.inputs['cases']))]['frames'].pop()
                loader = None
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.run_pack(loader=loader)
            self.inputs = original
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls)

    def test_resource_refusals_do_not_reduce_the_population(self):
        for name in ('MAX_PLANNED_MEMORY', 'MAX_PLANNED_OUTPUT'):
            with self.subTest(name=name), patch.object(runner, name, 0), self.assertRaisesRegex(ValueError, 'capacity'):
                self.run_pack()
        with patch.object(runner.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, 'capacity'):
                self.run_pack()
        for options in ({'rows': 0}, {'rows': True}, {'chunk_size': 501}, {'chunk_size': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_pack(**options)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls)

    def test_compact_planning_preserves_millions_of_groups(self):
        for key, spec in self.inputs['cases'].items():
            spec['screen_shape'] = [1080, 1920]
            if not spec['clean_confirmed']:
                for frame in self.inputs['case_reports'][key]['frames']:
                    if frame['output_index'] % 5:
                        frame['counts']['groups'] = 50_000
        plan = runner.resource_plan(self.inputs, 128, 500)
        self.assertEqual(sum(c['groups'] for c in plan['cases'].values()), 28_800_000)
        self.assertLess(plan['uncompressed_output_planning_bytes'], 16 << 30)
        self.assertFalse(plan['group_population_reduced'])
        self.assertFalse(plan['compression_assumed'])

    def test_interruption_preserves_complete_prior_case_not_root(self):
        def interrupted(*args, **kwargs):
            if self.calls:
                raise KeyboardInterrupt('explicit tiny interruption')
            return self.freeze_case(*args, **kwargs)
        with self.assertRaises(KeyboardInterrupt):
            self.run_pack(freezer=interrupted)
        self.assertTrue((self.output/'suite-design.json').exists())
        self.assertEqual(len(list((self.output/'cases').glob('*/report.json'))), 1)
        self.assertFalse((self.output/'report.json').exists())

    def test_count_or_group_loss_refuses_final_root(self):
        for field in ('candidate_occurrences', 'groups'):
            with TemporaryDirectory(dir=self.root) as temp:
                self.output = Path(temp)/'out'
                self.calls.clear()
                def damaged(*args, **kwargs):
                    item = self.freeze_case(*args, **kwargs)
                    if item['counts'][field]:
                        item['counts'][field] -= 1
                        body = read(item['path']); body['counts'] = item['counts']
                        atomic_json(item['path'], body)
                        item['sha256'] = sha(item['path'])
                    return item
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'census'):
                    self.run_pack(freezer=damaged)
                self.assertFalse((self.output/'report.json').exists())

    def test_mutated_policy_inputs_or_prior_output_prevent_complete_root(self):
        for mode in ('policy', 'metadata', 'source', 'prior-output', 'design', 'dependency'):
            with TemporaryDirectory(dir=self.root) as temp:
                self.output = Path(temp)/'out'
                self.calls.clear()
                original = deepcopy(self.inputs)
                saved_policy = deepcopy(runner.POLICY)
                def changed(*args, **kwargs):
                    item = self.freeze_case(*args, **kwargs)
                    if len(self.calls) == 2:
                        if mode == 'policy': runner.POLICY['thresholds_selected'] = True
                        if mode == 'metadata': self.inputs['cases'][self.calls[0]]['new'] = True
                        if mode == 'source': self.inputs['source_cases'][self.calls[0]]['new'] = True
                        if mode == 'prior-output':
                            (self.output/'cases'/self.calls[0]/'report.json').write_text('{}')
                        if mode == 'design': (self.output/'suite-design.json').write_text('{}')
                        if mode == 'dependency': (self.root/'dependency.txt').write_text('changed')
                    return item
                try:
                    with self.subTest(mode=mode), self.assertRaises(ValueError):
                        self.run_pack(freezer=changed)
                    self.assertFalse((self.output/'report.json').exists())
                finally:
                    self.inputs = original
                    runner.POLICY.clear(); runner.POLICY.update(saved_policy)
                    (self.root/'dependency.txt').write_text('synthetic source-only input')

    def test_inherited_producer_mismatch_refuses_before_leaf(self):
        self.inputs['producers'] = {'example.py': 'a'*64}
        with self.assertRaisesRegex(ValueError, 'producer changed'):
            self.run_pack()
        self.assertFalse(self.calls)
        self.assertFalse((self.output/'report.json').exists())

    def test_bad_case_association_refuses_before_publication(self):
        def changed(*args, **kwargs):
            item = self.freeze_case(*args, **kwargs)
            item['key'] = 'different'
            return item
        with self.assertRaisesRegex(ValueError, 'substituted'):
            self.run_pack(freezer=changed)
        self.assertFalse((self.output/'report.json').exists())

    def test_aggregate_census_count_mismatch_refuses_root(self):
        self.inputs['counts']['candidate_occurrences'] += 1
        with self.assertRaisesRegex(ValueError, 'population differs'):
            self.run_pack()
        self.assertEqual(len(self.calls), 12)
        self.assertFalse((self.output/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
