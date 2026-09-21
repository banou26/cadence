"""Tiny source execution and explicitly synthetic V26 census orchestration."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_context_population_collection import source_spec
from probes import collect_supported_context_population_v26 as runner
from probes import supported_context_v26_case as leaf


def toy_inputs(root):
    """A source-only tiny pack; its metadata is not native V26 acceptance proof."""
    cases, facades, originals, calls, bindings = {}, {}, {}, {}, {}
    for key in runner.primitive.contexts.CASE_KEYS:
        facade, images, reads, spec = source_spec(key.endswith('-clean'))
        spec.update(key=key, fixture_kwargs={'synthetic': True})
        path = root/(key+'-known.npz')
        known = np.ones(spec['screen_shape'], bool)
        np.savez_compressed(path, known=known, error=np.array([object()], object))
        digest = runner.primitive.contexts.sha(path)
        bindings[str(path)] = digest
        matrices = np.stack([o.local_to_screen for o in images])
        identities = [o.drawing_id for o in images]
        spec['masks'] = []
        for index in range(121):
            sid, art, position = runner.primitive.geometry(index, matrices, identities)
            spec['masks'].append(dict(output_index=index, path=str(path), sha256=digest,
                array='known', expected_support_sha256=runner.primitive._array_sha(known),
                source_id=int(sid), drawing_id=art,
                query_translation=list(map(int, runner.primitive.contexts.integer_position(position)))))
        cases[key], facades[key], originals[key], calls[key] = spec, facade, images, reads
    dependency = root/'source-dependency.txt'
    dependency.write_text('synthetic source dependency, not a native review')
    bindings[str(dependency)] = runner.primitive.contexts.sha(dependency)
    return (dict(cases=cases, bindings=bindings, producers={},
        accepted_run=str(root/'synthetic-accepted-v26'), corpus_sha256='synthetic-corpus',
        accepted_receipts={'synthetic': 'metadata-only acceptance control'}),
        facades, originals, calls, dependency)


class V26CensusCollectionTests(unittest.TestCase):
    def setUp(self):
        quiet = patch.object(runner, 'print', create=True)
        quiet.start()
        self.addCleanup(quiet.stop)

    def hooks(self, root, inputs, facades, originals, events, *, query_hook=None, source_hook=None):
        def source(spec, directory):
            self.assertFalse(any(e[0] == 'query' for e in events))
            self.assertTrue((root/'out/suite-design.json').exists())
            events.append(('source', spec['key']))
            item = runner.primitive.collect_sources(spec, directory,
                source_factory=lambda _: facades[spec['key']])
            return source_hook(item, spec) if source_hook else item

        def query(spec, source_item, directory, rows):
            self.assertEqual(sum(e[0] == 'source' for e in events), 12)
            marker = runner.primitive.contexts.read(root/'out/all-sources-frozen.json')
            self.assertEqual(set(marker['cases']), set(inputs['cases']))
            self.assertFalse(marker['query_context_access'])
            events.append(('query', spec['key']))
            if query_hook:
                value = query_hook(spec, source_item, directory)
                if value is not None:
                    return value
            provider = SimpleNamespace(visibility=np.ones(spec['screen_shape'], bool),
                background=lambda index: originals[spec['key']][index*24//60].background)
            return leaf.collect_case(spec, source_item, directory, rows=rows,
                source_factory=lambda _: facades[spec['key']], query_factory=lambda _: provider)
        return source, query

    def execute(self, root, inputs, source, query):
        return runner.run(argparse.Namespace(out=root/'out', rows=1),
            input_loader=lambda: inputs, source_collector=source, case_collector=query)

    def fake_producers(self, stack):
        stack.enter_context(patch.object(runner, 'freeze_producers', return_value={}))
        stack.enter_context(patch.object(runner, 'verify_producers'))

    def test_all12_real_tiny_sources_and1452_context_frames(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            inputs, facades, originals, calls, _ = toy_inputs(root)
            self.fake_producers(stack)
            events = []
            source, query = self.hooks(root, inputs, facades, originals, events)
            report = self.execute(root, inputs, source, query)
            self.assertEqual(report['status'], 'complete_source_only_v26_supported_census')
            self.assertEqual(report['policy']['accepted_revision'], 'V26')
            self.assertFalse(report['old_population_archives_reused'])
            self.assertFalse(report['native_render_performed'])
            self.assertFalse(report['accuracy_or_artifact_free_claim'])
            self.assertEqual([kind for kind, _ in events], ['source']*12+['query']*12)
            self.assertEqual(set(report['cases']), set(inputs['cases']))
            self.assertEqual(report['counts']['total_pixels'],
                sum(np.prod(s['screen_shape'])*121 for s in inputs['cases'].values()))
            self.assertEqual(report['counts']['accepted_supported'], report['counts']['total_pixels'])
            anchors, frames = 0, 0
            for key, item in report['cases'].items():
                case_report = runner.primitive.contexts.read(item['path'])
                self.assertEqual(len(case_report['frames']), 121)
                frames += len(case_report['frames'])
                anchors += sum(f['contract']['anchor'] for f in case_report['frames'])
                self.assertTrue(all(n >= 3 for n in calls[key].values()))
                if key.endswith('-clean'):
                    self.assertEqual(case_report['counts']['candidate_occurrences'], 0)
                    self.assertEqual(set(calls[key].values()), {3})
            self.assertEqual((frames, anchors), (1452, 300))
            runner.verify_files(report['output_bindings'])
            runner.verify_files(report['input_bindings'])
            with self.assertRaisesRegex(ValueError, 'fresh V26 census'):
                self.execute(root, inputs, source, query)

    def test_incomplete_pack_and_resource_refuse_before_sources(self):
        for mode in ('missing-case', 'memory', 'output', 'disk', 'rows'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                root = Path(temp)
                inputs, _, _, _, _ = toy_inputs(root)
                if mode == 'missing-case': inputs['cases'].pop(next(iter(inputs['cases'])))
                if mode == 'memory': stack.enter_context(patch.object(runner, 'MAX_MEMORY', 0))
                if mode == 'output': stack.enter_context(patch.object(runner, 'MAX_OUTPUT', 0))
                if mode == 'disk': stack.enter_context(patch.object(runner.shutil, 'disk_usage',
                    return_value=SimpleNamespace(free=0)))
                source = lambda *a, **k: self.fail('source reached after preflight refusal')
                with self.assertRaises(ValueError):
                    runner.run(argparse.Namespace(out=root/'out', rows=0 if mode == 'rows' else 1),
                        input_loader=lambda: inputs, source_collector=source)
                self.assertFalse((root/'out').exists())

    def test_source_phase_changes_refuse_before_any_query(self):
        for mode in ('dependency', 'metadata', 'policy', 'design', 'earlier-source'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                root = Path(temp)
                inputs, facades, originals, _, dependency = toy_inputs(root)
                self.fake_producers(stack)
                stack.enter_context(patch.dict(runner.POLICY, deepcopy(runner.POLICY), clear=True))
                events, prior = [], []
                def mutate(item, spec):
                    prior.append(item)
                    if len(prior) == 12:
                        if mode == 'dependency': dependency.write_text('changed')
                        if mode == 'metadata': spec['fixture_kwargs']['synthetic'] = False
                        if mode == 'policy': runner.POLICY['error_array_access'] = True
                        if mode == 'design': (root/'out/suite-design.json').write_text('{}')
                        if mode == 'earlier-source': Path(prior[0]['path']).write_text('{}')
                    return item
                source, query = self.hooks(root, inputs, facades, originals, events, source_hook=mutate)
                with self.assertRaises(ValueError): self.execute(root, inputs, source, query)
                self.assertFalse(any(e[0] == 'query' for e in events))
                self.assertFalse((root/'out/all-sources-frozen.json').exists())
                self.assertFalse((root/'out/report.json').exists())

    def test_incomplete_or_substituted_source_receipt_refuses(self):
        for mode in ('case', 'path', 'missing-id', 'query-access'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                root = Path(temp)
                inputs, facades, originals, _, _ = toy_inputs(root)
                self.fake_producers(stack)
                def mutate(item, spec):
                    if mode == 'case': item['key'] = 'different'
                    elif mode == 'path': item['path'] = str(root/'other-source.json')
                    else:
                        body = runner.primitive.contexts.read(item['path'])
                        if mode == 'missing-id': body['source_hashes'].pop('48')
                        else: body['query_access'] = True
                        Path(item['path']).write_text(json.dumps(body))
                        item['sha256'] = runner.primitive.contexts.sha(item['path'])
                    return item
                events = []
                source, query = self.hooks(root, inputs, facades, originals, events, source_hook=mutate)
                with self.assertRaises(ValueError): self.execute(root, inputs, source, query)
                self.assertFalse(any(e[0] == 'query' for e in events))
                self.assertFalse((root/'out/report.json').exists())

    def test_interrupted_query_retains_prior_case_without_complete_root(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            inputs, facades, originals, _, _ = toy_inputs(root)
            self.fake_producers(stack)
            events = []
            def interrupt(*args):
                if sum(e[0] == 'query' for e in events) == 2:
                    raise KeyboardInterrupt('synthetic interruption')
            source, query = self.hooks(root, inputs, facades, originals, events, query_hook=interrupt)
            with self.assertRaises(KeyboardInterrupt): self.execute(root, inputs, source, query)
            self.assertTrue((root/'out/all-sources-frozen.json').exists())
            self.assertEqual(len(list((root/'out/cases').glob('*/report.json'))), 1)
            self.assertFalse((root/'out/report.json').exists())

    def test_final_query_mutations_refuse_complete_publication(self):
        for mode in ('dependency', 'policy', 'metadata', 'source-metadata', 'source-marker', 'prior-output'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                root = Path(temp)
                inputs, facades, originals, _, dependency = toy_inputs(root)
                self.fake_producers(stack)
                stack.enter_context(patch.dict(runner.POLICY, deepcopy(runner.POLICY), clear=True))
                events = []
                source, actual_query = self.hooks(root, inputs, facades, originals, events)
                def query(spec, source_item, directory, rows):
                    item = actual_query(spec, source_item, directory, rows)
                    if sum(e[0] == 'query' for e in events) == 12:
                        if mode == 'dependency': dependency.write_text('changed')
                        if mode == 'policy': runner.POLICY['error_array_access'] = True
                        if mode == 'metadata': spec['fixture_kwargs']['synthetic'] = False
                        if mode == 'source-metadata': source_item['extra'] = 'changed'
                        if mode == 'source-marker': (root/'out/all-sources-frozen.json').write_text('{}')
                        if mode == 'prior-output':
                            earlier = sorted((root/'out/cases').glob('*/00000.npz'))[0]
                            earlier.write_bytes(b'changed prior output')
                    return item
                with self.assertRaises(ValueError): self.execute(root, inputs, source, query)
                self.assertFalse((root/'out/report.json').exists())

    def test_producer_refusals_before_sources_and_after_sources(self):
        for mode in ('inherited', 'live'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                root = Path(temp)
                inputs, facades, originals, _, _ = toy_inputs(root)
                events = []
                source, query = self.hooks(root, inputs, facades, originals, events)
                if mode == 'inherited':
                    inputs['producers'] = {'synthetic.py': 'expected'}
                    stack.enter_context(patch.object(runner, 'freeze_producers', return_value={'synthetic.py': 'changed'}))
                else:
                    stack.enter_context(patch.object(runner, 'freeze_producers', return_value={}))
                    stack.enter_context(patch.object(runner, 'verify_producers',
                        side_effect=[None, ValueError('producer changed')]))
                with self.assertRaisesRegex(ValueError, 'producer changed'):
                    self.execute(root, inputs, source, query)
                self.assertFalse(any(e[0] == 'query' for e in events))
                self.assertFalse((root/'out/all-sources-frozen.json').exists())
                self.assertFalse((root/'out/report.json').exists())

    def test_collector_receipt_aliases_cannot_rewrite_verified_prior_metadata(self):
        for mode in ('source', 'case'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                root = Path(temp)
                inputs, facades, originals, _, _ = toy_inputs(root)
                self.fake_producers(stack)
                events, source_items, case_items = [], [], []
                actual_source, actual_query = self.hooks(root, inputs, facades, originals, events)
                def source(spec, directory):
                    item = actual_source(spec, directory)
                    source_items.append(item)
                    if mode == 'source' and len(source_items) == 12:
                        source_items[0]['sha256'] = '0'*64
                    return item
                def query(spec, source_item, directory, rows):
                    item = actual_query(spec, source_item, directory, rows)
                    case_items.append(item)
                    if mode == 'case' and len(case_items) == 12:
                        case_items[0]['counts']['candidate_occurrences'] = 123456789
                    return item
                report = self.execute(root, inputs, source, query)
                marker = runner.primitive.contexts.read(root/'out/all-sources-frozen.json')
                for key, item in report['source_cases'].items():
                    self.assertEqual(item, marker['cases'][key])
                    self.assertEqual(item['sha256'], runner.primitive.contexts.sha(item['path']))
                for item in report['cases'].values():
                    body = runner.primitive.contexts.read(item['path'])
                    self.assertEqual(item['counts'], body['counts'])
                self.assertEqual(report['counts']['candidate_occurrences'],
                    sum(item['counts']['candidate_occurrences'] for item in report['cases'].values()))

    def test_real_declared_producer_manifest_exists_and_freezes(self):
        missing = sorted(name for name in runner.NEW_PRODUCERS if not (runner.ROOT/name).is_file())
        self.assertEqual(missing, [])
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            snapshot = runner.freeze_producers(directory, runner.NEW_PRODUCERS)
            self.assertEqual(set(snapshot), runner.NEW_PRODUCERS)
            runner.verify_producers(directory, snapshot)
            name = 'probes/collect_supported_context_population_v26.py'
            (directory/'producers'/name).write_text('changed snapshot')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                runner.verify_producers(directory, snapshot)


if __name__ == '__main__':
    unittest.main()
