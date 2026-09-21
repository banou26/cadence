import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import moving_context_validation as old
from probes import moving_context_validation_fast as fast
from probes import moving_context_validation_checkpointed as subject
from eval.test_moving_context_validation import observation


def toy(directory):
    shape, local = (20, 40), (3, 4)
    observations = [observation(s, 'a' if s < 25 else 'b', shape=shape,
        translation=(s//8-2, 1)) for s in range(49)]
    observations[3].image[0, 0] = 0
    observations[7].image[2, 3] = 255
    for obs in observations:
        obs.unoccluded[7, 3:9] = False
    calls, times = [], []
    def original(sid):
        calls.append(sid)
        return observations[sid]
    class Forbidden:
        def __array__(self, *args, **kwargs):
            raise AssertionError('query artwork is forbidden')
    class QueryContext:
        _occluder = (Forbidden(), np.zeros(shape, np.float32))
        _occluder[1][7, 3:9] = 1
        def background_at(self, t):
            times.append(t)
            return np.full((*shape, 3), 100, np.float32)
        def render(self, *args, **kwargs):
            raise AssertionError('query RGB is forbidden')
    case = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'), source_fps=24,
        local_shape=local, screen_shape=shape, source_observation=original,
        drawing_id_at_source=lambda sid: observations[sid].drawing_id,
        source_local_to_screen=lambda sid: observations[sid].local_to_screen, truth=QueryContext())
    support = np.zeros(local, bool); support[1, 1] = True
    matrices, identities = [o.local_to_screen for o in observations], [o.drawing_id for o in observations]
    expected = []
    for index in range(121):
        sid, identity, position = old.geometry(index, matrices, identities)
        q = old.support_mask(support, position, shape, case.truth._occluder[1], True)[0]
        h = old.support_mask(support, matrices[sid][:2, 2], shape, case.truth._occluder[1], True)[0]
        expected.append(old.array_sha(q & h))
    files = {}
    for identity in ('a', 'b'):
        path = directory/(identity+'.npz')
        old.save_arrays(path, supported=support, alpha=np.array(['forbidden'], dtype=object))
        files[identity] = str(path)
    spec = dict(key='toy-grain', condition='grain', fixture_kwargs={},
        source_hashes={str(o.source_id): old.observation_hash(o) for o in observations},
        support_files=files, outside_known={'a': True, 'b': True},
        expected_canonical_support_hashes=expected, expected_accepted_support_hashes=expected)
    return case, spec, calls, times


def comparable(report):
    return {key: value for key, value in report.items() if key not in (
        'elapsed_seconds', 'geometry', 'execution_policy', 'execution_checkpoint_files')}


class PopulationTests(unittest.TestCase):
    def test_all49_all121_and_nondivisible_chunks_match_v1_exactly(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, spec, calls, times = toy(directory)
            reports, geometries = [], []
            for name in ('old', 'chunked'):
                calls.clear(); times.clear()
                with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
                    item = (old.collect_case((spec, directory/name)) if name == 'old' else
                        subject.collect_case((spec, directory/name, 'initial-frozen-hash'), chunk_size=7))
                report, arrays = old._load_population(item)
                self.assertEqual(calls, list(range(49))*2)
                self.assertEqual(times, [i/60 for i in range(121)])
                reports.append(report); geometries.append(arrays)
            self.assertEqual(comparable(reports[0]), comparable(reports[1]))
            self.assertNotEqual(len(reports[1]['groups']) % 7, 0)
            for key in geometries[0]:
                np.testing.assert_array_equal(geometries[0][key], geometries[1][key])
            old.verify(reports[1]['execution_checkpoint_files'])
            self.assertIsNotNone(subject.completed_population(directory/'chunked', spec,
                'initial-frozen-hash', subject.execution_policy(7)))

    def test_interruption_reuses_completed_chunks_without_source_replay(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, spec, calls, times = toy(directory)
            target = directory/'resumed'
            actual_select = fast.select_anchors
            count = 0
            def interrupted(*args, **kwargs):
                nonlocal count
                count += 1
                if count == 12:
                    raise RuntimeError('simulated interruption')
                return actual_select(*args, **kwargs)
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch.object(fast, 'select_anchors', side_effect=interrupted), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    subject.collect_case((spec, target, 'initial'), chunk_size=7)
            completed = {str(p): old.sha(p) for p in (target/'chunks').glob('chunk-000000000-000000007.*')}
            self.assertEqual(len(completed), 2)
            partial = target/'chunks/chunk-000000007-000000014.npz'
            partial.write_bytes(b'interrupted payload')
            calls.clear(); times.clear()
            with patch.object(subject, '_source_contexts', side_effect=AssertionError('source replay on resume')), \
                    patch.object(fast, 'select_anchors', wraps=actual_select) as select, contextlib.redirect_stdout(io.StringIO()):
                resumed = subject.collect_case((spec, target, 'initial'), chunk_size=7)
            report, arrays = old._load_population(resumed)
            self.assertEqual(select.call_count, len(report['groups'])-7)
            self.assertEqual(calls, []); self.assertEqual(times, [])
            old.verify(completed)
            preserved = list((target/'chunks/interrupted').rglob(partial.name))
            self.assertEqual(len(preserved), 1)
            self.assertEqual(preserved[0].read_bytes(), b'interrupted payload')
            with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
                fresh = subject.collect_case((spec, directory/'fresh', 'initial'), chunk_size=7)
            fresh_report, fresh_arrays = old._load_population(fresh)
            self.assertEqual(comparable(report), comparable(fresh_report))
            for key in arrays:
                np.testing.assert_array_equal(arrays[key], fresh_arrays[key])

    def test_context_payload_and_initial_bindings_cannot_change_on_resume(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, spec, _, _ = toy(directory)
            target = directory/'case'; target.mkdir()
            policy = subject.execution_policy(7)
            with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
                subject.source_contexts(target, spec, 'initial', policy)
            for initial, selected_policy in (('changed', policy), ('initial', subject.execution_policy(8))):
                with self.assertRaisesRegex(ValueError, 'context checkpoint input'):
                    subject.source_contexts(target, spec, initial, selected_policy)
            path = target/'contexts.json'; path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                subject.source_contexts(target, spec, 'initial', policy)

    def test_chunks_without_source_checkpoint_fail_closed(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory/'chunks').mkdir()
            (directory/'chunks/chunk-000000000-000000007.json').write_bytes(b'old chunk')
            with self.assertRaisesRegex(ValueError, 'without their completed source'):
                subject.source_contexts(directory, {}, 'initial', subject.execution_policy(7))

    def test_unexpected_completed_chunk_is_not_ignored(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, spec, _, _ = toy(directory)
            target = directory/'case'
            with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
                subject.collect_case((spec, target, 'initial'), chunk_size=7)
            (target/'chunks/chunk-999999999-999999999.json').write_bytes(b'unexpected published chunk')
            with self.assertRaisesRegex(ValueError, 'checkpoint closure differs'):
                subject.completed_population(target, spec, 'initial', subject.execution_policy(7))


class ChunkTests(unittest.TestCase):
    def fixture(self, directory):
        groups = [dict(query=[1, 0], held=[0, 0], bits=[3, 3], output_index=i) for i in range(5)]
        source = dict(translations=np.array([[0, 0], [1, 0]], np.int64),
            drawing_ids=np.array(['a', 'a']), known_bits=np.full((24, 40), 3, np.uint64))
        policy = subject.execution_policy(2)
        result = subject.anchor_chunk(directory, groups, 0, 2, source, 'context', 'initial', policy)
        return groups, source, policy, result

    def test_chunk_group_order_range_context_and_policy_are_bound(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            groups, source, policy, _ = self.fixture(directory)
            for modified, context, initial, selected_policy in (
                    (groups[::-1], 'context', 'initial', policy),
                    (groups, 'wrong', 'initial', policy),
                    (groups, 'context', 'wrong', policy),
                    (groups, 'context', 'initial', {**policy, 'geometry_policy': {}})):
                with self.assertRaisesRegex(ValueError, 'group slice, context, policy or input binding differs'):
                    subject.anchor_chunk(directory, modified, 0, 2, source, context, initial, selected_policy)
            for start, stop in ((0, 1), (1, 3), (-1, 1), (4, 6)):
                with self.assertRaisesRegex(ValueError, 'fixed complete group partition'):
                    subject.anchor_chunk(directory, groups, start, stop, source, 'context', 'initial', policy)

    def test_corrupted_chunk_arrays_fail_hash_check(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            groups, source, policy, _ = self.fixture(directory)
            path = directory/'chunk-000000000-000000002.npz'
            path.write_bytes(path.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                subject.anchor_chunk(directory, groups, 0, 2, source, 'context', 'initial', policy)

    def test_receipted_malformed_pointers_are_rejected(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            groups, source, policy, (receipt, arrays, _) = self.fixture(directory)
            arrays['train_ptr'][1] = -1
            stream = io.BytesIO(); np.savez_compressed(stream, **arrays)
            path = directory/'chunk-000000000-000000002.npz'; path.write_bytes(stream.getvalue())
            receipt['array']['sha256'] = old.sha(path)
            fast.atomic_write(directory/'chunk-000000000-000000002.json', receipt)
            with self.assertRaisesRegex(ValueError, 'coordinate or pointer contract'):
                subject.anchor_chunk(directory, groups, 0, 2, source, 'context', 'initial', policy)

    def test_empty_population_assembly_retains_empty_shapes(self):
        source = dict(translations=np.zeros((49, 2), np.int64), drawing_ids=np.array(['a']*49),
            known_bits=np.zeros((10, 12), np.uint64))
        arrays, searches = subject.assemble_chunks(source, [])
        self.assertEqual(searches, [])
        self.assertEqual(arrays['train_xy'].shape, (0, 2))
        self.assertEqual(arrays['control_available'].shape, (0, 2))
        np.testing.assert_array_equal(arrays['train_ptr'], [0])


class ClosureTests(unittest.TestCase):
    def test_final_registry_and_resume_match_old_independent_closure_schema(self):
        """Actual checkpoint orchestration/closure; case numerics are tested separately."""
        reviewer_path = old.ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-review-v1/review.py'
        if not reviewer_path.exists():
            self.skipTest('work-only frozen reviewer is not present in this checkout')
        module_spec = importlib.util.spec_from_file_location('chunked_context_closure_reviewer', reviewer_path)
        reviewer = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(reviewer)
        hashes = {str(i): 'toy-source-'+str(i) for i in range(49)}
        cases = {key: dict(key=key, source_hashes=hashes) for key in old.CASE_KEYS}
        interrupt_key, interrupted = old.CASE_KEYS[2], []
        def contexts(spec):
            return (dict(key=spec['key'], policy=old.POLICY, spec=spec, source_hashes=hashes,
                source_roster=['a']*49, groups=[], frames=[dict(output_index=i) for i in range(121)],
                totals=dict(eligible=0)),
                dict(translations=np.zeros((49, 2), np.int64), drawing_ids=np.array(['a']*49),
                    known_bits=np.zeros((10, 12), np.uint64)))
        def score(task):
            item, frozen = task; old.verify(frozen)
            directory = Path(item['path']).parent
            if directory.name == interrupt_key and not interrupted:
                row = old.save_arrays(directory/'null-source-00.npz', partial=np.ones(1))
                interrupted.append(row['sha256'])
                raise RuntimeError('interrupted after global freeze during source replay')
            null = {str(i): old.save_arrays(directory/f'null-source-{i:02}.npz', toy=np.zeros(1)) for i in range(49)}
            contrasts = old.save_arrays(directory/'contrasts.npz', toy=np.zeros(1))
            old.write(directory/'validation.json', dict(status='complete', policy=old.POLICY,
                population=item, source_hashes=hashes, all49_originals_replayed=True, contrasts=contrasts, null_evidence=null))
            result = dict(path=str(directory/'validation.json'), sha256=old.sha(directory/'validation.json'))
            fast.atomic_write(directory/'validation-complete.json', result)
            return result
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(out=str(root/'run'), resume=False, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=(cases, {})), \
                    patch.object(subject, 'ProcessPoolExecutor', side_effect=lambda max_workers, **kw: ThreadPoolExecutor(max_workers)), \
                    patch.object(subject, '_source_contexts', side_effect=contexts) as collector, \
                    patch.object(subject.fast, 'score_case', side_effect=score) as scorer, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'after global freeze'):
                    subject.run(args)
                self.assertEqual(collector.call_count, 12); self.assertEqual(scorer.call_count, 12)
                self.assertTrue((root/'run/all-patterns-frozen.json').exists())
                self.assertFalse((root/'run/report.json').exists())
                collector.reset_mock(); scorer.reset_mock(); args.resume = True
                self.assertEqual(subject.run(args), 0)
                collector.assert_not_called(); self.assertEqual(scorer.call_count, 1)
                preserved = list((root/'run/interrupted').rglob('null-source-00.npz'))
                self.assertEqual(len(preserved), 1)
                self.assertEqual(old.sha(preserved[0]), interrupted[0])
                sha = old.sha(root/'run/report.json')
                collector.reset_mock(); scorer.reset_mock(); args.resume = True
                self.assertEqual(subject.run(args), 0)
                collector.assert_not_called(); scorer.assert_not_called()
                self.assertEqual(old.sha(root/'run/report.json'), sha)
            top = old.read(root/'run/report.json')
            marker = old.read(root/'run/all-patterns-frozen.json')
            self.assertEqual(top['execution_checkpoint_files'], marker['execution_checkpoint_files'])
            old.verify(top['execution_checkpoint_files'])
            with patch.object(reviewer, 'review_case', return_value=dict(totals={}, metrics={}, group_count=0, null_samples_replayed=0)) as review:
                self.assertEqual(reviewer.run(argparse.Namespace(run=str(root/'run'), out=str(root/'review'))), 0)
            self.assertEqual(review.call_count, 12)

    def test_missing_initial_freeze_does_not_wrap_existing_chunk_outputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'old-chunk.npz').write_bytes(b'old checkpoint')
            args = argparse.Namespace(out=str(root), resume=True, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=({}, {})), patch.object(subject, 'NEW_PRODUCERS', ()):
                with self.assertRaisesRegex(ValueError, 'missing initial freeze'):
                    subject.run(args)
            self.assertEqual((root/'old-chunk.npz').read_bytes(), b'old checkpoint')


if __name__ == '__main__':
    unittest.main()
