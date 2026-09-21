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
from probes import moving_context_validation_fast as subject
from probes.context_mean_contrast import MeanContrastStencil, mean_contrast_stencil
from eval.test_moving_context_validation import observation


class FastFootprintTests(unittest.TestCase):
    def test_randomized_old_new_bit_and_band_equivalence(self):
        rng = np.random.default_rng(384)
        for _ in range(120):
            translations = rng.integers(-5, 6, (8, 2), dtype=np.int64)
            selected = [np.sort(rng.choice(8, rng.integers(0, 9), replace=False)) for _ in range(2)]
            stencil = mean_contrast_stencil(translations,
                rng.integers(-5, 6, 2), rng.integers(-5, 6, 2), *selected)
            known = rng.integers(0, 256, (24, 32), dtype=np.uint64)
            anchors = rng.integers(-20, 45, (83, 2), dtype=np.int64)
            np.testing.assert_array_equal(subject.footprint_available(known, anchors, stencil),
                old.footprint_available(known, anchors, stencil))
            for axis, band in ((0, (1, 22)), (1, (-4, 33))):
                np.testing.assert_array_equal(subject.footprint_in_band(anchors, stencil, axis, band),
                    old.footprint_in_band(anchors, stencil, axis, band))

    def test_randomized_exact_selected_anchor_order_and_search_metadata(self):
        rng = np.random.default_rng(385)
        for index in range(100):
            translations = rng.integers(-4, 5, (6, 2), dtype=np.int64)
            selected = [np.sort(rng.choice(6, rng.integers(0, 7), replace=False)) for _ in range(2)]
            stencil = mean_contrast_stencil(translations,
                rng.integers(-2, 3, 2), rng.integers(-2, 3, 2), *selected)
            known = np.full((32, 48), 63, np.uint64)
            known[rng.random(known.shape) < .08] = 0
            if index % 8 == 0:
                known[:] = 0
            budgets = dict(search_cap=int(rng.integers(1, 250)), train_cap=int(rng.integers(1, 40)),
                validation_cap=int(rng.integers(1, 20)), gap=int(rng.integers(0, 20)))
            expected = old.select_anchors(known, translations, stencil, **budgets)
            actual = subject.select_anchors(known, translations, stencil, **budgets)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            self.assertEqual(actual[2], expected[2])

    def test_full_budget_linspace_order_matches_old(self):
        translations = np.column_stack((np.arange(25, dtype=np.int64), np.zeros(25, np.int64)))
        stencil = mean_contrast_stencil(translations, [1, 0], [0, 0], np.arange(25), np.arange(25))
        known = np.full((1080, 1920), (1 << 25)-1, np.uint64)
        expected = old.select_anchors(known, translations, stencil)
        actual = subject.select_anchors(known, translations, stencil)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[2], expected[2])
        self.assertEqual(actual[2]['searched'], [8192, 8192])

    def test_extreme_offsets_match_mathematical_old_footprint_checks(self):
        low, high = subject.INT64_MIN, subject.INT64_MAX
        known = np.full((5, 7), np.uint64(1) << np.uint64(63), np.uint64)
        anchors = np.array([[low, 0], [high, 0], [0, low], [0, high],
            [0, 0], [6, 4], [-1, 0], [1, 1]], np.int64)
        for delta in ((low, 0), (high, 0), (0, low), (0, high), (1, -1), (0, 0)):
            stencil = MeanContrastStencil(np.array([63]), np.array([delta]), np.array([1.]))
            with np.errstate(over='raise'):
                np.testing.assert_array_equal(subject.footprint_available(known, anchors, stencil),
                    old.footprint_available(known, anchors, stencil))
                for axis in (0, 1):
                    np.testing.assert_array_equal(subject.footprint_in_band(anchors, stencil, axis, (0, 5)),
                        old.footprint_in_band(anchors, stencil, axis, (0, 5)))

    def test_extreme_search_offsets_have_no_wrapped_valid_anchors(self):
        for delta in ((subject.INT64_MIN, 0), (subject.INT64_MAX, 0),
                (0, subject.INT64_MIN), (0, subject.INT64_MAX)):
            stencil = MeanContrastStencil(np.array([0]), np.array([delta]), np.array([1.]))
            with np.errstate(over='raise'):
                tx, vx, report = subject.select_anchors(np.ones((32, 48), np.uint64),
                    np.zeros((1, 2), np.int64), stencil)
            self.assertEqual(len(tx)+len(vx), 0)
            self.assertEqual(report['searched'], [0, 0])
            self.assertFalse(report['algebraic_cancellation'])

    def test_translation_span_is_mathematical_not_wrapped(self):
        translations = np.array([[subject.INT64_MIN, 0], [subject.INT64_MAX, 2]], np.int64)
        stencil = MeanContrastStencil(np.array([0]), np.zeros((1, 2), np.int64), np.array([1.]))
        with np.errstate(over='raise'):
            _, _, report = subject.select_anchors(np.ones((32, 48), np.uint64), translations, stencil)
        self.assertEqual(report['axis'], 1)

    def test_interval_bounds_cover_int64_endpoints(self):
        values = np.array([subject.INT64_MIN, -1, 0, 1, subject.INT64_MAX], np.int64)
        for low in (subject.INT64_MIN-1, subject.INT64_MIN, -1, 1, subject.INT64_MAX, subject.INT64_MAX+1):
            for high in (subject.INT64_MIN, -1, 0, subject.INT64_MAX, subject.INT64_MAX+1):
                expected = [low <= int(v) < high for v in values]
                np.testing.assert_array_equal(subject._interval(values, low, high), expected)

    def test_invalid_numeric_contracts_are_rejected(self):
        stencil = MeanContrastStencil(np.array([0]), np.zeros((1, 2), np.int64), np.array([1.]))
        for anchors in (np.zeros((1, 2), float), np.zeros((1, 3), np.int64), np.zeros((1, 2), np.uint64)):
            with self.assertRaises(ValueError):
                subject.footprint_available(np.ones((4, 4), np.uint64), anchors, stencil)
        for budgets in ({'gap': -1}, {'search_cap': .5}, {'validation_cap': 0}):
            with self.assertRaises(ValueError):
                subject.select_anchors(np.ones((4, 4), np.uint64), np.zeros((1, 2), np.int64), stencil, **budgets)


class CollectorEquivalenceTests(unittest.TestCase):
    def test_all49_and_all121_are_exactly_equivalent_without_query_artwork(self):
        shape, local = (20, 40), (3, 4)
        observations = [observation(s, 'a' if s < 25 else 'b', shape=shape,
            translation=(s//8-2, 1)) for s in range(49)]
        observations[3].image[0, 0] = 0
        observations[7].image[2, 3] = 255
        for obs in observations:
            obs.unoccluded[7, 3:9] = False
        calls, query_times = [], []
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
                query_times.append(t)
                return np.full((*shape, 3), 100, np.float32)
            def render(self, *args, **kwargs):
                raise AssertionError('query RGB is forbidden')
        case = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'), source_fps=24,
            local_shape=local, screen_shape=shape, source_observation=original,
            drawing_id_at_source=lambda sid: observations[sid].drawing_id,
            source_local_to_screen=lambda sid: observations[sid].local_to_screen,
            truth=QueryContext())
        support = np.zeros(local, bool)
        support[1, 1] = True
        matrices, identities = [o.local_to_screen for o in observations], [o.drawing_id for o in observations]
        expected = []
        for index in range(121):
            sid, identity, position = old.geometry(index, matrices, identities)
            q = old.support_mask(support, position, shape, case.truth._occluder[1], True)[0]
            h = old.support_mask(support, matrices[sid][:2, 2], shape, case.truth._occluder[1], True)[0]
            expected.append(old.array_sha(q & h))
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            files = {}
            for identity in identities[:1]+identities[-1:]:
                path = directory/(identity+'.npz')
                old.save_arrays(path, supported=support, alpha=np.array(['forbidden'], dtype=object))
                files[identity] = str(path)
            spec = dict(key='toy-grain', condition='grain', fixture_kwargs={},
                source_hashes={str(o.source_id): old.observation_hash(o) for o in observations},
                support_files=files, outside_known={'a': True, 'b': True},
                expected_canonical_support_hashes=expected, expected_accepted_support_hashes=expected)
            reports, arrays = [], []
            for collector, name in ((old.collect_case, 'old'), (subject.collect_case, 'fast')):
                calls.clear(); query_times.clear()
                with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
                    item = collector((spec, directory/name))
                report, geometry = old._load_population(item)
                reports.append({k: v for k, v in report.items() if k not in ('elapsed_seconds', 'geometry')})
                arrays.append(geometry)
                self.assertEqual(calls, list(range(49))*2)
                self.assertEqual(query_times, [i/60 for i in range(121)])
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(set(arrays[0]), set(arrays[1]))
            for name in arrays[0]:
                np.testing.assert_array_equal(arrays[0][name], arrays[1][name])
            self.assertGreater(reports[0]['totals']['eligible'], 0)
            item = subject.completed_population(directory/'fast', spec)
            self.assertIsNotNone(item)
            payload = directory/'fast/geometry.npz'
            payload.write_bytes(payload.read_bytes()+b'tampered')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                subject.completed_population(directory/'fast', spec)


class ResumeTests(unittest.TestCase):
    def test_output_lock_rejects_another_live_invocation(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with subject.output_lock(output):
                with self.assertRaisesRegex(ValueError, 'owns this output'):
                    with subject.output_lock(output):
                        self.fail('second lock entered')
            with subject.output_lock(output):
                pass

    def test_interrupted_atomic_receipt_is_not_completed(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            receipt = output/'population-complete.json'
            with patch.object(subject.os, 'replace', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    subject.atomic_write(receipt, {'not': 'published'})
            self.assertFalse(receipt.exists())
            self.assertIsNone(subject.completed_population(output, {}))
            self.assertEqual(len(list(output.glob('population-complete.json.tmp-*'))), 1)
            subject.atomic_write(receipt, {'fully': 'published'})
            self.assertEqual(old.read(receipt), {'fully': 'published'})

    def test_partial_population_is_preserved_without_group_resume(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            partial = output/'case'; partial.mkdir()
            (partial/'partial.bin').write_bytes(b'original partial bytes')
            self.assertIsNone(subject.completed_population(partial, {}))
            with contextlib.redirect_stdout(io.StringIO()):
                subject._archive_partial([partial], output, 'case', 'population')
            self.assertFalse(partial.exists())
            self.assertEqual(list((output/'interrupted').rglob('partial.bin'))[0].read_bytes(), b'original partial bytes')

    def test_resume_rejects_mutated_source_bindings_before_work(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            source = output/'source'; source.write_bytes(b'input')
            bindings = {str(source): old.sha(source)}
            old.write(output/'inputs-frozen.json', dict(policy=old.POLICY, cases={}, bindings=bindings, producer_snapshots={}))
            args = argparse.Namespace(out=str(output), resume=True, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=({}, {str(source): 'changed'})), \
                    patch.object(subject, 'NEW_PRODUCERS', ()):
                with self.assertRaisesRegex(ValueError, 'closure changed'):
                    subject.run(args)

    def test_missing_initial_freeze_cannot_wrap_old_case_artifacts(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            directory = output/'case'; directory.mkdir()
            receipt = directory/'population-complete.json'
            receipt.write_bytes(b'previous completed case receipt')
            args = argparse.Namespace(out=str(output), resume=True, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=({}, {})), \
                    patch.object(subject, 'NEW_PRODUCERS', ()):
                with self.assertRaisesRegex(ValueError, 'missing initial freeze'):
                    subject.run(args)
            self.assertEqual(receipt.read_bytes(), b'previous completed case receipt')
            self.assertFalse((output/'inputs-frozen.json').exists())

    def test_resume_rejects_mutated_snapshot_before_work(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            snapshot = output/'snapshot'; snapshot.write_bytes(b'original')
            old.write(output/'inputs-frozen.json', dict(policy=old.POLICY, cases={}, bindings={},
                producer_snapshots={str(snapshot): old.sha(snapshot)}))
            snapshot.write_bytes(b'changed')
            args = argparse.Namespace(out=str(output), resume=True, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=({}, {})), patch.object(subject, 'NEW_PRODUCERS', ()):
                with self.assertRaisesRegex(ValueError, 'bound file changed'):
                    subject.run(args)

    def test_globally_frozen_missing_case_is_not_silently_recollected(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            cases = {'case': {'key': 'case'}}
            old.write(output/'inputs-frozen.json', dict(policy=old.POLICY, cases=cases, bindings={}, producer_snapshots={}))
            old.write(output/'all-patterns-frozen.json', dict(files={}))
            args = argparse.Namespace(out=str(output), resume=True, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=(cases, {})), \
                    patch.object(subject, 'NEW_PRODUCERS', ()), patch.object(subject.base, 'CASE_KEYS', ('case',)):
                with self.assertRaisesRegex(ValueError, 'missing its completion receipt'):
                    subject.run(args)

    def test_final_closure_matches_frozen_reviewer_and_completed_resume_is_read_only(self):
        """Exercise actual orchestration/closure; synthetic payloads are not a numerical review."""
        reviewer_path = old.ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-review-v1/review.py'
        if not reviewer_path.exists():
            self.skipTest('work-only frozen reviewer is not present in this checkout')
        module_spec = importlib.util.spec_from_file_location('moving_context_closure_reviewer', reviewer_path)
        reviewer = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(reviewer)
        hashes = {str(i): 'toy-source-'+str(i) for i in range(49)}
        cases = {key: dict(key=key, source_hashes=hashes) for key in old.CASE_KEYS}
        def collect(task):
            spec, directory = task
            directory.mkdir()
            geometry = old.save_arrays(directory/'geometry.npz', toy=np.zeros(1))
            old.write(directory/'population.json', dict(status='all_patterns_and_anchor_geometry_frozen',
                policy=old.POLICY, key=spec['key'], spec=spec, source_hashes=hashes,
                frames=[dict(output_index=i) for i in range(121)], geometry=geometry))
            item = dict(path=str(directory/'population.json'), sha256=old.sha(directory/'population.json'),
                geometry_path=str(directory/'geometry.npz'), geometry_sha256=geometry['sha256'])
            subject.atomic_write(directory/'population-complete.json', item)
            return item
        def score(task):
            item, frozen = task
            old.verify(frozen)
            directory = Path(item['path']).parent
            null = {str(i): old.save_arrays(directory/f'null-source-{i:02}.npz', toy=np.zeros(1)) for i in range(49)}
            contrasts = old.save_arrays(directory/'contrasts.npz', toy=np.zeros(1))
            old.write(directory/'validation.json', dict(status='complete', policy=old.POLICY,
                population=item, source_hashes=hashes, all49_originals_replayed=True,
                contrasts=contrasts, null_evidence=null))
            result = dict(path=str(directory/'validation.json'), sha256=old.sha(directory/'validation.json'))
            subject.atomic_write(directory/'validation-complete.json', result)
            return result
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(out=str(root/'run'), resume=False, workers=1, run='unused', independent='unused')
            with patch.object(subject.base, 'load_inputs', return_value=(cases, {})), \
                    patch.object(subject, 'ProcessPoolExecutor', side_effect=lambda max_workers, **kw: ThreadPoolExecutor(max_workers)), \
                    patch.object(subject, 'collect_case', side_effect=collect) as collector, \
                    patch.object(subject, 'score_case', side_effect=score) as scorer, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(subject.run(args), 0)
                self.assertEqual(collector.call_count, 12); self.assertEqual(scorer.call_count, 12)
                report_sha = old.sha(root/'run/report.json')
                collector.reset_mock(); scorer.reset_mock()
                args.resume = True
                self.assertEqual(subject.run(args), 0)
                collector.assert_not_called(); scorer.assert_not_called()
                self.assertEqual(old.sha(root/'run/report.json'), report_sha)
            stub = dict(totals={}, metrics={}, group_count=0, null_samples_replayed=0)
            with patch.object(reviewer, 'review_case', return_value=stub) as case_review:
                self.assertEqual(reviewer.run(argparse.Namespace(run=str(root/'run'), out=str(root/'review'))), 0)
            self.assertEqual(case_review.call_count, 12)
            self.assertTrue(old.read(root/'review/report.json')['all_bound_files_unchanged'])


if __name__ == '__main__':
    unittest.main()
