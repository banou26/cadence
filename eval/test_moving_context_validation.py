import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import moving_context_validation as subject
from probes.context_mean_contrast import mean_contrast_stencil, sample_contrasts


def observation(sid, identity='a', shape=(12, 18), translation=(0, 0), image=None):
    background = np.full((*shape, 3), 100, np.float32)
    matrix = np.eye(3)
    matrix[:2, 2] = translation
    return SimpleNamespace(source_id=sid, drawing_id=identity, time=sid/24,
        image=background.copy() if image is None else image, background=background,
        unoccluded=np.ones(shape, bool), local_to_screen=matrix,
        known_opaque=None, known_transparent=None)


def side(*, known=False, bits=1, censored=False, exterior=False):
    return dict(known=np.array([[known]]), bits=np.array([[bits]], np.uint64),
        censored=np.array([[censored]]), exterior=np.array([[exterior]]))


class ContextSelectionTests(unittest.TestCase):
    def test_fractional_translation_is_rejected(self):
        for value in ([.1, 0], [0, np.nan], [0, np.inf], [1 << 64, 0], [0, 0, 0]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                subject.integer_position(value)
        np.testing.assert_array_equal(subject.integer_position([2., -1.]), [2, -1])

    def test_uint32_contexts_do_not_merge_signed_zero_or_subnormals(self):
        stored = np.zeros((1, 3, 3), np.float32)
        stored[0, 1] = np.nextafter(np.float32(0), np.float32(1))
        stored[0, 2] = 12
        records = [(4, stored.view(np.uint32).copy(), np.ones((1, 3), bool), np.zeros((1, 3), bool))]
        query = stored.copy(); query[0, 0, 0] = -0.
        bits, censored = subject.context_bits(records, query, [0, 0], np.ones((1, 3), bool), (1, 3))
        np.testing.assert_array_equal(bits, [[0, 16, 16]])
        self.assertFalse(censored.any())

    def test_visibility_and_censoring_are_not_donor_discarding(self):
        b = np.full((1, 2, 3), 20, np.float32)
        record = (2, b.view(np.uint32).copy(), np.array([[True, False]]), np.array([[True, False]]))
        bits, censored = subject.context_bits([record], b, [0, 0], np.ones((1, 2), bool), (1, 2))
        np.testing.assert_array_equal(bits, [[4, 0]])
        np.testing.assert_array_equal(censored, [[True, False]])

    def test_no_context_is_not_exterior_cancellation(self):
        rows, mass, counts, _ = subject.classify(side(bits=0), side(), np.ones((1, 1), bool))
        self.assertEqual(len(rows), 0)
        self.assertEqual(counts['query_missing_context'], 1)
        rows, mass, counts, _ = subject.classify(side(bits=0, exterior=True), side(), np.ones((1, 1), bool))
        np.testing.assert_array_equal(rows, [[0, 1, 1, 0]])
        np.testing.assert_array_equal(mass, [1])

    def test_known_fitted_side_still_needs_an_uncensored_context(self):
        for other in (side(known=True, bits=0), side(known=True, censored=True)):
            rows, _, counts, _ = subject.classify(side(), other, np.ones((1, 1), bool))
            self.assertEqual(len(rows), 0)
        rows, _, counts, _ = subject.classify(side(), side(known=True, bits=8), np.ones((1, 1), bool))
        np.testing.assert_array_equal(rows, [[1, 8, 0, 0]])

    def test_already_supported_and_occluded_pixels_are_not_added(self):
        for q, h, visibility in ((side(known=True), side(known=True), True), (side(), side(), False)):
            rows, _, _, _ = subject.classify(q, h, np.array([[visibility]]))
            self.assertEqual(len(rows), 0)

    def test_sources_have_private_bits_and_separate_artwork(self):
        observations = [observation(s, 'a' if s < 25 else 'b') for s in range(49)]
        hashes = {str(o.source_id): subject.observation_hash(o) for o in observations}
        facade = SimpleNamespace(source_ids=tuple(range(49)), source_fps=24,
            drawing_ids=('a', 'b'), screen_shape=(12, 18), local_shape=(2, 2),
            source_observation=lambda sid: observations[sid],
            drawing_id_at_source=lambda sid: observations[sid].drawing_id)
        records, translations, identities, known, actual = subject.source_tables(facade, hashes, {'a': True, 'b': True})
        self.assertEqual(len(records['a']), 25); self.assertEqual(len(records['b']), 24)
        observations[0].background[:] = 1
        self.assertEqual(records['a'][0][1][0, 0, 0], np.float32(100).view(np.uint32))
        self.assertEqual(actual, hashes)
        self.assertEqual(int(known[0, 0]), 0)
        self.assertEqual(int(known[6, 6]), (1 << 49)-1)
        _, _, _, restricted, _ = subject.source_tables(facade,
            {str(o.source_id): subject.observation_hash(o) for o in observations}, {'a': False, 'b': True})
        self.assertEqual(int(restricted[6, 6]), ((1 << 49)-1)^((1 << 25)-1))

    def test_complete_roster_and_fingerprints_are_required(self):
        facade = SimpleNamespace(source_ids=(0, 1), source_fps=24)
        with self.assertRaisesRegex(ValueError, 'roster'):
            subject.source_tables(facade, {}, {})


class GeometryAndContrastTests(unittest.TestCase):
    def test_whole_footprints_have_disjoint_guarded_bands(self):
        translations = np.array([[0, 0], [2, 1], [4, 2]], np.int64)
        stencil = mean_contrast_stencil(translations, [1, 0], [0, 0], [0, 1, 2], [0, 1, 2])
        known = np.full((48, 48), 7, np.uint64)
        tx, vx, report = subject.select_anchors(known, translations, stencil,
            search_cap=31, train_cap=11, validation_cap=7)
        self.assertEqual(report['axis'], 1)
        self.assertEqual(len(tx), 11); self.assertEqual(len(vx), 7)
        for anchors, band in zip((tx, vx), report['bands']):
            self.assertTrue(subject.footprint_in_band(anchors, stencil, report['axis'], band).all())
        train_sites = set(map(tuple, (tx[:, None]+stencil.offsets[None]).reshape(-1, 2)))
        validation_sites = set(map(tuple, (vx[:, None]+stencil.offsets[None]).reshape(-1, 2)))
        self.assertFalse(train_sites & validation_sites)
        self.assertLessEqual(max(report['searched']), 31)

    def test_unavailable_search_and_exact_cancellation_are_distinct(self):
        t = np.array([[0, 0], [2, 0]], np.int64)
        moving = mean_contrast_stencil(t, [1, 0], [0, 0], [0, 1], [0, 1])
        zero = mean_contrast_stencil(t, [0, 0], [0, 0], [0, 1], [0, 1])
        for s, cancellation in ((moving, False), (zero, True)):
            tx, vx, report = subject.select_anchors(np.zeros((32, 32), np.uint64), t, s)
            self.assertEqual(len(tx)+len(vx), 0)
            self.assertEqual(report['algebraic_cancellation'], cancellation)

    def test_absent_time_and_wrong_offset_controls_fail_closed(self):
        translations = np.array([[0, 0], [2, 0]], np.int64)
        true, fixed, wrong = subject.stencils(translations, [1, 0], [0, 0], [3, 3])
        self.assertEqual(len(fixed.weights), 0)
        self.assertEqual(len(wrong.weights), 0)
        known = np.full((12, 12), 1, np.uint64)
        self.assertFalse(subject.footprint_available(known, np.array([[5, 5]]), true).any())

    def test_wrong_control_must_stay_inside_its_band(self):
        translations = np.array([[0, 0]], np.int64)
        s = mean_contrast_stencil(translations, [0, -9], [0, 0], [0], np.array([], np.int64))
        self.assertFalse(subject.footprint_in_band(np.array([[3, 3]]), s, 1, [0, 10]).any())

    def test_streamed_contrast_matches_joint_helper_and_correlation(self):
        translations = np.array([[0, 0], [1, 0], [2, 0]], np.int64)
        stencil = mean_contrast_stencil(translations, [1, 0], [0, 0], [0, 1, 2], [0, 1, 2])
        values = np.repeat(np.arange(14, dtype=float)[None, None, :, None], 3, 3)
        values = np.broadcast_to(values, (3, 8, 14, 3)).copy()
        anchors = np.array([[4, 3], [7, 5]], np.int64)
        expected = sample_contrasts(values, np.full((8, 14), 7, np.uint64), anchors, stencil)
        actual = np.zeros((2, 3))
        for sid in range(3):
            rows = stencil.source_ids == sid
            xy = anchors[:, None]+stencil.offsets[None, rows]
            actual += np.einsum('knc,n->kc', values[sid, xy[..., 1], xy[..., 0]], stencil.weights[rows])
        np.testing.assert_allclose(actual, expected, atol=1e-15)
        np.testing.assert_allclose(actual, -1)


class DriverTests(unittest.TestCase):
    def test_source_snapshot_is_a_copy_and_not_a_native_archive(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'probes/a.py'; source.parent.mkdir(); source.write_text('bound source\n')
            native = root/'work/a.npz'; native.parent.mkdir(); native.write_bytes(b'archive')
            bindings = {str(source): subject.sha(source), str(native): subject.sha(native)}
            with patch.object(subject, 'ROOT', root):
                copied = subject.snapshot_sources(root/'study', bindings)
            self.assertEqual(set(copied), {str(root/'study/producers/probes/a.py')})
            source.write_text('later source\n')
            subject.verify(copied)
            self.assertEqual((root/'study/producers/probes/a.py').read_text(), 'bound source\n')

    def test_real_shaped_facade_collects_all121_without_target_artwork(self):
        observations = [observation(sid, 'a' if sid < 25 else 'b', shape=(16, 32),
            translation=(sid//8, 0)) for sid in range(49)]
        hashes = {str(o.source_id): subject.observation_hash(o) for o in observations}
        calls, query_times = [], []
        def original(sid):
            calls.append(sid)
            return observations[sid]
        class Forbidden:
            def __array__(self, *args, **kwargs):
                raise AssertionError('premultiplied foreground must not be read')
        class QueryContext:
            _occluder = (Forbidden(), np.zeros((16, 32), np.float32))
            def background_at(self, time):
                query_times.append(time)
                return np.full((16, 32, 3), 100, np.float32)
            def render(self, *args, **kwargs):
                raise AssertionError('query target RGB must not be read')
        case = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'), source_fps=24,
            local_shape=(2, 2), screen_shape=(16, 32), source_observation=original,
            drawing_id_at_source=lambda sid: observations[sid].drawing_id,
            source_local_to_screen=lambda sid: observations[sid].local_to_screen,
            truth=QueryContext())
        matrices = [o.local_to_screen for o in observations]
        identities = [o.drawing_id for o in observations]
        expected, support = [], np.zeros((2, 2), bool)
        for index in range(121):
            sid, identity, position = subject.geometry(index, matrices, identities)
            q = subject.support_mask(support, position, case.screen_shape, case.truth._occluder[1], True)[0]
            h = subject.support_mask(support, matrices[sid][:2, 2], case.screen_shape, case.truth._occluder[1], True)[0]
            expected.append(subject.array_sha(q & h))
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            files = {}
            for identity in ('a', 'b'):
                path = base/(identity+'.npz')
                subject.save_arrays(path, supported=support,
                    alpha=np.array(['must not unpickle this field'], dtype=object))
                files[identity] = str(path)
            spec = dict(key='toy-grain', condition='grain', fixture_kwargs={}, source_hashes=hashes,
                support_files=files, outside_known={'a': True, 'b': True},
                expected_canonical_support_hashes=expected, expected_accepted_support_hashes=expected)
            with patch('eval.regression_fixture.make_regression_case', return_value=case):
                item = subject.collect_case((spec, base/'population'))
            report, arrays = subject._load_population(item)
            self.assertEqual(query_times, [i/60 for i in range(121)])
            self.assertEqual(len(report['frames']), 121)
            self.assertEqual(calls, list(range(49))*2)
            self.assertEqual(sum(row['occurrences'] for row in report['groups']), report['totals']['eligible'])
            self.assertEqual(set(report['source_roster']), {'a', 'b'})

    def test_original_only_scoring_replays_all49_and_tests_wrong_zero_model(self):
        observations = []
        for sid in range(49):
            noise = np.broadcast_to(np.arange(16, dtype=np.float32)[None, :, None]/8, (16, 16, 3))
            observations.append(observation(sid, 'a' if sid < 25 else 'b',
                shape=(16, 16), image=np.float32(100)+noise))
        calls = []
        def original(sid):
            calls.append(sid)
            return observations[sid]
        facade = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a', 'b'),
            local_shape=(2, 2), screen_shape=(16, 16), source_observation=original,
            drawing_id_at_source=lambda sid: observations[sid].drawing_id)
        hashes = {str(o.source_id): subject.observation_hash(o) for o in observations}
        outside = {'a': True, 'b': False}
        _, translations, identities, known, _ = subject.source_tables(facade, hashes, outside)
        calls.clear()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            geometry = subject.save_arrays(directory/'geometry.npz', translations=translations,
                drawing_ids=identities, known_bits=known,
                train_xy=np.array([[5, 2], [7, 2]], np.int64),
                validation_xy=np.array([[5, 12], [7, 12]], np.int64),
                train_ptr=np.array([0, 2], np.int64), validation_ptr=np.array([0, 2], np.int64),
                control_available=np.ones((4, 2), bool))
            path = directory/'population.json'
            subject.write(path, dict(status='all_patterns_and_anchor_geometry_frozen', key='toy',
                policy=subject.POLICY, source_hashes=hashes, source_roster=identities.tolist(),
                spec=dict(fixture_kwargs={}, outside_known=outside),
                groups=[dict(query=[1, 0], held=[0, 0], bits=[3, 3], occurrences=19)]))
            item = dict(path=str(path), sha256=subject.sha(path),
                geometry_path=str(directory/'geometry.npz'), geometry_sha256=geometry['sha256'])
            with patch('eval.regression_fixture.make_regression_case', return_value=facade):
                result = subject.score_case((item, {str(path): subject.sha(path)}))
            self.assertEqual(calls, list(range(49)))
            report = subject.read(result['path'])
            modes = report['scores'][0]['modes']
            self.assertEqual(modes['paired']['status'], 'empirically_scored')
            np.testing.assert_allclose(modes['paired']['validation_rmse'], .125)
            for mode in ('fixed_screen', 'wrong_held_offset'):
                self.assertEqual(modes[mode]['status'], 'exact_algebraic_cancellation')
                self.assertEqual(modes[mode]['measured_samples'], 0)
                np.testing.assert_allclose(modes[mode]['primary_target_validation']['predicted_rmse'], 0)
                np.testing.assert_allclose(modes[mode]['primary_target_validation']['validation_rmse'], .125)
            for sid, binding in report['null_evidence'].items():
                with np.load(directory/binding['path'], allow_pickle=False) as archive:
                    self.assertEqual(set(archive.files), {'xy', 'original', 'background'})
                    self.assertTrue(np.all(np.any(archive['xy'] >= 2, axis=1)))
                    if int(sid) >= 2:
                        self.assertEqual(len(archive['xy']), 0)

    def test_stage_order_all12_populations_before_any_scoring(self):
        class SequentialPool:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def map(self, fn, rows): return [fn(row) for row in rows]
        with TemporaryDirectory() as temporary:
            output = Path(temporary)/'study'
            calls = []
            specs = {key: dict(key=key) for key in subject.CASE_KEYS}
            def population(task):
                spec, path = task; path.mkdir()
                p = path/'population.json'; p.write_text('{}')
                g = path/'geometry.npz'; g.write_bytes(b'geometry')
                calls.append(spec['key'])
                return dict(path=str(p), sha256=subject.sha(p), geometry_path=str(g), geometry_sha256=subject.sha(g))
            def scoring(task):
                self.assertEqual(len(calls), 12)
                self.assertTrue((output/'all-patterns-frozen.json').exists())
                item, frozen = task
                subject.verify(frozen)
                path = Path(item['path']).parent/'validation.json'
                arrays = path.parent/'contrasts.npz'; arrays.write_bytes(b'contrasts')
                subject.write(path, dict(contrasts=dict(path=arrays.name, sha256=subject.sha(arrays)), null_evidence={}))
                return dict(path=str(path), sha256=subject.sha(path))
            with patch.object(subject, 'load_inputs', return_value=(specs, {})), \
                    patch.object(subject, 'NEW_PRODUCERS', ()), \
                    patch.object(subject, 'collect_case', population), \
                    patch.object(subject, 'score_case', scoring), \
                    patch.object(subject, 'ProcessPoolExecutor', SequentialPool):
                self.assertEqual(subject.run(argparse.Namespace(out=str(output), run='unused', independent='unused', workers=2)), 0)
            self.assertTrue(subject.read(output/'report.json')['all12_patterns_frozen_before_any_contrasts'])

    def test_incomplete_accepted_review_is_rejected(self):
        with TemporaryDirectory() as temporary:
            p = Path(temporary)/'review.json'; p.write_text('{"status":"incomplete"}')
            with self.assertRaisesRegex(ValueError, 'independently accepted'):
                subject.load_inputs(temporary, p)


if __name__ == '__main__':
    unittest.main()
