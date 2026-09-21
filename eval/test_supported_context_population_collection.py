import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.observed_context_means import collect_observed_context_means
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation
from eval.test_clean_display_family_collection import tiny_case
from eval.test_supported_context_population import context, options
from probes import collect_supported_context_population as census
from probes.supported_context_population import REASONS, classify_supported_population


def source_spec(clean=False):
    case, originals, calls, _, spec = tiny_case(clean)
    spec.update(outside_known={'a': True, 'b': True}, outside_provenance='synthetic independent exterior')
    return case, originals, calls, spec


def mask_inputs(directory, spec, *, supported=True):
    path = directory/'mask.npz'
    np.savez_compressed(path, known=np.full(spec['screen_shape'], supported, bool),
        error=np.array([object()], dtype=object))
    spec['masks'] = [dict(path=str(path), sha256=census.contexts.sha(path), output_index=i, array='known')
        for i in range(121)]


def metadata_pack(root):
    accepted, independent, buckets = root/'accepted', root/'independent.json', root/'buckets'
    cases, bindings, registry, outputs = {}, {}, {}, {}
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        bindings[str(path)] = census.contexts.sha(path)
    for key in census.contexts.CASE_KEYS:
        _, _, _, spec = source_spec(key.endswith('-clean'))
        spec = dict(spec, key=key)
        base = buckets/key/'base.json'
        save(base, dict(key=key, source_hashes=spec['source_hashes'], outside_known={'a': True, 'b': False}))
        meta = buckets/key/'fit.json'
        save(meta, dict(base_fit_path=str(base), base_fit_sha256=bindings[str(base)]))
        registry[key] = dict(fit_path=str(meta), fit_sha256=bindings[str(meta)])
        cases[key] = spec
        for index in range(121):
            path = accepted/'review'/key/'maps'/f'{index:05d}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'bound container; metadata-only loader must not decode this')
            outputs[str(path)] = census.contexts.sha(path)
    save(buckets/'all-fits-frozen.json', dict(cases=registry))
    save(accepted/'review/report.json', dict(verified_output_bindings=outputs))
    save(independent, dict(bindings=outputs))
    inputs = dict(cases=cases, bindings=bindings, accepted_run=str(accepted), producers={}, accepted_receipts={})
    return inputs, accepted, independent, buckets


class SupportedPopulationCollectionTests(unittest.TestCase):
    def test_metadata_loader_binds_all12_all1452_before_any_source_or_mask_decode(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs, accepted, independent, buckets = metadata_pack(Path(temp))
            with patch.object(census.accepted_sources, 'load_inputs', return_value=inputs), \
                    patch.object(census.accepted_sources, 'ACCEPTED', accepted), \
                    patch.object(census.accepted_sources, 'INDEPENDENT', independent), \
                    patch.object(census.accepted_sources, 'BUCKETS', buckets), \
                    patch.object(census, 'known_only', side_effect=AssertionError('mask decoded')), \
                    patch.object(census, '_source_factory', side_effect=AssertionError('source opened')), \
                    patch.object(census, '_query_factory', side_effect=AssertionError('query opened')):
                loaded = census.load_inputs()
                self.assertEqual(len(loaded['cases']), 12)
                self.assertEqual(sum(len(s['masks']) for s in loaded['cases'].values()), 1452)
                self.assertTrue(all(s['outside_known'] == {'a': True, 'b': False} for s in loaded['cases'].values()))
                approval = census.contexts.read(independent)
                approval['bindings'].pop(next(iter(approval['bindings'])))
                independent.write_text(json.dumps(approval))
                with self.assertRaisesRegex(ValueError, 'both accepted receipts'):
                    census.load_inputs()

    def test_unbound_exterior_and_wrong_accepted_revision_refuse(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs, accepted, independent, buckets = metadata_pack(Path(temp))
            with patch.object(census.accepted_sources, 'load_inputs', return_value=inputs), \
                    patch.object(census.accepted_sources, 'ACCEPTED', accepted), \
                    patch.object(census.accepted_sources, 'INDEPENDENT', independent), \
                    patch.object(census.accepted_sources, 'BUCKETS', buckets):
                original = inputs['accepted_run']
                inputs['accepted_run'] = str(Path(temp)/'unaccepted-v26')
                with self.assertRaisesRegex(ValueError, 'accepted V25'):
                    census.load_inputs()
                inputs['accepted_run'] = original
                missing = next(p for p in inputs['bindings'] if p.endswith('/base.json'))
                del inputs['bindings'][missing]
                with self.assertRaisesRegex(ValueError, 'outside-canvas source contract'):
                    census.load_inputs()

    def test_row_strips_exactly_match_full_unchanged_classifier(self):
        rng = np.random.default_rng(479)
        for height, rows in ((9, 1), (9, 2), (9, 4), (9, 128)):
            shape, contract = (height, 11), options()
            accepted = rng.integers(0, 4, shape) != 0
            query = context(shape, contract['local_shape'], contract['query_position'], rng)
            held = context(shape, contract['local_shape'], contract['held_position'], rng)
            expected = classify_supported_population(accepted, query, held, **contract)
            actual = census.classify_frame(accepted, query, held, rows=rows, **contract)
            a, b = actual['arrays'], expected['arrays']
            for name, value in expected['counts'].items():
                self.assertEqual(actual['counts'][name], value)
            np.testing.assert_array_equal(a['reason'], b['reason'])
            np.testing.assert_array_equal(a['packed_states'] & 7, b['query_state'])
            np.testing.assert_array_equal((a['packed_states'] >> 3) & 7, b['held_state'])
            np.testing.assert_array_equal((a['packed_states'] >> 6).astype(bool), b['held_self_missing'])
            np.testing.assert_array_equal(a['group_keys'], b['group_keys'])
            np.testing.assert_array_equal(a['group_counts'], np.diff(b['group_ptr']))
            candidate = b['reason'] == REASONS['candidate']
            for label, side in (('query', query), ('held', held)):
                self.assertEqual(a[label+'_background_bits'].tobytes(), side['background_bits'].tobytes())
                self.assertEqual(a[label+'_bits'].tobytes(), side['bits'].tobytes())
                np.testing.assert_array_equal(a[label+'_background_bits'][candidate], b[label+'_background_bits'])

    def test_both_exterior_is_retained_without_numerical_noop_claim(self):
        shape = (4, 7)
        side = dict(bits=np.zeros(shape, np.uint64), censored=np.zeros(shape, bool),
            exterior=np.ones(shape, bool), visible=np.ones(shape, bool),
            background_bits=np.full((*shape, 3), 64, np.float32).view(np.uint32))
        contract = dict(options(), query_position=(30, 20), held_position=(30, 20))
        result = census.classify_frame(np.ones(shape, bool), side, side, rows=2, **contract)
        self.assertEqual(result['counts']['both_exterior_candidates'], 28)
        self.assertTrue((result['arrays']['reason'] == REASONS['candidate']).all())
        np.testing.assert_array_equal(result['arrays']['group_keys'], [[0, 0, 1, 1]])
        np.testing.assert_array_equal(result['arrays']['group_counts'], [28])
        self.assertFalse(census.POLICY['both_exterior_numerical_noop_proved'])
        self.assertFalse(census.POLICY['accepted_rgb_access'])
        self.assertEqual(census.POLICY['accepted_revision'], 'V25')

    def test_clean_anchors_and_zero_support_preserve_complete_reason_mass(self):
        for clean, anchor in ((True, True), (True, False), (False, True)):
            mask = np.array([[True, False, True], [False, True, True]])
            result = census.classify_frame(mask, None, None, rows=1,
                **dict(options(), clean=clean, anchor=anchor))
            self.assertEqual(result['counts']['accepted_supported'], 4)
            self.assertEqual(result['counts']['candidate_occurrences'], 0)
            self.assertEqual(result['counts']['reasons']['unsupported'], 2)
            self.assertEqual(set(result['arrays']), {'reason', 'packed_states', 'group_keys', 'group_counts'})
        result = census.classify_frame(np.zeros((2, 3), bool), None, None, **options())
        self.assertEqual(result['counts']['reasons']['unsupported'], 6)

    def test_known_reader_never_decodes_error_member(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'mask.npz'
            np.savez_compressed(path, known=np.ones((2, 3), bool), error=np.array([object()], object))
            self.assertTrue(census.known_only(path, (2, 3)).all())
            with self.assertRaises(ValueError): census.known_only(path, (3, 2))

    def test_all49_sources_replayed_three_times_and_context_matches_mean_helper(self):
        case, originals, calls, spec = source_spec()
        with tempfile.TemporaryDirectory() as temp:
            item = census.collect_sources(spec, Path(temp)/'sources', source_factory=lambda _: case)
            self.assertEqual(calls, {i: 3 for i in range(49)})
            records, positions, ids = census._load_source(item, spec)
            for art in ('a', 'b'):
                sources = [CompositeObservation(**vars(o)) for o in originals if o.drawing_id == art]
                table = collect_observed_context_means(iter(sources), case.local_shape,
                    drawing_id=art, expected_fingerprints={o.source_id: observation_fingerprint(o) for o in sources},
                    outside_known=True, outside_provenance='synthetic exterior')
                for position in ((-1, 0), (1, 1), (20, 0)):
                    background = sources[0].background.copy()
                    background[0, 0] = [0., -0., np.nextafter(np.float32(0), np.float32(1))]
                    visible = np.ones(case.screen_shape, bool); visible[0, 1] = False
                    actual = census._context(records[art], background, position, visible, case.local_shape, True)
                    expected = table.query(background, position, unoccluded=visible)
                    for name, value in (('bits', expected.source_bits), ('censored', expected.censored),
                            ('exterior', expected.exterior)):
                        np.testing.assert_array_equal(actual[name], value)

    def test_source_mutation_and_positive_labels_refuse(self):
        for mode in ('fingerprint', 'label', 'roster'):
            case, originals, _, spec = source_spec()
            if mode == 'fingerprint': originals[2].image[0, 0, 0] += 1
            if mode == 'label': originals[2].known_opaque = np.ones(case.screen_shape, bool)
            if mode == 'roster': spec['source_roster']['2'] = 'b'
            with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
                census.collect_sources(spec, Path(temp)/'sources', source_factory=lambda _: case)

    def test_rebound_source_archives_require_exact_schema_roster_and_row_closure(self):
        case, _, _, spec = source_spec()
        with tempfile.TemporaryDirectory() as temp:
            item = census.collect_sources(spec, Path(temp)/'sources', source_factory=lambda _: case)
            with np.load(item['arrays_path'], allow_pickle=False) as archive:
                original = {name: archive[name] for name in archive.files}
            original_report = census.contexts.read(item['path'])
            def rebind(arrays, report):
                np.savez_compressed(item['arrays_path'], **arrays)
                item['arrays_sha256'] = census.contexts.sha(item['arrays_path'])
                report['array_hashes'] = {name: census._array_sha(value) for name, value in arrays.items()}
                report['context_archive']['sha256'] = item['arrays_sha256']
                Path(item['path']).write_text(json.dumps(report))
                item['sha256'] = census.contexts.sha(item['path'])
            changes = ('short_background_bits', 'short_visible', 'short_censored', 'short_source_ids',
                'extra', 'missing', 'background_dtype', 'background_nan', 'visible_dtype',
                'censored_dtype', 'known_shape', 'known_dtype', 'foreign_null_bit',
                'art_dtype', 'wrong_art', 'translation_shape', 'translation_dtype',
                'translation_roundtrip', 'key', 'passes', 'query', 'archive_pointer')
            for change in changes:
                arrays, report = deepcopy(original), deepcopy(original_report)
                if change.startswith('short_'): arrays['a_'+change[6:]] = arrays['a_'+change[6:]][:-1]
                elif change == 'extra': arrays['extra'] = np.zeros(1, np.uint8)
                elif change == 'missing': del arrays['a_censored']
                elif change == 'background_dtype': arrays['a_background_bits'] = arrays['a_background_bits'].astype(np.int64)
                elif change == 'background_nan': arrays['a_background_bits'][0, 0, 0, 0] = 0x7fc00000
                elif change == 'visible_dtype': arrays['a_visible'] = arrays['a_visible'].astype(np.uint8)
                elif change == 'censored_dtype': arrays['a_censored'] = arrays['a_censored'].astype(np.uint8)
                elif change == 'known_shape': arrays['known_bits'] = arrays['known_bits'][:-1]
                elif change == 'known_dtype': arrays['known_bits'] = arrays['known_bits'].astype(np.int64)
                elif change == 'foreign_null_bit': arrays['known_bits'][0, 0] = np.uint64(1 << 63)
                elif change == 'art_dtype': arrays['drawing_ids'] = arrays['drawing_ids'].astype('<U2')
                elif change == 'wrong_art': arrays['drawing_ids'][0] = 'b'
                elif change == 'translation_shape': arrays['translations'] = arrays['translations'][:-1]
                elif change == 'translation_dtype': arrays['translations'] = arrays['translations'].astype(np.float64)
                elif change == 'translation_roundtrip': arrays['translations'][0, 0] = (1 << 53)+1
                elif change == 'key': report['key'] = 'different'
                elif change == 'passes': report['source_passes'] = True
                elif change == 'query': report['query_access'] = True
                elif change == 'archive_pointer': report['context_archive']['path'] = 'different.npz'
                rebind(arrays, report)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    census._load_source(item, spec)
            arrays, report = deepcopy(original), deepcopy(original_report)
            arrays['a_visible'][0, 0, 0] = False
            arrays['a_censored'][0, 0, 0] = True
            rebind(arrays, report)
            records, _, _ = census._load_source(item, spec)
            self.assertFalse(records['a'][0][2][0, 0])
            self.assertTrue(records['a'][0][3][0, 0])

    def test_incomplete_held_self_refuses_entire_case_even_censored_or_unsupported(self):
        for censored in (False, True):
            for supported in (False, True):
                case, originals, _, spec = source_spec()
                with tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    source = census.collect_sources(spec, root/'sources', source_factory=lambda _: case)
                    mask_inputs(root, spec)
                    mask = np.ones(spec['screen_shape'], bool)
                    mask[1, 1] = supported
                    np.savez_compressed(root/'mask.npz', known=mask)
                    for item in spec['masks']:
                        item['sha256'] = census.contexts.sha(root/'mask.npz')
                    provider = SimpleNamespace(visibility=np.ones(case.screen_shape, bool),
                        background=lambda _: self.fail('query context reached after broken held membership'))
                    real_context = census._context
                    def damaged(*args, **kwargs):
                        value = real_context(*args, **kwargs)
                        # Source0 is held at first intermediate. Preserve a different
                        # same-art bit for the censored case to isolate self omission.
                        value['bits'][1, 1] = np.uint64(4 if censored else 0)
                        value['censored'][1, 1] = censored
                        return value
                    with patch.object(census, '_context', side_effect=damaged):
                        with self.assertRaisesRegex(ValueError, 'held-self membership'):
                            census.collect_case(spec, source, root/'frames', rows=1,
                                source_factory=lambda _: case, query_factory=lambda _: provider)
                    self.assertTrue((root/'frames/00000.npz').exists())
                    self.assertFalse((root/'frames/00001.npz').exists())
                    self.assertFalse((root/'frames/report.json').exists())

    def test_complete121_frame_clock_and_no_query_access_on_clean_or_anchor(self):
        for clean in (False, True):
            case, originals, _, spec = source_spec(clean)
            query_calls = []
            def query(index):
                self.assertNotEqual(index % 5, 0)
                query_calls.append(index)
                return originals[(index*24)//60].background
            provider = SimpleNamespace(visibility=np.ones(case.screen_shape, bool), background=query)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = census.collect_sources(spec, root/'sources', source_factory=lambda _: case)
                mask_inputs(root, spec)
                result = census.collect_case(spec, source, root/'frames', rows=1,
                    source_factory=lambda _: case, query_factory=lambda _: provider)
                report = census.contexts.read(result['path'])
                census.verify_case_outputs(result, spec, source)
                self.assertEqual([f['output_index'] for f in report['frames']], list(range(121)))
                self.assertEqual(len(query_calls), 0 if clean else 96)
                self.assertEqual(sum(f['contract']['anchor'] for f in report['frames']), 25)
                self.assertEqual(set(result['output_bindings']), {f['arrays_path'] for f in report['frames']})
                for frame in report['frames']:
                    self.assertEqual(sum(frame['counts']['reasons'].values()), np.prod(case.screen_shape))
                    self.assertEqual(frame['contract']['held_source_id'], frame['output_index']*24//60)
                damaged = deepcopy(report)
                damaged['frames'].pop()
                Path(result['path']).write_text(json.dumps(damaged))
                changed = dict(result, sha256=census.contexts.sha(result['path']))
                with self.assertRaisesRegex(ValueError, 'all121-frame'):
                    census.verify_case_outputs(changed, spec, source)

    def test_fractional_foreground_visibility_is_excluded(self):
        fake = SimpleNamespace(truth=SimpleNamespace(_occluder=(None, np.array([[0., .25, 1.]])),
            background_at=lambda _: np.zeros((1, 3, 3), np.float32)))
        with patch('eval.regression_fixture.make_regression_case', return_value=fake):
            provider = census._query_factory(dict(fixture_kwargs={}, screen_shape=(1, 3)))
        np.testing.assert_array_equal(provider.visibility, [[True, False, False]])

    def test_resource_bound_and_invalid_strip_refuse_before_source(self):
        spec = dict(screen_shape=[1080, 1920], local_shape=[300, 600], clean_confirmed=False)
        plan = census.resource_plan({'synthetic': spec}, 128)
        self.assertGreater(plan['uncompressed_output_bound'], 121*43*1080*1920)
        self.assertEqual(plan['workers'], 1)
        for rows in (0, 257, True, 1.5):
            with self.assertRaises(ValueError): census.resource_plan({'synthetic': spec}, rows)

    def test_all12_source_freeze_before_queries_and_interruption_preserves_partial(self):
        for fail in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                root, events = Path(temp), []
                keys = census.contexts.CASE_KEYS
                inputs = dict(cases={k: dict(key=k, screen_shape=[1, 1], local_shape=[1, 1],
                    clean_confirmed=k.endswith('-clean')) for k in keys}, bindings={},
                    producers={}, accepted_receipts={'synthetic': 'receipt'})
                def source(spec, directory):
                    self.assertFalse(any(e[0] == 'query' for e in events))
                    events.append(('source', spec['key']))
                    directory.mkdir(parents=True)
                    a, b = directory/'source.json', directory/'source.npz'
                    a.write_text('{}'); b.write_bytes(b'synthetic')
                    return dict(key=spec['key'], path=str(a), sha256=census.contexts.sha(a),
                        arrays_path=str(b), arrays_sha256=census.contexts.sha(b))
                def query(spec, source, directory, rows):
                    self.assertEqual(sum(e[0] == 'source' for e in events), 12)
                    self.assertTrue((root/'out/all-sources-frozen.json').exists())
                    events.append(('query', spec['key']))
                    if fail and sum(e[0] == 'query' for e in events) == 2:
                        raise KeyboardInterrupt('synthetic interruption')
                    directory.mkdir(parents=True)
                    path = directory/'report.json'; path.write_text('{}')
                    return dict(key=spec['key'], path=str(path), sha256=census.contexts.sha(path),
                        output_bindings={}, counts={})
                with patch.object(census, 'freeze_producers', return_value={}), \
                        patch.object(census, 'verify_producers'), \
                        patch.object(census, 'verify_case_outputs', side_effect=lambda item, *args:
                            {item['path']: item['sha256']}):
                    call = lambda: census.run(argparse.Namespace(out=root/'out', rows=1),
                        input_loader=lambda: inputs, source_collector=source, case_collector=query)
                    if fail:
                        with self.assertRaises(KeyboardInterrupt): call()
                        self.assertFalse((root/'out/report.json').exists())
                        self.assertEqual(len(list((root/'out/cases').glob('*/report.json'))), 1)
                    else:
                        report = call()
                        self.assertEqual(len(report['cases']), 12)
                        self.assertTrue(report['all_twelve_sources_frozen_before_query_contexts'])

    def test_source_phase_producer_change_refuses_before_queries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            keys = census.contexts.CASE_KEYS
            inputs = dict(cases={k: dict(key=k, screen_shape=[1, 1], local_shape=[1, 1],
                clean_confirmed=True) for k in keys}, bindings={}, producers={}, accepted_receipts={})
            def source(spec, directory):
                directory.mkdir(parents=True)
                path = directory/'x'; path.write_text('source')
                return dict(key=spec['key'], path=str(path), sha256=census.contexts.sha(path),
                    arrays_path=str(path), arrays_sha256=census.contexts.sha(path))
            with patch.object(census, 'freeze_producers', return_value={}), \
                    patch.object(census, 'verify_producers', side_effect=ValueError('producer changed')):
                with self.assertRaisesRegex(ValueError, 'producer changed'):
                    census.run(argparse.Namespace(out=root/'out', rows=1), input_loader=lambda: inputs,
                        source_collector=source, case_collector=lambda *a, **kw: self.fail('query reached'))
            self.assertFalse((root/'out/all-sources-frozen.json').exists())
            self.assertFalse((root/'out/report.json').exists())


if __name__ == '__main__':
    unittest.main()
