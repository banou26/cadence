"""Sparse original-only replay controls on tiny synthetic source archives."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_context_population_collection import source_spec
from probes import collect_supported_context_population as census
from probes import supported_mean_null_replay as replay


def tiny_source(root):
    facade, originals, calls, spec = source_spec(False)
    # Deliberately separated float32 values expose subtraction-before-casting
    # loss. These are synthetic arithmetic controls, not a grain-noise model.
    for sid, obs in enumerate(originals):
        obs.background[0, 0] = np.float32(.1)
        obs.image[0, 0] = np.float32(100.25+sid/16)
        obs.image[3, 4] += np.float32(.5)
    originals[7].image[0, 1, 0] = 0
    originals[8].unoccluded[3, 0] = False
    spec['source_hashes'] = {str(sid): replay.observation_hash(obs) for sid, obs in enumerate(originals)}
    item = census.collect_sources(spec, root/'source', source_factory=lambda _: facade)
    geometry = replay.recipes._source(spec, item)
    calls.clear()
    return facade, originals, calls, spec, item, geometry


def requests():
    for sid in range(49):
        yield sid, np.array([] if sid % 7 == 0 else [[0, 0], [4, 3]], np.int64).reshape(-1, 2)


class SparseNullReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.facade, self.originals, self.calls, self.spec, self.source, self.geometry = tiny_source(self.root)
        self.output = self.root/'replay'

    def run_replay(self, coords=None, facade=None, geometry=None):
        return replay.replay_case(self.facade if facade is None else facade, self.spec, self.source,
            self.geometry if geometry is None else geometry, requests() if coords is None else coords, self.output)

    def assert_incomplete(self):
        self.assertFalse((self.output/'report.json').exists())
        self.assertEqual(json.loads((self.output/'partial.json').read_text())['status'], 'incomplete')

    def test_all49_lazy_replay_exact_sparse_float32_and_float64_provider(self):
        events = []
        actual_read = self.facade.source_observation

        def original(sid):
            self.assertEqual(events[-1], ('request', sid))
            events.append(('original', sid))
            return actual_read(sid)

        def coordinates():
            for sid, xy in requests():
                if sid:
                    self.assertEqual(events[-1], ('original', sid-1))
                events.append(('request', sid))
                yield sid, xy

        self.facade.source_observation = original
        spec_before, source_before = deepcopy(self.spec), deepcopy(self.source)
        item = self.run_replay(coords=coordinates())
        self.assertEqual(set(self.calls.values()), {1})
        self.assertEqual(set(self.calls), set(range(49)))
        report = json.loads(Path(item['path']).read_text())
        self.assertEqual(report['counts'], dict(sources=49, samples=84, empty_sources=7))
        self.assertEqual(len(report['sources']), 49)
        self.assertEqual(self.spec, spec_before)
        self.assertEqual(self.source, source_before)
        for row in report['sources']:
            self.assertEqual(set(row['array_hashes']), {'xy', 'original', 'background'})
            with np.load(row['path'], allow_pickle=False) as archive:
                xy = archive['xy']
                self.assertEqual(archive['original'].dtype, np.float32)
                self.assertEqual(archive['background'].dtype, np.float32)
                np.testing.assert_array_equal(archive['original'], self.originals[row['source_id']].image[xy[:, 1], xy[:, 0]])
                np.testing.assert_array_equal(archive['background'], self.originals[row['source_id']].background[xy[:, 1], xy[:, 0]])
        with replay.load_provider(item) as provider:
            self.assertEqual(provider.source_ids, tuple(range(49)))
            self.assertEqual(provider.screen_shape, (4, 5))
            xy = np.array([[4, 3], [0, 0], [4, 3]], np.int64)
            value = provider.read(1, xy)
            expected = (self.originals[1].image[xy[:, 1], xy[:, 0]].astype(np.float64)
                - self.originals[1].background[xy[:, 1], xy[:, 0]].astype(np.float64))
            np.testing.assert_array_equal(value, expected)
            self.assertEqual(value.dtype, np.float64)
            self.assertFalse(value.flags.writeable)
            self.assertNotEqual(value[1, 0], float(np.float32(
                self.originals[1].image[0, 0, 0]-self.originals[1].background[0, 0, 0])))
            self.assertEqual(provider.cached_source_id, 1)
            provider.read(2, np.array([[0, 0]], np.int64))
            self.assertEqual(provider.cached_source_id, 2)
            self.assertEqual(provider.read(0, np.empty((0, 2), np.int64)).shape, (0, 3))
            self.assertEqual(provider.cached_source_id, 0)
            provider.verify()
        self.assertIsNone(provider.cached_source_id)
        with self.assertRaisesRegex(ValueError, 'closed'):
            provider.read(1, xy)

    def test_all_empty_sources_still_replay_all49_fingerprints_and_null_masks(self):
        item = self.run_replay(coords=((sid, np.empty((0, 2), np.int64)) for sid in range(49)))
        self.assertEqual(item['counts'], dict(sources=49, samples=0, empty_sources=49))
        self.assertEqual(set(self.calls.values()), {1})
        self.assertEqual(len(self.calls), 49)
        with replay.load_provider(item) as provider:
            with self.assertRaisesRegex(ValueError, 'not frozen/replayed'):
                provider.read(0, np.array([[0, 0]], np.int64))

    def test_missing_duplicate_out_of_order_extra_and_trailing_failure_sources_refuse(self):
        for mode in ('short', 'duplicate', 'order', 'extra', 'trailing-error', 'close-error'):
            with self.subTest(mode=mode):
                self.output = self.root/mode
                values = list(requests())
                if mode == 'short': values.pop()
                if mode == 'duplicate': values[1] = values[0]
                if mode == 'order': values[0], values[1] = values[1], values[0]
                if mode == 'extra': values.append(values[-1])
                if mode == 'trailing-error':
                    def broken():
                        yield from values
                        raise RuntimeError('failed after last source')
                    coords = broken()
                elif mode == 'close-error':
                    class CloseFailure:
                        def __iter__(self): return self
                        def __next__(self): return next(self.values)
                        def close(self): raise RuntimeError('failed coordinate close')
                    coords = CloseFailure(); coords.values = iter(values)
                else:
                    coords = iter(values)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.run_replay(coords=coords)
                self.assert_incomplete()

    def test_coordinate_dtype_bounds_duplicates_and_row_order_refuse_before_original(self):
        for name, xy in (
                ('dtype', np.array([[0, 0]], np.int32)),
                ('float', np.array([[0., 0.]], np.float64)),
                ('bounds', np.array([[5, 0]], np.int64)),
                ('negative', np.array([[-1, 0]], np.int64)),
                ('duplicate', np.array([[0, 0], [0, 0]], np.int64)),
                ('row_order', np.array([[4, 3], [0, 0]], np.int64))):
            with self.subTest(name=name):
                self.output = self.root/name
                values = list(requests()); values[0] = 0, xy
                with self.assertRaises(ValueError):
                    self.run_replay(coords=iter(values))
                self.assertFalse(self.calls)
                self.assert_incomplete()

    def test_uncertified_canvas_censored_and_occluded_coordinate_requests_refuse(self):
        for name, sid, xy in (
                ('canvas', 0, [1, 1]), ('censored', 7, [1, 0]), ('occluded', 8, [0, 3])):
            with self.subTest(name=name):
                self.output = self.root/name
                values = list(requests()); values[sid] = sid, np.array([xy], np.int64)
                with self.assertRaisesRegex(ValueError, 'uncertified'):
                    self.run_replay(coords=iter(values))
                self.assert_incomplete()

    def test_rebound_wrong_full_null_certification_outside_requested_pixels_refuses(self):
        source_path, archive_path = Path(self.source['path']), Path(self.source['arrays_path'])
        with np.load(archive_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays['known_bits'][0, 4] ^= np.uint64(1)
        np.savez_compressed(archive_path, **arrays)
        body = json.loads(source_path.read_text())
        body['array_hashes']['known_bits'] = replay._array_sha(arrays['known_bits'])
        self.source['arrays_sha256'] = replay.sha(archive_path)
        body['context_archive']['sha256'] = self.source['arrays_sha256']
        source_path.write_text(json.dumps(body))
        self.source['sha256'] = replay.sha(source_path)
        wrong = replay.recipes._source(self.spec, self.source)
        with self.assertRaisesRegex(ValueError, 'complete source certified-null'):
            self.run_replay(geometry=wrong)
        self.assert_incomplete()

    def test_original_fingerprint_identity_time_or_pose_changes_refuse(self):
        actual_read = self.facade.source_observation
        for mode in ('image', 'source_id', 'drawing_id', 'time', 'pose'):
            with self.subTest(mode=mode):
                self.output = self.root/mode
                def changed(sid):
                    obs = deepcopy(actual_read(sid))
                    if mode == 'image': obs.image[0, 4] += 1
                    if mode == 'source_id': obs.source_id = True
                    if mode == 'drawing_id': obs.drawing_id = 'b'
                    if mode == 'time': obs.time += .01
                    if mode == 'pose': obs.local_to_screen[0, 2] += 1
                    return obs
                self.facade.source_observation = changed
                with self.assertRaisesRegex(ValueError, 'fingerprint, identity, clock or pose'):
                    self.run_replay()
                self.assert_incomplete()

    def test_target_capable_facade_and_wrong_geometry_refuse_before_originals(self):
        bad = SimpleNamespace(**vars(self.facade), truth=object())
        with self.assertRaisesRegex(ValueError, 'restricted'):
            self.run_replay(facade=bad)
        wrong = replay.SupportedMeanGeometry('other', self.geometry.translations,
            self.geometry.drawing_ids, self.geometry.known_bits)
        with self.assertRaisesRegex(ValueError, 'matching immutable'):
            self.run_replay(geometry=wrong)
        self.assertFalse(self.calls)
        self.assertFalse(self.output.exists())

    def test_iterator_coordinate_aliases_are_copied_before_original_callback(self):
        xy = np.array([[0, 0]], np.int64)
        actual = self.facade.source_observation
        def mutate(sid):
            xy[:] = [4, 3]
            return actual(sid)
        self.facade.source_observation = mutate
        values = list(requests()); values[0] = 0, xy
        item = self.run_replay(coords=iter(values))
        report = json.loads(Path(item['path']).read_text())
        with np.load(report['sources'][0]['path'], allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['xy'], [[0, 0]])

    def test_provider_missing_coordinate_unknown_source_dtype_and_empty_behavior(self):
        item = self.run_replay()
        with replay.load_provider(item) as provider:
            for sid, xy in ((1, np.array([[4, 0]], np.int64)),
                            (0, np.array([[0, 0]], np.int64))):
                with self.assertRaisesRegex(ValueError, 'not frozen/replayed'):
                    provider.read(sid, xy)
            for sid in (-1, 49, True):
                with self.assertRaisesRegex(ValueError, 'unknown'):
                    provider.read(sid, np.empty((0, 2), np.int64))
            with self.assertRaisesRegex(ValueError, 'int64'):
                provider.read(1, np.array([[0, 0]], np.int32))
            with self.assertRaisesRegex(ValueError, 'outside'):
                provider.read(1, np.array([[0, 4]], np.int64))
            self.assertEqual(provider.read(0, np.empty((0, 2), np.int64)).shape, (0, 3))

    def test_provider_one_source_cache_is_immutable_and_verify_detects_late_file_mutation(self):
        item = self.run_replay()
        with replay.load_provider(item) as provider:
            first = provider.read(1, np.array([[0, 0]], np.int64))
            path = self.output/'null-source-01.npz'
            path.write_bytes(b'late on-disk mutation')
            np.testing.assert_array_equal(provider.read(1, np.array([[0, 0]], np.int64)), first)
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                provider.verify()
            provider.read(2, np.array([[0, 0]], np.int64))
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                provider.read(1, np.array([[0, 0]], np.int64))

    def test_rebound_sparse_array_wrong_dtype_and_membership_refuse_on_cache_load(self):
        for mode in ('dtype', 'membership'):
            with self.subTest(mode=mode):
                self.output = self.root/mode
                item = self.run_replay()
                report = json.loads(Path(item['path']).read_text())
                row = report['sources'][1]
                with np.load(row['path'], allow_pickle=False) as archive:
                    arrays = {name: archive[name] for name in archive.files}
                if mode == 'dtype': arrays['original'] = arrays['original'].astype(np.float64)
                else: arrays['xy'][0] = [1, 1]
                np.savez_compressed(row['path'], **arrays)
                row['sha256'] = replay.sha(row['path'])
                row['array_hashes'] = {name: replay._array_sha(value) for name, value in arrays.items()}
                row['requested_xy_sha256'] = row['array_hashes']['xy']
                report['output_bindings'][row['path']] = row['sha256']
                Path(item['path']).write_text(json.dumps(report))
                item['sha256'] = replay.sha(item['path'])
                item['output_bindings'] = report['output_bindings']
                with replay.load_provider(item) as provider:
                    with self.assertRaises(ValueError):
                        provider.read(1, np.array([[0, 0]], np.int64))

    def test_late_metadata_or_earlier_output_mutation_prevents_completion(self):
        actual = self.facade.source_observation
        for mode in ('metadata', 'output'):
            with self.subTest(mode=mode):
                self.output = self.root/mode
                def changed(sid):
                    if sid == 48:
                        if mode == 'metadata': self.spec['changed'] = True
                        else: (self.output/'null-source-00.npz').write_bytes(b'corrupted earlier output')
                    return actual(sid)
                self.facade.source_observation = changed
                with self.assertRaises(ValueError):
                    self.run_replay()
                self.spec.pop('changed', None)
                self.assert_incomplete()

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        retained = self.output/'keep.txt'; retained.write_text('keep')
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.run_replay()
        self.assertEqual(retained.read_text(), 'keep')
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()
