import contextlib
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_moving_context_validation import observation
from probes import moving_context_validation as old
from probes import moving_context_validation_fast as fast
from probes import chunked_context_scoring as subject


class ArrayProvider:
    def __init__(self, values, ids=None):
        self.values = values
        self.source_ids = tuple(range(len(values))) if ids is None else tuple(ids)
        self.screen_shape = tuple(values.shape[1:3])
        self.calls = []

    def read(self, sid, xy):
        self.calls.append((sid, xy.copy()))
        return self.values[self.source_ids.index(sid), xy[:, 1], xy[:, 0]]


def fixture(*, censored=False):
    shape = (16, 16)
    y, x = np.indices(shape)
    shared = np.sin(x/5)+np.cos(y/7)
    observations = []
    for sid in range(49):
        noise = (np.cos(.11*sid)*shared+.03*sid*np.sin(x/3+y/4))[:, :, None]
        image = np.float32(100)+(noise*np.array([1., .7, -.2])).astype(np.float32)
        if censored and sid == 0:
            image[2, 5] = 0
        observations.append(observation(sid, 'a', shape=shape, image=image))
    calls = []
    def source(sid):
        calls.append(sid)
        return observations[sid]
    case = SimpleNamespace(source_ids=tuple(range(49)), drawing_ids=('a',), source_fps=24,
        local_shape=(2, 2), screen_shape=shape, source_observation=source,
        drawing_id_at_source=lambda sid: 'a')
    hashes = {str(o.source_id): old.observation_hash(o) for o in observations}
    _, translations, identities, known, _ = old.source_tables(case, hashes, {'a': True})
    residuals = np.stack([o.image.astype(np.float64)-o.background.astype(np.float64) for o in observations])
    calls.clear()
    return case, hashes, translations, identities, known, residuals, calls


def group(index, translations, known, query, held, masks, *, anchors=None):
    anchors = np.array([[5, 2], [7, 2], [6, 12], [8, 12]], np.int64) if anchors is None else anchors
    variants = old.stencils(translations, query, held, masks)
    ntrain = min(2, len(anchors))
    bands = ((0, 4), (12, 16))
    available = np.column_stack([fast.footprint_available(known, anchors, stencil)
        & np.concatenate([fast.footprint_in_band(a, stencil, 1, band)
            for a, band in zip((anchors[:ntrain], anchors[ntrain:]), bands)]) for stencil in variants])
    return subject.FrozenContrastGroup(index, 19+index, anchors, ntrain, variants, available, 1, bands)


def old_result(directory, case, hashes, translations, identities, known, groups, rows):
    train_ptr, validation_ptr, train, validation, controls = [0], [0], [], [], []
    for g in groups:
        train.append(g.anchors[:g.training]); validation.append(g.anchors[g.training:])
        train_ptr.append(train_ptr[-1]+g.training)
        validation_ptr.append(validation_ptr[-1]+len(g.anchors)-g.training)
        controls.append(g.available[:, 1:])
    geometry = old.save_arrays(directory/'geometry.npz', translations=translations, drawing_ids=identities,
        known_bits=known, train_xy=np.concatenate(train), validation_xy=np.concatenate(validation),
        train_ptr=np.array(train_ptr, np.int64), validation_ptr=np.array(validation_ptr, np.int64),
        control_available=np.concatenate(controls))
    population = directory/'population.json'
    old.write(population, dict(status='all_patterns_and_anchor_geometry_frozen', key='toy', policy=old.POLICY,
        source_hashes=hashes, source_roster=identities.tolist(),
        spec=dict(fixture_kwargs={}, outside_known={'a': True}), groups=rows))
    item = dict(path=str(population), sha256=old.sha(population), geometry_path=str(directory/'geometry.npz'),
        geometry_sha256=geometry['sha256'])
    with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
        result = old.score_case((item, {str(population): old.sha(population)}))
    report = old.read(result['path'])
    with np.load(directory/report['contrasts']['path'], allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return report, arrays


class EquivalenceTests(unittest.TestCase):
    def test_correlated_sparse_sources_cancellation_and_primary_targets_match_v1_bytes(self):
        case, hashes, translations, identities, known, values, calls = fixture()
        shared = (1 << 0) | (1 << 12) | (1 << 48)
        declarations = [([1, 0], [0, 0], [shared, shared]),
            ([1, 0], [0, 0], [(1 << 0) | (1 << 12), (1 << 12) | (1 << 48)]),
            ([0, 0], [0, 0], [shared, shared])]
        groups, rows = [], []
        for index, (q, h, masks) in enumerate(declarations):
            anchors = np.empty((0, 2), np.int64) if index == 2 else None
            g = group(index, translations, known, q, h, masks, anchors=anchors)
            groups.append(g); rows.append(dict(query=q, held=h, bits=masks, occurrences=g.occurrences))
        with TemporaryDirectory() as temporary:
            report, expected = old_result(Path(temporary), case, hashes, translations, identities, known, groups, rows)
        self.assertEqual(calls, list(range(49)))
        provider = ArrayProvider(values[[48, 0, 12]], (48, 0, 12))
        result = subject.score_chunk(groups, known, provider)
        self.assertEqual(result['scores'], report['scores'])
        self.assertEqual(set(result['contrasts']), set(expected))
        for key, array in expected.items():
            self.assertEqual(result['contrasts'][key].tobytes(), array.tobytes())
        self.assertEqual([sid for sid, _ in provider.calls], [0, 12, 48])
        for mode in ('fixed_screen', 'wrong_held_offset'):
            item = result['scores'][0]['modes'][mode]
            self.assertEqual(item['measured_samples'], 0)
            self.assertGreater(max(item['primary_target_validation']['validation_rmse']), 0)

    def test_unavailable_control_matches_v1_without_reading_its_censored_pixel(self):
        case, hashes, translations, identities, known, values, calls = fixture(censored=True)
        q, h, masks = [2, 0], [1, 0], [1 << 0, 1 << 12]
        g = group(0, translations, known, q, h, masks,
            anchors=np.array([[5, 2], [8, 2], [6, 12], [8, 12]], np.int64))
        self.assertFalse(g.available[0, 1])
        with TemporaryDirectory() as temporary:
            report, expected = old_result(Path(temporary), case, hashes, translations, identities, known,
                [g], [dict(query=q, held=h, bits=masks, occurrences=g.occurrences)])
        provider = ArrayProvider(values)
        result = subject.score_chunk([g], known, provider)
        self.assertEqual(result['scores'], report['scores'])
        for key in expected:
            self.assertEqual(result['contrasts'][key].tobytes(), expected[key].tobytes())
        self.assertEqual(result['scores'][0]['modes']['fixed_screen']['status'],
            'insufficient_certified_anchors_in_bounded_search')
        for sid, xy in provider.calls:
            if sid == 0:
                self.assertFalse(np.all(xy == [5, 2], axis=1).any())

    def test_read_only_memmap_matches_array_provider_exactly(self):
        _, _, t, _, known, values, _ = fixture()
        g = group(0, t, known, [1, 0], [0, 0], [3, 3])
        expected = subject.score_chunk([g], known, ArrayProvider(values))
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'null.npy'
            writable = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=values.shape)
            writable[:] = values; writable.flush()
            with self.assertRaisesRegex(ValueError, 'read-only'):
                subject.ReadOnlyMemmapNullProvider(writable, tuple(range(49)))
            del writable
            mapped = np.load(path, mmap_mode='r', allow_pickle=False)
            provider = subject.ReadOnlyMemmapNullProvider(mapped, tuple(range(49)))
            actual = subject.score_chunk([g], known, provider)
            self.assertEqual(actual['scores'], expected['scores'])
            for key in expected['contrasts']:
                self.assertEqual(actual['contrasts'][key].tobytes(), expected['contrasts'][key].tobytes())


class CertificationTests(unittest.TestCase):
    def setUp(self):
        _, _, self.t, _, self.known, self.values, _ = fixture()
        self.group = group(0, self.t, self.known, [1, 0], [0, 0], [3, 3])

    def test_exact_needed_union_deduplicates_overlapping_groups_and_modes(self):
        groups = [self.group, replace(self.group, group_id=1)]
        actual = dict(subject.iter_needed_null(groups, self.known,
            source_ids=tuple(range(49)), screen_shape=self.known.shape))
        expected = {}
        for g in groups:
            for mode, stencil in enumerate(g.stencils):
                for sid, delta in zip(stencil.source_ids, stencil.offsets):
                    expected.setdefault(int(sid), set()).update(map(tuple, g.anchors[g.available[:, mode]]+delta))
        self.assertEqual(set(actual), set(expected))
        for sid, xy in actual.items():
            self.assertEqual(set(map(tuple, xy)), expected[sid])
            flat = xy[:, 1]*self.known.shape[1]+xy[:, 0]
            self.assertTrue(np.all(flat[1:] > flat[:-1]))
            with self.assertRaises(ValueError):
                xy.setflags(write=True)

    def test_every_group_is_certified_before_first_provider_read(self):
        bad_anchors = self.group.anchors.copy(); bad_anchors[0] = [0, 2]
        invalid = replace(self.group, group_id=1, anchors=bad_anchors)
        provider = ArrayProvider(self.values)
        with self.assertRaisesRegex(ValueError, 'complete stencil footprint'):
            subject.score_chunk([self.group, invalid], self.known, provider)
        self.assertEqual(provider.calls, [])

    def test_missing_source_and_uncertified_null_are_not_zero_models(self):
        provider = ArrayProvider(self.values[:1])
        with self.assertRaisesRegex(ValueError, 'absent original source'):
            subject.score_chunk([self.group], self.known, provider)
        self.assertEqual(provider.calls, [])
        provider = ArrayProvider(self.values)
        known = self.known.copy(); known[2, 4] = 0
        with self.assertRaisesRegex(ValueError, 'uncertified'):
            subject.score_chunk([self.group], known, provider)
        self.assertEqual(provider.calls, [])

    def test_offscreen_huge_offset_cannot_wrap_to_certified_pixel(self):
        stencil = subject.MeanContrastStencil(np.array([0]),
            np.array([[np.iinfo(np.int64).max, 0]], np.int64), np.array([1.]))
        invalid = replace(self.group, stencils=(stencil, *self.group.stencils[1:]))
        provider = ArrayProvider(self.values)
        with self.assertRaisesRegex(ValueError, 'offscreen'):
            subject.score_chunk([invalid], self.known, provider)
        self.assertEqual(provider.calls, [])

    def test_whole_footprint_must_remain_in_its_frozen_band(self):
        invalid = replace(self.group, bands=((0, 2), (12, 16)))
        provider = ArrayProvider(self.values)
        with self.assertRaisesRegex(ValueError, 'crossed its frozen band'):
            subject.score_chunk([invalid], self.known, provider)
        self.assertEqual(provider.calls, [])

    def test_immutable_group_snapshots_and_private_certification(self):
        for array in (self.group.anchors, self.group.available):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        provider = ArrayProvider(self.values)
        original_read = provider.read
        known = self.known.copy()
        def read(sid, xy):
            known[:] = 0
            return original_read(sid, xy)
        provider.read = read
        result = subject.score_chunk([self.group], known, provider)
        self.assertEqual(len(result['scores']), 1)

    def test_500_group_bound_and_original_order_are_enforced_before_reads(self):
        provider = ArrayProvider(self.values)
        with self.assertRaisesRegex(ValueError, 'at most500'):
            subject.score_chunk([self.group]*501, self.known, provider)
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            subject.score_chunk([replace(self.group, group_id=2), self.group], self.known, provider)
        self.assertEqual(provider.calls, [])

    def test_paired_mean_row_limits_are_enforced_before_reads(self):
        provider = ArrayProvider(self.values)
        for ids in (np.zeros(3, np.int64), np.append(np.repeat(np.arange(64), 2), 0)):
            offsets = np.column_stack((np.arange(len(ids)), np.zeros(len(ids), np.int64)))
            stencil = subject.MeanContrastStencil(ids, offsets, np.ones(len(ids)))
            with self.subTest(rows=len(ids)), self.assertRaisesRegex(ValueError, 'two rows per source'):
                invalid = replace(self.group, stencils=(stencil, *self.group.stencils[1:]))
                subject.score_chunk([invalid], self.known, provider)
        self.assertEqual(provider.calls, [])

    def test_maximal_paired_mean_row_count_is_accepted(self):
        ids = np.repeat(np.arange(64), 2)
        offsets = np.column_stack((np.tile([0, 1], 64), np.zeros(128, np.int64)))
        stencil = subject.MeanContrastStencil(ids, offsets, np.ones(128))
        bounded = replace(self.group, stencils=(stencil, *self.group.stencils[1:]))
        self.assertEqual(len(bounded.stencils[0].source_ids), 128)

    def test_bad_provider_residuals_fail_closed(self):
        for kind in ('float32', 'nan', 'range', 'shape'):
            provider = ArrayProvider(self.values)
            original_read = provider.read
            def read(sid, xy, kind=kind):
                result = original_read(sid, xy).copy()
                if kind == 'float32':
                    return result.astype(np.float32)
                if kind == 'nan':
                    result[0, 0] = np.nan
                if kind == 'range':
                    result[0, 0] = 256
                return result[:, :2] if kind == 'shape' else result
            provider.read = read
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'original-null float64'):
                subject.score_chunk([self.group], self.known, provider)

    def test_empty_chunk_reads_no_source_values(self):
        provider = ArrayProvider(self.values)
        result = subject.score_chunk([], self.known, provider)
        self.assertEqual(result['scores'], [])
        self.assertEqual(result['contrasts'], {})
        self.assertEqual(provider.calls, [])


if __name__ == '__main__':
    unittest.main()
