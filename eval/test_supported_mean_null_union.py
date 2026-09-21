"""Exact tiny footprint-union controls, not all12/native replay evidence."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_supported_mean_geometry import fixture
from probes import freeze_supported_mean_case as recipe
from probes import supported_mean_null_union as union
from probes.chunked_context_scoring import iter_needed_null, FrozenContrastGroup
from probes.context_mean_contrast import MeanContrastStencil
from probes.supported_mean_geometry import SupportedMeanGeometry


def tiny_case(directory, *, with_groups=True):
    """A complete frame ledger with explicitly synthetic geometry provenance."""
    directory.mkdir()
    translations, identities, known, contract, key = fixture()
    source = SupportedMeanGeometry(contract['case_id'], translations, identities, known)
    spec = dict(source_hashes={str(i): '0'*64 for i in range(49)},
        source_roster={str(i): str(identities[i]) for i in range(49)})
    source_item = recipe._save_source(directory, source, spec,
        {'testing_provenance': 'geometry only; no native census acceptance'})
    keys = np.stack((key, np.array([0, 0, 1, 1], np.uint64)))
    chunk = recipe._save_chunk(directory, 0, 0, keys, np.array([19, 29], np.int64),
        contract, source_item, recipe.selector_binding(), source) if with_groups else None
    frames = []
    for index in range(121):
        active = with_groups and index == contract['output_index']
        frame_contract = dict(contract, output_index=index)
        frames.append(dict(output_index=index, contract=frame_contract,
            counts=dict(groups=2 if active else 0, candidate_occurrences=48 if active else 0),
            chunks=[chunk] if active else []))
    counts = dict(groups=2 if with_groups else 0, candidate_occurrences=48 if with_groups else 0,
        frames=121, chunks=int(with_groups))
    report = dict(status=recipe.STATUS, key=source.case_id, counts=counts,
        source_geometry=source_item, frames=frames, anchors_materialized=False,
        selector_binding=recipe.selector_binding(), testing_provenance='geometry-only ledger')
    path = directory/'report.json'
    union.atomic_json(path, report)
    return dict(key=source.case_id, path=str(path), sha256=union.sha(path), counts=counts), source


class SupportedMeanNullUnionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        t, ids, bits, self.contract, self.key = fixture()
        self.source = SupportedMeanGeometry(self.contract['case_id'], t, ids, bits)

    def compare_union(self, groups, source=None):
        source = source or self.source
        actual, expected = np.zeros_like(source.known_bits), np.zeros_like(source.known_bits)
        union.accumulate_null_bits(actual, groups, source)
        for sid, xy in iter_needed_null(groups, source.known_bits,
                source_ids=tuple(range(49)), screen_shape=source.known_bits.shape):
            expected[xy[:, 1], xy[:, 0]] |= np.uint64(1 << sid)
        np.testing.assert_array_equal(actual, expected)
        return actual

    def test_direct_accumulator_matches_existing_selector_with_collisions_and_high_bit(self):
        anchors = np.array([[10, 10], [11, 10], [110, 10], [111, 10]], np.int64)
        stencil = MeanContrastStencil(np.array([0, 48], np.int64),
            np.zeros((2, 2), np.int64), np.array([1., -1.]))
        empty = MeanContrastStencil(np.empty(0, np.int64), np.empty((0, 2), np.int64), np.empty(0))
        available = np.ones((4, 3), bool)
        available[[0, 3], 2] = False
        group = FrozenContrastGroup(0, 47, anchors, 2, (stencil, empty, stencil),
            available, 0, ((0, 90), (100, 200)))
        bits = self.compare_union((group,))
        self.assertEqual(int(bits[10, 10]), (1 << 48) | 1)
        self.assertEqual(int(np.count_nonzero(bits)), 4)

    def test_multiple_chunks_do_not_drop_overlapping_source_bits(self):
        record = self.source.freeze_group(self.contract, self.key, 19, group_id=0)
        group = record[0]
        twice = replace(group, group_id=1, occurrences=31)
        bits = self.compare_union((group, twice))
        once = np.zeros_like(bits)
        union.accumulate_null_bits(once, (group,), self.source)
        union.accumulate_null_bits(once, (twice,), self.source)
        np.testing.assert_array_equal(once, bits)
        self.assertGreater(np.count_nonzero(bits), 0)

    def test_cancelled_and_no_anchor_groups_retain_mass_without_requests(self):
        cancelled = self.source.freeze_group(self.contract, np.array([0, 0, 1, 1], np.uint64),
            29, group_id=0)
        record = self.source.freeze_group(self.contract, self.key, 19, group_id=1)
        absent = replace(record[0], anchors=np.empty((0, 2), np.int64), training=0,
            available=np.empty((0, 3), bool))
        records = (cancelled, (absent, record[1], record[2]))
        self.assertFalse(self.compare_union(tuple(r[0] for r in records)).any())
        counts = union._statistics(records)
        self.assertEqual(counts['candidate_occurrences'], 48)
        self.assertEqual(counts['cancelled_primary_occurrences'], 29)
        self.assertEqual(counts['no_primary_anchor_occurrences'], 19)

    def test_invalid_footprint_refused_before_bitset_mutation(self):
        record = self.source.freeze_group(self.contract, self.key, 19, group_id=0)
        group = replace(record[0], anchors=np.full_like(record[0].anchors, -1))
        bits = np.zeros_like(self.source.known_bits)
        with self.assertRaises(ValueError):
            union.accumulate_null_bits(bits, (group,), self.source)
        self.assertFalse(bits.any())

    def test_materialization_hash_covers_values_order_and_metadata(self):
        first = self.source.freeze_group(self.contract, self.key, 19, group_id=0)
        second = self.source.freeze_group(self.contract, self.key, 23, group_id=1)
        original = union.materialization_sha((first, second))
        self.assertEqual(original, union.materialization_sha((first, second)))
        self.assertNotEqual(original, union.materialization_sha((second, first)))
        changed = (replace(first[0], occurrences=20), first[1], first[2])
        self.assertNotEqual(original, union.materialization_sha((changed, second)))
        changed_search = dict(first[1], new_field=True)
        self.assertNotEqual(original, union.materialization_sha(((first[0], changed_search, first[2]), second)))
        changed_mask = first[0].available.copy()
        changed_mask[0, 1] = not changed_mask[0, 1]
        changed = replace(first[0], available=changed_mask)
        self.assertNotEqual(original, union.materialization_sha(((changed, first[1], first[2]), second)))

    def test_all121_case_roundtrip_retains_empty_sources_and_complete_population(self):
        case, source = tiny_case(self.root/'recipes')
        with patch.object(union, 'print', create=True):
            item = union.collect_case_union(case, self.root/'union')
        report = union.read(item['path'])
        self.assertEqual(report['counts']['groups'], 2)
        self.assertEqual(report['counts']['candidate_occurrences'], 48)
        self.assertEqual(report['counts']['cancelled_primary_occurrences'], 29)
        self.assertEqual(len(report['frames']), 121)
        coordinates = list(union.iter_coordinates(item))
        self.assertEqual([sid for sid, _ in coordinates], list(range(49)))
        self.assertTrue(any(len(xy) == 0 for _, xy in coordinates))
        actual = np.zeros_like(source.known_bits)
        for sid, xy in coordinates:
            self.assertFalse(xy.flags.writeable)
            self.assertEqual(xy.dtype, np.int64)
            flat = xy[:, 1]*source.known_bits.shape[1]+xy[:, 0]
            self.assertTrue(np.all(np.diff(flat) > 0))
            actual[xy[:, 1], xy[:, 0]] |= np.uint64(1 << sid)
        groups = []
        for frame in union.read(case['path'])['frames']:
            for chunk in frame['chunks']:
                records = recipe.materialize_chunk(chunk, source)
                groups.extend(r[0] for r in records)
                saved = report['frames'][frame['output_index']]['chunks'][0]
                self.assertEqual(saved['materialization_sha256'], union.materialization_sha(records))
        np.testing.assert_array_equal(actual, self.compare_union(groups, source))
        self.assertFalse(report['original_replay_performed'])
        self.assertFalse(report['scoring_performed'])

    def test_complete_disabled_case_keeps49_empty_original_requests(self):
        case, _ = tiny_case(self.root/'recipes', with_groups=False)
        with patch.object(union, 'print', create=True):
            item = union.collect_case_union(case, self.root/'union')
        self.assertEqual(item['counts']['groups'], 0)
        rows = list(union.iter_coordinates(item))
        self.assertEqual(len(rows), 49)
        self.assertTrue(all(xy.shape == (0, 2) for _, xy in rows))

    def test_missing_frame_refused_before_output(self):
        case, _ = tiny_case(self.root/'recipes')
        report = union.read(case['path'])
        report['frames'].pop()
        union.atomic_json(Path(case['path']), report)
        case['sha256'] = union.sha(case['path'])
        with self.assertRaises(ValueError):
            union.collect_case_union(case, self.root/'union')
        self.assertFalse((self.root/'union').exists())

    def test_missing_group_keeps_output_incomplete(self):
        case, _ = tiny_case(self.root/'recipes')
        report = union.read(case['path'])
        next(frame for frame in report['frames'] if frame['chunks'])['chunks'].clear()
        union.atomic_json(Path(case['path']), report)
        case['sha256'] = union.sha(case['path'])
        with patch.object(union, 'print', create=True), self.assertRaises(ValueError):
            union.collect_case_union(case, self.root/'union')
        self.assertFalse((self.root/'union'/'report.json').exists())

    def test_archive_and_late_receipt_mutations_refused(self):
        case, _ = tiny_case(self.root/'recipes')
        with patch.object(union, 'print', create=True):
            item = union.collect_case_union(case, self.root/'union')
        changed = deepcopy(item)
        iterator = union.iter_coordinates(changed)
        next(iterator)
        changed['counts']['groups'] += 1
        with self.assertRaisesRegex(ValueError, 'caller null request receipt changed'):
            list(iterator)
        with Path(item['arrays_path']).open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            list(union.iter_coordinates(item))

    def test_archive_changed_during_final_input_check_cannot_publish(self):
        case, _ = tiny_case(self.root/'recipes')
        output = self.root/'union'
        archive = output/'needed.npz'
        original_verify = union.verify_files
        changed = False

        def verify(bindings):
            nonlocal changed
            if archive.exists() and not changed and case['path'] in bindings:
                with archive.open('ab') as stream:
                    stream.write(b'late-output-change')
                changed = True
            return original_verify(bindings)

        with patch.object(union, 'print', create=True), \
                patch.object(union, 'verify_files', side_effect=verify), \
                self.assertRaises(ValueError):
            union.collect_case_union(case, output)
        self.assertTrue(changed)
        self.assertFalse((output/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
