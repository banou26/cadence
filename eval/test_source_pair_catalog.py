"""Exact unsigned fold counts, atomic failures, and bounded streaming behavior."""
from contextlib import closing
from itertools import islice
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from probes.source_pair_catalog import MAX_TOTAL, SourcePairCatalog


def arrays(keys, counts):
    return np.asarray(keys, np.uint64), np.asarray(counts, np.int64)


class SourcePairCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)/'folds.sqlite3'
        self.catalog = SourcePairCatalog(self.path)
        self.addCleanup(self.catalog.close)

    def test_empty_catalog_and_empty_addition(self):
        self.assertEqual(self.catalog.count, 0)
        self.assertEqual(self.catalog.total, 0)
        self.assertEqual(list(self.catalog.iter_sorted()), [])
        self.catalog.add(*arrays([], []))
        self.assertEqual((self.catalog.count, self.catalog.total), (0, 0))

    def test_bit63_unsigned_max_and_duplicate_keys_across_pairs(self):
        self.catalog.add(*arrays([0, 1 << 63, (1 << 64)-1], [2, 3, 4]))
        self.catalog.add(*arrays([1 << 63, (1 << 64)-1], [7, 1]))
        self.assertEqual(list(self.catalog.iter_sorted()), [(0, 2), (1 << 63, 10), ((1 << 64)-1, 5)])
        self.assertEqual((self.catalog.count, self.catalog.total), (3, 17))
        rows = self.catalog._connection.execute('SELECT hex(key), typeof(key) FROM fold_counts ORDER BY key')
        self.assertEqual(list(rows), [('0000000000000000', 'blob'),
            ('8000000000000000', 'blob'), ('FFFFFFFFFFFFFFFF', 'blob')])

    def test_sorted_stream_does_not_follow_insertion_order(self):
        self.catalog.add(*arrays([10, 30], [1, 2]))
        self.catalog.add(*arrays([0, 20], [3, 4]))
        self.assertEqual(list(self.catalog.iter_sorted()), [(0, 3), (10, 1), (20, 4), (30, 2)])

    def test_malformed_batches_leave_existing_rows_unchanged(self):
        self.catalog.add(*arrays([4], [9]))
        bad = [arrays([1, 1], [2, 3]), arrays([2, 1], [2, 3]),
            arrays([1], [0]), arrays([1], [-1]), arrays([1, 2], [3]),
            (np.array([1], np.int64), np.array([1], np.int64)),
            (np.array([1], np.uint64), np.array([1], np.uint64)),
            (np.array([1.], np.float64), np.array([1], np.int64)),
            (np.array([True]), np.array([1], np.int64)),
            (np.array([[1]], np.uint64), np.array([[1]], np.int64)),
            (np.array([1], np.uint64), np.array([[1]], np.int64)),
            ([1], np.array([1], np.int64)), (None, None)]
        for keys, counts in bad:
            with self.subTest(keys=keys, counts=counts), self.assertRaises(ValueError):
                self.catalog.add(keys, counts)
            self.assertEqual(list(self.catalog.iter_sorted()), [(4, 9)])
            self.assertEqual((self.catalog.count, self.catalog.total), (1, 9))

    def test_cross_row_total_overflow_does_not_wrap_or_partially_insert(self):
        with self.assertRaises(OverflowError):
            self.catalog.add(*arrays([1, 2], [MAX_TOTAL, 1]))
        self.assertEqual(list(self.catalog.iter_sorted()), [])
        self.assertEqual((self.catalog.count, self.catalog.total), (0, 0))
        self.catalog.add(*arrays([1], [MAX_TOTAL]))
        for key in (1, 2):
            with self.subTest(key=key), self.assertRaises(OverflowError):
                self.catalog.add(*arrays([key], [1]))
        self.assertEqual(list(self.catalog.iter_sorted()), [(1, MAX_TOTAL)])
        self.assertEqual((self.catalog.count, self.catalog.total), (1, MAX_TOTAL))

    def test_accumulation_exactly_at_int64_limit(self):
        self.catalog.add(*arrays([1], [MAX_TOTAL-2]))
        self.catalog.add(*arrays([1, 2], [1, 1]))
        self.assertEqual(list(self.catalog.iter_sorted()), [(1, MAX_TOTAL-1), (2, 1)])
        self.assertEqual(self.catalog.total, MAX_TOTAL)

    def test_database_failure_rolls_back_all_rows_and_counters(self):
        self.catalog.add(*arrays([0], [9]))
        self.catalog._connection.execute('''CREATE TRIGGER fail_second BEFORE INSERT ON fold_counts
            WHEN NEW.key = X'0000000000000002'
            BEGIN SELECT RAISE(ABORT, 'injected test failure'); END''')
        with self.assertRaises(sqlite3.IntegrityError):
            self.catalog.add(*arrays([0, 1, 2], [1, 5, 6]))
        self.assertEqual(list(self.catalog.iter_sorted()), [(0, 9)])
        self.assertEqual((self.catalog.count, self.catalog.total), (1, 9))
        self.assertFalse(self.catalog._connection.in_transaction)

    def test_fresh_path_required_without_replacing_any_existing_file(self):
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            SourcePairCatalog(self.path)
        self.assertEqual(self.path.read_bytes(), before)
        existing = self.path.parent/'existing'
        existing.write_bytes(b'unchanged')
        with self.assertRaises(FileExistsError):
            SourcePairCatalog(existing)
        self.assertEqual(existing.read_bytes(), b'unchanged')
        broken = self.path.parent/'broken-link'
        target = self.path.parent/'not-created'
        broken.symlink_to(target)
        with self.assertRaises(FileExistsError):
            SourcePairCatalog(broken)
        self.assertFalse(target.exists())

    def test_disk_backing_and_cache_configuration(self):
        self.assertEqual(self.catalog._connection.execute('PRAGMA temp_store').fetchone()[0], 1)
        self.assertEqual(self.catalog._connection.execute('PRAGMA cache_size').fetchone()[0], -16384)
        self.assertEqual(self.catalog._connection.execute('PRAGMA mmap_size').fetchone()[0], 0)
        self.catalog.add(*arrays([1 << 63], [7]))
        self.catalog.close()
        with closing(sqlite3.connect(self.path)) as reader:
            row = reader.execute('SELECT key, count FROM fold_counts').fetchone()
        self.assertEqual((int.from_bytes(row[0], 'big'), row[1]), (1 << 63, 7))

    def test_lazy_stream_refuses_additions_until_exhausted_or_closed(self):
        self.catalog.add(np.arange(4096, dtype=np.uint64), np.ones(4096, np.int64))
        rows = self.catalog.iter_sorted()
        self.assertIs(iter(rows), rows)
        self.assertEqual(list(islice(rows, 3)), [(0, 1), (1, 1), (2, 1)])
        with self.assertRaises(ValueError):
            self.catalog.add(*arrays([4096], [1]))
        rows.close()
        self.catalog.add(*arrays([4096], [1]))
        self.assertEqual(sum(count for _, count in self.catalog.iter_sorted()), 4097)
        self.catalog.add(*arrays([4096], [2]))
        self.assertEqual((self.catalog.count, self.catalog.total), (4097, 4099))

    def test_closed_catalog_and_unfinished_iterators_are_refused(self):
        self.catalog.add(*arrays([1, 2], [3, 4]))
        active, not_started = self.catalog.iter_sorted(), self.catalog.iter_sorted()
        self.assertEqual(next(active), (1, 3))
        self.catalog.close()
        self.catalog.close()
        self.assertTrue(self.catalog.closed)
        for operation in (lambda: self.catalog.count, lambda: self.catalog.total,
                lambda: self.catalog.add(*arrays([1], [1])), self.catalog.iter_sorted,
                lambda: next(active), lambda: next(not_started), self.catalog.__enter__):
            with self.assertRaises(ValueError):
                operation()

    def test_context_manager_closes_on_failure_without_modifying_inputs(self):
        keys, counts = arrays([2, 4], [5, 7])
        keys.flags.writeable = counts.flags.writeable = False
        before = keys.tobytes(), counts.tobytes()
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with self.catalog as value:
                self.assertIs(value, self.catalog)
                value.add(keys, counts)
                raise RuntimeError('intentional')
        self.assertTrue(self.catalog.closed)
        self.assertEqual((keys.tobytes(), counts.tobytes()), before)


if __name__ == '__main__':
    unittest.main()
