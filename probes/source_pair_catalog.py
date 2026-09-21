"""Disk-backed exact counts for one case's streamed source-fold union keys."""
from pathlib import Path
import sqlite3

import numpy as np


MAX_TOTAL = (1 << 63) - 1


class SourcePairCatalog:
    """Accumulate sorted-unique uint64 fold keys with positive int64 counts.

    The database path must be fresh and its parent must exist. Each ``add`` is
    atomic, including overflow checks; keys may recur in later additions.
    Only counters and the bounded SQLite page cache are retained in memory.
    Keys are eight-byte big-endian BLOBs, preserving the full unsigned range
    and numeric ordering without SQLite's signed-integer conversion.

    One owner must create, modify and close this database. External writers
    are not supported. Iteration is lazy and ordered; additions are refused
    while an iterator is active. Closing invalidates unfinished iterators and
    leaves the database available for its caller's final hash or inspection.
    """

    def __init__(self, path):
        self.path = Path(path).absolute()
        self._connection = None
        self._count, self._total, self._iterators = 0, 0, 0
        with self.path.open('xb'):
            pass
        try:
            connection = sqlite3.connect(self.path, isolation_level=None)
            self._connection = connection
            connection.execute('PRAGMA temp_store=FILE')
            connection.execute('PRAGMA cache_size=-16384')
            connection.execute('PRAGMA mmap_size=0')
            connection.execute('''CREATE TABLE fold_counts (
                key BLOB PRIMARY KEY CHECK(typeof(key) = 'blob' AND length(key) = 8),
                count INTEGER NOT NULL CHECK(typeof(count) = 'integer' AND count > 0)
            ) WITHOUT ROWID''')
        except BaseException:
            self.close()
            raise

    def _open(self):
        if self._connection is None:
            raise ValueError('source-pair catalog is closed')
        return self._connection

    @property
    def count(self):
        """Number of distinct fold keys after committed additions."""
        self._open()
        return self._count

    @property
    def total(self):
        """Sum of all committed occurrence counts, bounded by signed int64."""
        self._open()
        return self._total

    @property
    def closed(self):
        """Whether the owning SQLite connection has been closed."""
        return self._connection is None

    def add(self, keys, counts):
        """Atomically merge one sorted-unique uint64/int64 array pair.

        Empty arrays are a no-op. Malformed input, overflow, or a database
        failure leaves previous rows and counters unchanged. Caller arrays
        are not modified and must remain unchanged during the call.
        """
        connection = self._open()
        if self._iterators:
            raise ValueError('cannot add while a catalog iterator is active')
        if (not isinstance(keys, np.ndarray) or keys.dtype != np.uint64 or keys.ndim != 1
                or not isinstance(counts, np.ndarray) or counts.dtype != np.int64
                or counts.shape != keys.shape or np.any(counts <= 0)
                or np.any(keys[1:] <= keys[:-1])):
            raise ValueError('sorted unique uint64 keys and matching positive int64 counts required')
        added = sum(int(value) for value in counts)
        if added > MAX_TOTAL - self._total:
            raise OverflowError('catalog occurrence total exceeds signed int64')
        if not len(keys):
            return
        new_count = self._count
        connection.execute('BEGIN IMMEDIATE')
        try:
            for key, count in zip(keys, counts, strict=True):
                amount = int(count)
                value = connection.execute('''INSERT INTO fold_counts(key, count) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET count = count + excluded.count
                    RETURNING count''', (int(key).to_bytes(8, 'big'), amount)).fetchone()[0]
                # Existing counts are positive, so equality identifies a new key.
                new_count += int(value == amount)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
        self._count, self._total = new_count, self._total + added

    def iter_sorted(self):
        """Stream Python ``(unsigned_key, count)`` pairs in ascending key order.

        Exhaust or close the returned iterator before adding another batch.
        No list of all keys or rows is constructed.
        """
        self._open()
        return self._rows()

    def _rows(self):
        connection = self._open()
        cursor = connection.execute('SELECT key, count FROM fold_counts ORDER BY key')
        self._iterators += 1
        try:
            while True:
                self._open()
                row = cursor.fetchone()
                if row is None:
                    break
                yield int.from_bytes(row[0], 'big'), row[1]
        finally:
            self._iterators -= 1
            if not self.closed:
                cursor.close()

    def close(self):
        """Close the database once; repeated closes are harmless."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_exception):
        self.close()
