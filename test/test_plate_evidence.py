"""Controls for the opt-in raw-verdict evidence export, not new segmentation rules."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.resolve()))
try:
    import extract
finally:
    sys.path.pop(0)


class PlateEvidenceTests(unittest.TestCase):
    def test_uncomputed_columns_are_unknown_not_zero_reveals(self):
        with TemporaryDirectory() as folder:
            contested = np.array([[False, True, True, False]], bool)
            filled = np.array([[0, 0, 12, 0]], np.int32)
            recovered = filled >= 10
            spots = np.array([[0.123456, 7.891234]], np.float64)
            originals = [value.copy() for value in (contested, filled, recovered, spots)]
            extract.write_plate_evidence(Path(folder), contested, filled, recovered, spots, (1, 3))
            with np.load(Path(folder) / 'plate-evidence.npz') as saved:
                np.testing.assert_array_equal(saved['clear_seen'], [[-1, 0, 12, -1]])
                np.testing.assert_array_equal(saved['contested'], contested)
                np.testing.assert_array_equal(saved['recovered'], recovered)
                np.testing.assert_array_equal(saved['spots'], spots)
            for original, current in zip(originals, (contested, filled, recovered, spots)):
                np.testing.assert_array_equal(current, original)

    def test_no_relearn_is_not_zero_reveals(self):
        with TemporaryDirectory() as folder:
            shape = (3, 4)
            extract.write_plate_evidence(Path(folder), np.ones(shape, bool), None,
                                         np.zeros(shape, bool), np.zeros((1, 2)), (0, 4))
            with np.load(Path(folder) / 'plate-evidence.npz') as saved:
                np.testing.assert_array_equal(saved['clear_seen'], np.full(shape, -1))

    def test_explicit_existing_output_is_accepted_before_source_read(self):
        with TemporaryDirectory() as folder:
            marker = Path(folder)/'experiment.txt'
            marker.write_text('keep')
            with patch.object(sys, 'argv', ['extract.py', 'missing-shot', '--out', folder]), \
                    patch.object(extract, 'read_shot', side_effect=RuntimeError('source read reached')) as read:
                with self.assertRaisesRegex(RuntimeError, 'source read reached'):
                    extract.main()
                read.assert_called_once_with(Path('missing-shot'))
                self.assertEqual(marker.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
