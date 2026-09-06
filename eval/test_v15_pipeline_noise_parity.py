import tempfile
from pathlib import Path
import unittest
import zipfile

import numpy as np

from probes.audit_v15_pipeline_noise_parity import entry_hashes


class NoiseParityTests(unittest.TestCase):
    def test_compression_is_ignored_but_array_bytes_are_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary)/'first.npz', Path(temporary)/'second.npz'
            np.savez(first, values=np.array([0., 1.], np.float32))
            np.savez_compressed(second, values=np.array([0., 1.], np.float32))
            self.assertEqual(entry_hashes(first), entry_hashes(second))
            np.savez_compressed(second, values=np.array([-0., 1.], np.float32))
            self.assertNotEqual(entry_hashes(first), entry_hashes(second))
            np.savez_compressed(second, values=np.array([0., 1.], np.float64))
            self.assertNotEqual(entry_hashes(first), entry_hashes(second))

    def test_nonarray_entry_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'bad.npz'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('extra.txt', 'not an array')
            with self.assertRaises(ValueError):
                entry_hashes(path)


if __name__ == '__main__':
    unittest.main()
