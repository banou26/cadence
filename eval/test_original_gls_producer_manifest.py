"""Real producer-file preflight, outside the frozen numerical experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from probes import run_bucket_regression as snapshots
from probes.run_original_gls_ablation import NEW_PRODUCERS, ROOT


class OriginalGLSProducerManifestTests(unittest.TestCase):
    def test_actual_declared_files_exist_and_freeze(self):
        self.assertEqual(sorted(name for name in NEW_PRODUCERS if not (ROOT/name).is_file()), [])
        with TemporaryDirectory() as directory:
            output = Path(directory)
            frozen = snapshots.freeze_producers(output, NEW_PRODUCERS)
            self.assertEqual(set(frozen), set(NEW_PRODUCERS))
            snapshots.verify_producers(output, frozen)

    def test_missing_declared_file_is_not_silently_omitted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(snapshots, 'ROOT', root):
                with self.assertRaises(FileNotFoundError):
                    snapshots.freeze_producers(root/'trial', {'absent-protocol.md'})


if __name__ == '__main__':
    unittest.main()
