from pathlib import Path
import tempfile
import unittest

from result_paths import RESULT_ROOT, result_directory, validate_result_directory


class ResultPathTests(unittest.TestCase):
    def test_historical_root_inputs_default_to_aligned_output(self):
        self.assertEqual(result_directory(RESULT_ROOT), RESULT_ROOT/'aligned')

    def test_explicit_parent_refused(self):
        with self.assertRaises(ValueError):
            result_directory(RESULT_ROOT, RESULT_ROOT)

    def test_only_three_purpose_folders_allowed(self):
        for name in ('original', 'aligned', 'diagnostics'):
            self.assertEqual(validate_result_directory(RESULT_ROOT/name), RESULT_ROOT/name)
        for name in ('run-2', '.trial', 'aligned/run', 'diagnostics/version'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_result_directory(RESULT_ROOT/name)

    def test_isolated_test_destinations_are_not_created_or_redirected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'uncreated'
            self.assertEqual(result_directory(root), root)
            self.assertFalse(root.exists())


if __name__ == '__main__':
    unittest.main()
