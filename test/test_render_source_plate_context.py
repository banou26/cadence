import json
from pathlib import Path
import tempfile
import unittest

from render_source_plate_context import authenticated_candidate
from support_diagnostic import digest


class PlateContextReviewTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'layers.json'
        source.write_text('{}')
        plate = root / 'source-edge-context-plate.png'
        plate.write_bytes(b'plate-binding-only')
        bindings = {str(source): digest(source)}
        report = dict(status='unpromoted_source_observed_plate_context_hypothesis',
            input_bindings=bindings, output_bindings={str(plate): digest(plate)})
        (root / 'source-edge-context-plate-report.json').write_text(json.dumps(report))
        return source, plate, bindings, report

    def test_actual_candidate_and_original_bindings_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, plate, bindings, _ = self.fixture(root)
            actual, _, found = authenticated_candidate(root, bindings)
            self.assertEqual(actual, plate)
            self.assertEqual(found[str(source)], digest(source))
            self.assertEqual(found[str(plate)], digest(plate))
            plate.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'candidate plate binding'):
                authenticated_candidate(root, bindings)

    def test_other_current_manifest_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, _, bindings, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'extraction differs'):
                authenticated_candidate(root, {**bindings, str(source): 'different'})


if __name__ == '__main__':
    unittest.main()
