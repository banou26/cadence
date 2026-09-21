import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from refine_layer_states import export_named, fitted_states, run, validate_name
from state_geometry import GeometryResult


class NamedStateExportTests(unittest.TestCase):
    def test_bad_prefixes_refused(self):
        for name in ('../escape', 'one/two', '', '.hidden', 'A', 'x'*41):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_name(name)

    def test_flat_repeatable_export_preserves_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source.png'
            cv2.imwrite(str(source), np.ones((8, 8, 4), np.uint16)*65535)
            untouched = root/'experiment.txt'
            untouched.write_text('keep')
            scene = dict(shot='test', frames=1, size=[8, 8], plate=dict(at=[[0, 0]]))
            state = np.full((2, 2, 3), 120*257, np.uint16)
            mask = np.array([[True, False], [True, True]])
            layers = [([(state, mask)], [dict(frame=0, state=0, x=1, y=2, error=0.)])]
            for _ in range(2):
                manifest, bindings = export_named(root, 'foreground', scene, source, layers)
                self.assertEqual(manifest['layers'][0]['files'], ['foreground-layer-1-state-000.png'])
                self.assertTrue(all(Path(path).is_file() for path in bindings))
                self.assertFalse(any(path.is_dir() for path in root.iterdir()))
                self.assertEqual(untouched.read_text(), 'keep')
                self.assertEqual(json.loads((root/'foreground-layers.json').read_text()), manifest)
            saved = cv2.imread(str(root/'foreground-layer-1-state-000.png'), -1)
            np.testing.assert_array_equal(saved[..., :3], state)
            np.testing.assert_array_equal(saved[..., 3], mask.astype(np.uint16)*65535)

    def test_export_refuses_new_directory_and_source_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = dict(shot='test', frames=1, size=[8, 8], plate=dict(at=[[0, 0]]))
            source = root/'foreground-plate.png'
            source.write_bytes(b'untouched')
            for output in (root/'new-directory', root):
                with self.assertRaises(ValueError):
                    export_named(output, 'foreground', scene, source, [])
            self.assertEqual(source.read_bytes(), b'untouched')
            self.assertFalse((root/'new-directory').exists())

    def test_export_refuses_plate_collision_with_any_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = dict(shot='test', frames=1, size=[8, 8], plate=dict(at=[[0, 0]]))
            state = np.zeros((2, 2, 3), np.uint16)
            layers = [([(state, np.ones((2, 2), bool))], [])]
            for filename in ('foreground-layer-1-state-000.png', 'foreground-layers.json'):
                source = root/filename
                source.write_bytes(b'untouched')
                with self.assertRaisesRegex(ValueError, 'overwrite its input'):
                    export_named(root, 'foreground', scene, source, layers)
                self.assertEqual(source.read_bytes(), b'untouched')
                self.assertFalse((root/'foreground-plate.png').exists())


class StateRefinementSafetyTests(unittest.TestCase):
    def test_preservation_mode_aborts_instead_of_refitting_split_runs(self):
        refused = GeometryResult(refusals=[dict(run=[0, 1], attempts=[dict(reason='identity')])])
        with patch('fixed_state_geometry.states_in_fixed_coordinates', return_value=refused) as fit:
            with self.assertRaisesRegex(ValueError, 'cannot preserve original run'):
                fitted_states(None, [], [[0, 1]], None, fixed=True, retain_prior_alpha=True)
            self.assertEqual(fit.call_count, 1)

    def test_legacy_control_still_bisects_refused_runs(self):
        refused = GeometryResult(refusals=[dict(run=[0, 1])])
        with patch('fixed_state_geometry.states_in_fixed_coordinates',
                   side_effect=[refused, GeometryResult(), GeometryResult()]) as fit:
            _, _, report = fitted_states(None, [], [[0, 1]], None, fixed=True)
        self.assertEqual(fit.call_count, 3)
        self.assertEqual(report['refused_runs_bisected'], 1)

    def test_invalid_option_combinations_fail_before_reading_inputs(self):
        for options in (dict(geometry=True, fixed=True), dict(retain_prior_alpha=True),
                        dict(fixed=True, validate_added_components=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                run('.', '.', '.', '.', 'test', **options)


if __name__ == '__main__':
    unittest.main()
