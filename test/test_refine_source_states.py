import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from compare_layers import digest
from refine_source_states import audit_frame, run, shifted_placements
from source_silhouette import Silhouette


class RefineSourceStateTests(unittest.TestCase):
    def test_shift_preserves_physical_translation_and_unrelated_placements(self):
        old = [dict(frame=0, state=0, x=10, y=20), dict(frame=1, state=1, x=15, y=24)]
        new = shifted_placements(old, (5, 6), (2, 3), 0)
        self.assertEqual(new, [dict(frame=0, state=0, x=7, y=17)])
        self.assertEqual(old[0]['x'], 10)

    def test_audit_separates_inherited_added_removed_and_clipping(self):
        original = np.zeros((4, 4, 3), np.uint16)
        rgb = np.full((3, 3, 3), 40 * 257, np.uint16)
        old = np.zeros((3, 3), bool); old[0, 0] = old[1, 1] = True
        new = np.zeros((3, 3), bool); new[1, 1] = new[2, 2] = True
        audit = audit_frame(original, rgb, old, new, (-1, -1))
        self.assertEqual(audit['removed']['pixels'], 1)
        self.assertEqual(audit['removed']['visible'], 0)
        self.assertEqual(audit['inherited']['over30'], 1)
        self.assertEqual(audit['added']['over30'], 1)

    def fixture(self, root):
        output, shot, input_root = root / 'aligned', root / 'shot', root / 'inputs'
        output.mkdir(); shot.mkdir(); input_root.mkdir()
        rng = np.random.default_rng(33)
        frames = [rng.integers(0, 65535, (16, 20, 3), dtype=np.uint16)]
        frames.append(frames[0].copy())
        for i, frame in enumerate(frames):
            cv2.imwrite(str(shot / f'f{i:05d}.png'), frame)
        state = np.dstack((frames[0][4:10, 5:11], np.full((6, 6), 65535, np.uint16)))
        state[2, 2, 3] = 0
        cv2.imwrite(str(input_root / 'guarded-state.png'), state)
        cv2.imwrite(str(input_root / 'guarded-plate.png'), np.zeros((16, 20, 4), np.uint16))
        scene = dict(shot='shot', frames=2, size=[20, 16],
            plate=dict(file='guarded-plate.png', at=[[0., 0.], [0., 0.]]), layers=[dict(layer=1, states=1,
                files=['guarded-state.png'], placements=[dict(frame=i, state=0, x=5, y=4, error=0.) for i in range(2)])])
        manifest = input_root / 'guarded-layers.json'
        manifest.write_text(json.dumps(scene))
        receipt = dict(status='complete_source_state_refinement',
            layers=[dict(layer=1, geometry=dict(runs=[dict(home=0, source_origin=[5, 4], run=[0, 1])]))],
            input_bindings={str(p): digest(p) for p in shot.glob('*.png')},
            output_bindings={str(p): digest(p) for p in (manifest, input_root / 'guarded-state.png', input_root / 'guarded-plate.png')})
        (input_root / 'guarded-report.json').write_text(json.dumps(receipt))
        return output, shot, input_root

    def fake_refine(self, original, alpha, origin, **kwargs):
        x, y = origin
        current = np.pad(alpha, 1)
        fresh = current.copy(); fresh[3, 3] = True
        rgb = original[y - 1:y + alpha.shape[0] + 1, x - 1:x + alpha.shape[1] + 1].copy()
        report = dict(source_origin=list(origin), crop_origin=[x - 1, y - 1],
            added_pixels=1, removed_pixels=0, seconds=0., hard_foreground_pixels=20,
            hard_background_pixels=28)
        return Silhouette(rgb, current, fresh, np.zeros(current.shape, np.uint8), (x - 1, y - 1), report)

    def test_streaming_export_freezes_source_rgb_home_motion_and_plate(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, shot, input_root = self.fixture(Path(temporary))
            unrelated = output / 'keep.txt'; unrelated.write_text('keep')
            with patch('refine_source_states.refine', side_effect=self.fake_refine):
                report = run(shot, output, input_root=input_root)
            self.assertTrue(report['plate_byte_identical'])
            self.assertFalse(report['promoted'])
            self.assertEqual(report['states'], 1)
            self.assertEqual(report['occurrence_identity']['added']['visible'], 2)
            scene = json.loads((output / 'source-layers.json').read_text())
            self.assertEqual(scene['layers'][0]['placements'][0]['x'], 4)
            state = cv2.imread(str(output / scene['layers'][0]['files'][0]), -1)
            raw = cv2.imread(str(shot / 'f00000.png'), -1)
            np.testing.assert_array_equal(state[..., :3], raw[3:11, 4:12])
            self.assertEqual(unrelated.read_text(), 'keep')
            self.assertFalse(any(p.is_dir() for p in output.iterdir()))

    def test_changed_original_is_refused_before_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, shot, input_root = self.fixture(Path(temporary))
            cv2.imwrite(str(shot / 'f00001.png'), np.zeros((16, 20, 3), np.uint16))
            with self.assertRaisesRegex(ValueError, 'original differs'):
                run(shot, output, input_root=input_root)
            self.assertFalse((output / 'source-layers.json').exists())

    def test_overwriting_guarded_inputs_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, shot, input_root = self.fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, 'guarded inputs'):
                run(shot, output, input_root=input_root, name='guarded')

    def test_missing_output_directory_is_not_created(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, shot, input_root = self.fixture(Path(temporary))
            absent = output / 'forbidden-run'
            with self.assertRaisesRegex(ValueError, 'existing separate output'):
                run(shot, absent, input_root=input_root)
            self.assertFalse(absent.exists())

    def test_identity_errors_are_reported_not_used_to_select_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            output, shot, input_root = self.fixture(Path(temporary))
            path = shot / 'f00001.png'
            original = cv2.imread(str(path), -1)
            original[6, 7] = np.where(original[6, 7] < 32768, 65535, 0)
            cv2.imwrite(str(path), original)
            receipt_path = input_root / 'guarded-report.json'
            receipt = json.loads(receipt_path.read_text())
            receipt['input_bindings'][str(path)] = digest(path)
            receipt_path.write_text(json.dumps(receipt))
            with patch('refine_source_states.refine', side_effect=self.fake_refine):
                report = run(shot, output, input_root=input_root)
            self.assertEqual(report['occurrence_identity']['added']['over30'], 1)
            self.assertEqual(report['state_rows'][0]['added_pixels'], 1)
            self.assertFalse(report['source_identity_used_for_selection'])


if __name__ == '__main__':
    unittest.main()
