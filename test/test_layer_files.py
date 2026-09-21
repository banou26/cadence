"""Flat exports overwrite only their generated files and keep legacy readers working."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import extract
from layer_files import state_paths
import score


class ManifestPathsTests(unittest.TestCase):
    def test_flat_and_legacy_paths_resolve_by_state_index(self):
        root = Path('/tmp/native-layer-test')
        self.assertEqual(state_paths(root, dict(layer=2, states=2)),
                         [root/'layer-2/state-000.png', root/'layer-2/state-001.png'])
        names = ['layer-2-state-000.png', 'layer-2-state-001.png']
        self.assertEqual(state_paths(root, dict(layer=2, states=2, files=names)),
                         [root/name for name in names])

    def test_bad_rosters_and_paths_are_refused(self):
        for files in ([], ['one.png', 'two.png'], ['../outside.png'], ['/tmp/outside.png'],
                      ['not-png.txt'], [1], '', ['']):
            with self.subTest(files=files), self.assertRaises(ValueError):
                state_paths('/tmp/native-layer-test', dict(layer=1, states=1, files=files))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            state_paths('/tmp/native-layer-test', dict(layer=1, states=2, files=['one.png', 'one.png']))

    def test_symlink_escape_is_refused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'outside.png').symlink_to('/tmp/outside.png')
            with self.assertRaisesRegex(ValueError, 'escapes'):
                state_paths(root, dict(layer=1, states=1, files=['outside.png']))


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)/'layers-market-pan'
        self.frames = np.full((1, 3, 4, 3), 125*257, np.uint16)
        self.spots = np.zeros((1, 2), np.float64)
        self.plate = self.frames[0].copy()
        self.entry = (0, 0, 0, 1, 1, np.ones((1, 1), bool))

    def write(self, count):
        states = [(self.frames[0, :1, :1].copy(), np.ones((1, 1), np.uint8)) for _ in range(count)]
        placements = [dict(frame=0, state=0, x=0, y=0)] if count else []
        with patch.object(extract, 'states_of', return_value=(states, placements)), patch('builtins.print'):
            extract.write_out(self.out, Path('market-pan'), self.frames, self.spots,
                              self.plate, [([self.entry], [[0]])])
        return json.loads((self.out/'layers.json').read_text())

    def test_export_is_flat_and_overwrite_removes_only_declared_stale_states(self):
        first = self.write(3)
        self.assertEqual(first['layers'][0]['files'],
                         [f'layer-1-state-{i:03d}.png' for i in range(3)])
        notes = self.out/'notes.txt'
        experiment = self.out/'layer-1-state-999.png'
        notes.write_text('keep notes')
        experiment.write_bytes(b'keep experiment')
        second = self.write(1)
        self.assertEqual(second['layers'][0]['states'], 1)
        self.assertFalse((self.out/'layer-1-state-001.png').exists())
        self.assertFalse((self.out/'layer-1-state-002.png').exists())
        self.assertEqual(notes.read_text(), 'keep notes')
        self.assertEqual(experiment.read_bytes(), b'keep experiment')
        self.assertFalse(any(path.is_dir() for path in self.out.iterdir()))
        pieces, uses = score.painted_by(self.out, second['layers'])
        self.assertEqual(uses, [1])
        self.assertEqual(pieces[0][0][0].dtype, np.uint16)
        np.testing.assert_array_equal(pieces[0][0][0][..., :3], self.frames[0, :1, :1])

    def test_legacy_declared_states_removed_but_unrelated_directory_content_kept(self):
        self.out.mkdir()
        old = self.out/'layer-1'
        old.mkdir()
        (old/'state-000.png').write_bytes(b'old')
        (old/'experiment.txt').write_text('keep')
        empty = self.out/'layer-2'
        empty.mkdir()
        (empty/'state-000.png').write_bytes(b'old')
        scene = dict(layers=[dict(layer=1, states=1), dict(layer=2, states=1)])
        (self.out/'layers.json').write_text(json.dumps(scene))
        self.write(1)
        self.assertFalse((old/'state-000.png').exists())
        self.assertEqual((old/'experiment.txt').read_text(), 'keep')
        self.assertFalse(empty.exists())

    def test_custom_declared_png_is_not_assumed_owned_by_exporter(self):
        self.out.mkdir()
        experiment = self.out/'experiment.png'
        experiment.write_bytes(b'keep')
        (self.out/'layers.json').write_text(json.dumps(dict(layers=[
            dict(layer=1, states=1, files=['experiment.png'])])))
        self.write(1)
        self.assertEqual(experiment.read_bytes(), b'keep')

    def test_reference_cache_uses_single_file_in_requested_output(self):
        self.out.mkdir()
        held = score.Reference(self.spots, self.plate, np.ones((3, 4), np.int32),
                               np.ones((3, 4), np.int32), np.ones((3, 4), np.int32),
                               np.zeros((1, 3, 1), np.uint8))
        np.savez_compressed(self.out/'reference.npz', shot=np.asarray('market-pan'),
                            source_shape=np.asarray(self.frames.shape), **held._asdict())
        with patch.object(score, 'camera_path', side_effect=AssertionError('cache was ignored')):
            loaded = score.reference_for('market-pan', self.frames, self.out)
        for expected, actual in zip(held, loaded):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual([path.name for path in self.out.iterdir()], ['reference.npz'])


if __name__ == '__main__':
    unittest.main()
