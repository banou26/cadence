"""Small native display controls; no inference or real clip rendering."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np


SPEC = importlib.util.spec_from_file_location('native_layer_sheets', Path(__file__).with_name('sheets.py'))
sheets = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sheets)


class ThumbnailTests(unittest.TestCase):
    def test_transparent_hidden_rgb_is_invisible_at_both_depths(self):
        for dtype in (np.uint8, np.uint16):
            image = np.zeros((8, 10, 4), dtype)
            image[..., :3] = np.iinfo(dtype).max
            before = image.copy()
            np.testing.assert_array_equal(sheets.thumbnail(image, (10, 8)), sheets.checkerboard((10, 8)))
            np.testing.assert_array_equal(image, before)

    def test_partial_alpha_16bit_is_straight_and_not_binary(self):
        image = np.array([[[65535, 0, 0, 32768]]], np.uint16)
        actual = sheets.thumbnail(image, (1, 1))
        alpha = 32768/65535
        expected = np.rint(np.array([255., 0., 0.])*alpha+160*(1-alpha)).astype(np.uint8)
        np.testing.assert_array_equal(actual[0, 0], expected)
        self.assertEqual(actual.dtype, np.uint8)

    def test_resize_premultiplies_before_filtering_hidden_rgb(self):
        image = np.array([[[65535, 0, 0, 65535], [0, 0, 65535, 0]]], np.uint16)
        actual = sheets.thumbnail(image, (1, 1))
        np.testing.assert_array_equal(actual[0, 0], [208, 80, 80])

    def test_aspect_ratio_centering_dimensions_and_opaque_depth_equivalence(self):
        small = np.full((2, 4, 3), 80, np.uint8)
        sixteen = small.astype(np.uint16)*257
        actual = sheets.thumbnail(small, (8, 8))
        self.assertEqual(actual.shape, (8, 8, 3))
        expected = sheets.checkerboard((8, 8))
        expected[3:5, 2:6] = 80
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(sheets.thumbnail(sixteen, (8, 8)), actual)
        wide = np.full((8, 16, 3), 255, np.uint8)
        resized = sheets.thumbnail(wide, (8, 8))
        self.assertTrue(np.all(resized[2:6] == 255))
        self.assertFalse(np.any(resized[:2] == 255))


class SheetTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.output = self.root/'layers', self.root/'sheets'
        self.source.mkdir()
        (self.source/'layer-1').mkdir()
        plate = np.full((6, 9, 3), 100*257, np.uint16)
        cv2.imwrite(str(self.source/'layer-0-plate.png'), plate)
        for sid, dtype in enumerate((np.uint16, np.uint8)):
            image = np.zeros((4, 8, 4), dtype)
            image[..., 0] = np.iinfo(dtype).max
            image[:, :4, 3] = np.iinfo(dtype).max
            cv2.imwrite(str(self.source/'layer-1'/f'state-{sid:03d}.png'), image)
        self.manifest = dict(shot='tiny', frames=3, size=[9, 6],
            plate=dict(file='layer-0-plate.png', at=[[0, 0]]*3), layers=[dict(layer=1, states=2,
                placements=[dict(frame=0, state=0, x=0, y=0), dict(frame=2, state=0, x=1, y=1)])])
        (self.source/'layers.json').write_text(json.dumps(self.manifest))

    def test_all_states_including_unused_hashes_dimensions_and_original_preservation(self):
        before = {str(path): sheets.sha(path) for path in self.source.rglob('*') if path.is_file()}
        old_threads = cv2.getNumThreads()
        report = sheets.run(self.source, self.output)
        self.assertEqual(cv2.getNumThreads(), old_threads)
        self.assertEqual(report['state_count'], 2)
        states = report['layers'][0]['states']
        self.assertEqual([state['use_count'] for state in states], [2, 0])
        self.assertEqual([state['source']['dtype'] for state in states], ['uint16', 'uint8'])
        self.assertEqual(report['source_bindings'], before)
        self.assertTrue(report['native_only'])
        self.assertFalse(report['inference'])
        self.assertFalse(report['whole_clip_decoded'])
        for name, digest in report['source_bindings'].items():
            self.assertEqual(sheets.sha(name), digest)
        for name, digest in report['output_bindings'].items():
            self.assertEqual(sheets.sha(name), digest)
            self.assertEqual(cv2.imread(name, cv2.IMREAD_UNCHANGED).dtype, np.uint8)
        sheet = cv2.imread(report['layers'][0]['sheet']['path'])
        self.assertEqual(sheet.shape, (300, 670, 3))
        np.testing.assert_array_equal(sheet[44:264, 10:330], sheets.thumbnail(
            cv2.imread(states[0]['source']['path'], cv2.IMREAD_UNCHANGED)))
        self.assertEqual(cv2.imread(report['plate']['overview']['path']).shape, (720, 1280, 3))

    def test_existing_output_is_reused_and_nested_output_is_refused(self):
        self.output.mkdir()
        marker = self.output/'keep.txt'
        marker.write_text('keep')
        first = sheets.run(self.source, self.output)
        second = sheets.run(self.source, self.output)
        self.assertEqual(first['output_bindings'], second['output_bindings'])
        self.assertEqual(marker.read_text(), 'keep')
        with self.assertRaisesRegex(ValueError, 'outside'):
            sheets.run(self.source, self.source/'display')

    def test_flat_states_and_in_place_rerun_preserve_experiment_files(self):
        names = []
        for sid in range(2):
            name = f'layer-1-state-{sid:03d}.png'
            (self.source/'layer-1'/f'state-{sid:03d}.png').rename(self.source/name)
            names.append(name)
        (self.source/'layer-1').rmdir()
        self.manifest['layers'][0]['files'] = names
        (self.source/'layers.json').write_text(json.dumps(self.manifest))
        experiment = self.source/'experiment.png'
        experiment.write_bytes(b'keep independent experiment')
        first = sheets.run(self.source)
        second = sheets.run(self.source)
        self.assertEqual(first['output_bindings'], second['output_bindings'])
        self.assertTrue((self.source/'sheets-report.json').is_file())
        self.assertTrue((self.source/'sheets-background.png').is_file())
        self.assertEqual(experiment.read_bytes(), b'keep independent experiment')
        self.assertFalse(any(path.is_dir() for path in self.source.iterdir()))

    def test_background_overview_retains_transparency_at_both_depths(self):
        for dtype in (np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                maximum = np.iinfo(dtype).max
                plate = np.zeros((6, 9, 4), dtype)
                plate[..., :3] = maximum
                plate[0, 0] = [maximum, 0, 0, maximum]
                plate[0, 1] = [maximum, 0, 0, maximum//2]
                path = self.source/'layer-0-plate.png'
                cv2.imwrite(str(path), plate)
                source_bytes = path.read_bytes()
                report = sheets.run(self.source, self.root/str(np.dtype(dtype)))
                info = report['plate']['source']
                self.assertEqual(info['channels'], 4)
                self.assertEqual(info['transparent_pixels'], 52)
                self.assertEqual(info['positive_alpha_pixels'], 2)
                self.assertEqual(info['fractional_alpha_pixels'], 1)
                image = cv2.imread(report['plate']['overview']['path'])
                x, y = (1280-9)//2, (720-6)//2
                np.testing.assert_array_equal(image[y, x], [255, 0, 0])
                np.testing.assert_array_equal(image[y+1, x+2], sheets.checkerboard((1280, 720))[y+1, x+2])
                alpha = (maximum//2)/maximum
                gray = sheets.checkerboard((1280, 720))[y, x+1].astype(np.float32)
                expected = np.rint(np.array([255, 0, 0])*alpha+gray*(1-alpha)).astype(np.uint8)
                np.testing.assert_array_equal(image[y, x+1], expected)
                self.assertEqual(path.read_bytes(), source_bytes)

    def test_undeclared_or_missing_state_is_not_silently_omitted(self):
        extra = self.source/'layer-1/state-002.png'
        extra.write_bytes((self.source/'layer-1/state-000.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'roster'):
            sheets.run(self.source, self.output)
        extra.unlink()
        (self.source/'layer-1/state-001.png').unlink()
        with self.assertRaisesRegex(ValueError, 'roster'):
            sheets.run(self.source, self.output)


if __name__ == '__main__':
    unittest.main()
