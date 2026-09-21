"""Tiny background-only display controls; no real clip rendering."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import render_plate_review as review
import compare_layers as compare


class PlateReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shot, self.layers, self.output = [self.root/p for p in ('clip', 'layers', 'display')]
        self.shot.mkdir()
        self.layers.mkdir()
        original = np.full((2, 4, 3), 100*257, np.uint16)
        for index in range(3):
            cv2.imwrite(str(self.shot/f'f{index:05d}.png'), original)
        self.plate = np.full((2, 4, 4), 65535, np.uint16)
        self.plate[..., :3] = 50*257
        self.plate[:, 0] = [65535, 0, 0, 0]
        self.plate[:, 1] = [0, 65535, 0, 32768]
        cv2.imwrite(str(self.layers/'plate.png'), self.plate)
        self.scene = dict(shot='clip', frames=3, size=[4, 2],
            plate=dict(file='plate.png', at=[[0., 0.], [.5, 0.], [1., 0.]]),
            layers=[dict(layer=1, states=1, placements=[dict(frame=0, state=0, x=0, y=0)])])
        # No saved state exists: a background-only viewer must not read or render one.
        self.write_manifest()

    def write_manifest(self):
        (self.layers/'layers.json').write_text(json.dumps(self.scene))

    def run_case(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return review.run(self.shot, self.layers, self.output, panel_width=64, **kwargs)

    def test_real_tiny_video_clock_background_only_alpha_and_original_preservation(self):
        before = {str(p): review.digest(p) for p in self.root.rglob('*') if p.is_file()}
        calls = []
        original_render = review.comparison_frame
        def capture(images, *args, **kwargs):
            calls.append(([image.copy() for image in images], kwargs.get('labels')))
            return original_render(images, *args, **kwargs)
        threads = cv2.getNumThreads()
        with patch.object(review, 'comparison_frame', side_effect=capture):
            result = self.run_case()
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertEqual(result['frame_count'], 3)
        self.assertEqual(result['movie']['frames'], 3)
        self.assertEqual(result['movie']['fps'], 24)
        self.assertEqual(result['movie']['duration'], '1/8')
        self.assertEqual(result['movie']['width'], 128)
        self.assertTrue(result['movie']['clock_verified'])
        self.assertEqual(result['labels'], ['ORIGINAL', 'BACKGROUND ONLY'])
        self.assertFalse(result['scope']['saved_sprites_read'])
        self.assertFalse(result['scope']['quality_claim'])
        self.assertEqual([row['unknown_pixels'] for row in result['frames']], [4, 6, 4])
        self.assertEqual([row['transparent_pixels'] for row in result['frames']], [2, 0, 2])
        frames = [images for images, labels in calls if labels == ('ORIGINAL', 'BACKGROUND ONLY')]
        self.assertEqual(len(frames), 3)
        np.testing.assert_array_equal(frames[0][0], 100)
        np.testing.assert_array_equal(frames[0][1][:, 0], 160)
        a = np.float32(32768)/np.float32(65535)
        np.testing.assert_allclose(frames[0][1][0, 1], np.array([0, 255, 0])*a+160*(1-a), atol=1e-5)
        np.testing.assert_array_equal(frames[0][1][:, 2:], 50)
        np.testing.assert_array_equal(frames[2][1][:, 3], 160)
        self.assertTrue(Path(result['overview']).is_file())
        review.verify(before)
        review.verify(result['input_bindings'])
        review.verify(result['output_bindings'])

    def test_legacy_rgb_plate_and_reusable_review_directory(self):
        cv2.imwrite(str(self.layers/'plate.png'), np.full((2, 4, 3), 100, np.uint8))
        self.scene['plate']['at'] = [[0., 0.]]*3
        self.write_manifest()
        self.output = self.layers/'review'
        result = self.run_case()
        self.assertTrue(all(row['unknown_pixels'] == 0 for row in result['frames']))
        self.run_case()
        self.output = self.layers/'different'
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.run_case()

    def test_wrong_roster_is_rejected_before_output(self):
        (self.shot/'f00002.png').rename(self.shot/'f00003.png')
        with self.assertRaisesRegex(ValueError, 'roster'):
            self.run_case()
        self.assertFalse(self.output.exists())

    def test_wrong_source_dtype_or_dimensions_never_publish_complete(self):
        for image in (np.zeros((2, 4, 3), np.uint8), np.zeros((3, 4, 3), np.uint16)):
            with self.subTest(shape=image.shape, dtype=image.dtype):
                self.output = self.root/(str(image.dtype)+str(image.shape[0]))
                cv2.imwrite(str(self.shot/'f00001.png'), image)
                threads = cv2.getNumThreads()
                with self.assertRaisesRegex(ValueError, 'uint16|shape differs'):
                    self.run_case()
                self.assertEqual(cv2.getNumThreads(), threads)
                self.assertFalse((self.output/'background-report.json').exists())

    def test_late_plate_mutation_refuses_complete_report(self):
        sample = review.sample_plate
        mutated = False
        def mutate(*args):
            nonlocal mutated
            result = sample(*args)
            if not mutated:
                self.plate[0, 0, 0] -= 1
                cv2.imwrite(str(self.layers/'plate.png'), self.plate)
                mutated = True
            return result
        with patch.object(review, 'sample_plate', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed input'):
            self.run_case()
        self.assertFalse((self.output/'background-report.json').exists())

    def test_late_source_mutation_refuses_complete_report(self):
        sample = review.sample_plate
        mutated = False
        def mutate(*args):
            nonlocal mutated
            result = sample(*args)
            if not mutated:
                cv2.imwrite(str(self.shot/'f00002.png'), np.full((2, 4, 3), 30000, np.uint16))
                mutated = True
            return result
        with patch.object(review, 'sample_plate', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed input'):
            self.run_case()
        self.assertFalse((self.output/'background-report.json').exists())

    def test_default_output_reuses_layer_directory_without_touching_sources(self):
        before = {str(p): review.digest(p) for p in self.root.rglob('*') if p.is_file()}
        unrelated = self.layers/'notes.txt'
        unrelated.write_text('keep this')
        with redirect_stdout(io.StringIO()):
            first = review.run(self.shot, self.layers, panel_width=64)
            second = review.run(self.shot, self.layers, panel_width=64)
        self.assertEqual(Path(first['movie']['path']), self.layers/'background.mp4')
        self.assertEqual(first['frames'], second['frames'])
        self.assertTrue((self.layers/'background-report.json').is_file())
        self.assertFalse((self.layers/'review').exists())
        self.assertFalse(self.output.exists())
        self.assertEqual(unrelated.read_text(), 'keep this')
        review.verify(before)

    def test_both_review_tools_share_folder_without_overwriting_each_other(self):
        self.scene['layers'] = []
        self.write_manifest()
        with redirect_stdout(io.StringIO()):
            compare.run(self.shot, self.layers, self.layers, panel_width=64)
            comparison = {str(path): review.digest(path) for path in self.layers.glob('comparison*')}
            review.run(self.shot, self.layers, panel_width=64)
            review.verify(comparison)
            background = {str(path): review.digest(path) for path in self.layers.glob('background*')}
            compare.run(self.shot, self.layers, self.layers, panel_width=64)
            review.verify(background)
        self.assertTrue((self.layers/'comparison-report.json').is_file())
        self.assertTrue((self.layers/'background-report.json').is_file())

    def test_output_name_collision_with_unread_artwork_is_refused(self):
        self.scene['layers'][0]['files'] = ['background-overview.png']
        self.write_manifest()
        destination = self.layers/'background-overview.png'
        destination.write_bytes(b'not read or modified')
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, 'overlaps an input'):
            review.run(self.shot, self.layers, panel_width=64)
        self.assertEqual(destination.read_bytes(), b'not read or modified')
        self.assertFalse((self.layers/'background.mp4').exists())

    def test_existing_output_reuses_only_owned_filenames(self):
        self.output.mkdir()
        unrelated = self.output/'unrelated.json'
        unrelated.write_text('{}')
        self.run_case()
        self.run_case()
        self.assertEqual(unrelated.read_text(), '{}')
        self.assertFalse(any(p.name.startswith('.background-') for p in self.output.iterdir()))

    def test_named_manifest_selects_its_plate_and_preserves_all_inputs_on_rerun(self):
        scene = json.loads(json.dumps(self.scene))
        scene['plate'] = dict(file='foreground-plate.png', at=[[0., 0.]]*3)
        scene['layers'][0]['files'] = ['foreground-state.png']
        cv2.imwrite(str(self.layers/scene['plate']['file']), np.full((2, 4, 3), 200*257, np.uint16))
        (self.layers/'foreground-state.png').write_bytes(b'not read by background-only review')
        selected = self.layers/'foreground-layers.json'
        selected.write_text(json.dumps(scene))
        bound = {str(path): review.digest(path) for path in self.layers.iterdir() if path.is_file()}
        with redirect_stdout(io.StringIO()):
            first = review.run(self.shot, self.layers, panel_width=64, manifest_name=selected.name)
            second = review.run(self.shot, self.layers, panel_width=64, manifest_name=selected.name)
        self.assertEqual(first['frames'], second['frames'])
        self.assertTrue(all(row['unknown_pixels'] == 0 for row in first['frames']))
        self.assertEqual(first['manifest'], str(selected))
        self.assertIn(str(selected), first['input_bindings'])
        self.assertIn(str(self.layers/'foreground-plate.png'), first['input_bindings'])
        self.assertNotIn(str(self.layers/'plate.png'), first['input_bindings'])
        self.assertNotIn(str(self.layers/'layers.json'), first['input_bindings'])
        np.testing.assert_array_equal(cv2.imread(first['overview'])[32:], 200)
        review.verify(bound)

    def test_named_manifest_escape_and_symlink_refused(self):
        for name in ('../layers.json', 'nested/layers.json', str(self.layers/'layers.json'), 'layers.txt'):
            with self.subTest(name=name), patch.object(review, 'encode') as encoder:
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    self.run_case(manifest_name=name)
                encoder.assert_not_called()
        selected = self.layers/'linked-layers.json'
        selected.symlink_to(self.layers/'layers.json')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.run_case(manifest_name=selected.name)
        self.assertFalse(self.output.exists())

    def test_named_manifest_and_its_selected_artwork_cannot_be_overwritten(self):
        for collision in ('manifest', 'state'):
            scene = json.loads(json.dumps(self.scene))
            selected = self.layers/('background-report.json' if collision == 'manifest' else 'foreground-layers.json')
            if collision == 'state':
                scene['layers'][0]['files'] = ['background-overview.png']
                (self.layers/'background-overview.png').write_bytes(b'keep artwork')
            selected.write_text(json.dumps(scene))
            bound = {str(path): review.digest(path) for path in self.layers.iterdir() if path.is_file()}
            with self.subTest(collision=collision), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'overlaps an input'):
                    review.run(self.shot, self.layers, panel_width=64, manifest_name=selected.name)
            review.verify(bound)
        self.assertFalse((self.layers/'background.mp4').exists())


if __name__ == '__main__':
    unittest.main()
