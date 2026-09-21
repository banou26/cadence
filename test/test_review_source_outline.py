from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from compare_layers import digest
from review_source_outline import add_fringe, expand_mask, run


class SourceOutlineReviewTests(unittest.TestCase):
    def test_packed_nonaligned_width_round_trip(self):
        mask = np.zeros((4, 13), bool)
        mask[1, 12] = True
        np.testing.assert_array_equal(expand_mask(np.packbits(mask, axis=-1), [4, 13]), mask)

    def test_bad_padding_or_dimensions_refuse(self):
        packed = np.zeros((4, 2), np.uint8)
        packed[0, 1] = 1
        with self.assertRaises(ValueError):
            expand_mask(packed, [4, 13])
        with self.assertRaises(ValueError):
            expand_mask(packed, [4, 17])

    def test_original_rgb_and_existing_alpha_unchanged(self):
        state = np.arange(5*8*4, dtype=np.uint16).reshape(5, 8, 4)
        state[..., 3] = 0
        state[2, 3, 3] = 65535
        original = state.copy()
        additions = np.zeros((5, 8), bool)
        additions[2, 4] = True
        result = add_fringe(state, additions)
        np.testing.assert_array_equal(state, original)
        np.testing.assert_array_equal(result[..., :3], original[..., :3])
        self.assertEqual(result[2, 3, 3], 65535)
        self.assertEqual(result[2, 4, 3], 65535)
        self.assertEqual((result[..., 3] > 0).sum(), 2)

    def test_overlap_and_partial_alpha_refuse(self):
        state = np.zeros((4, 6, 4), np.uint16)
        mask = np.zeros((4, 6), bool)
        mask[2, 3] = True
        state[2, 3, 3] = 65535
        with self.assertRaises(ValueError):
            add_fringe(state, mask)
        state[2, 3, 3] = 20000
        with self.assertRaises(ValueError):
            add_fringe(state, np.zeros_like(mask))

    def test_supported_review_uses_bound_plate_and_does_not_export_changed_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot, aligned, output = root/'shot', root/'aligned', root/'diagnostics'
            for directory in (shot, aligned, output):
                directory.mkdir()
            original = np.full((20, 24, 3), 100*257, np.uint16)
            cv2.imwrite(str(shot/'f00000.png'), original)
            before = np.dstack((original//2, np.full((20, 24), 65535, np.uint16)))
            cv2.imwrite(str(aligned/'plate.png'), before)
            candidate = np.dstack((original, np.full((20, 24), 65535, np.uint16)))
            cv2.imwrite(str(output/'source-edge-context-plate.png'), candidate)
            state = np.dstack((original[5:9, 4:12], np.zeros((4, 8), np.uint16)))
            state[1, 1, 3] = 65535
            cv2.imwrite(str(aligned/'state.png'), state)
            scene = dict(shot='shot', frames=1, size=[24, 20], plate=dict(file='plate.png', at=[[0, 0]]),
                layers=[dict(layer=1, states=1, files=['state.png'], placements=[dict(frame=0, state=0, x=4, y=5)])])
            (aligned/'layers.json').write_text(json.dumps(scene))
            inputs = {str(path): digest(path) for directory in (shot, aligned) for path in directory.iterdir()}
            inputs[str(output/'source-edge-context-plate.png')] = digest(output/'source-edge-context-plate.png')
            addition = np.zeros((4, 8), bool)
            addition[1, 2] = True
            archive = output/'source-supported-outline.npz'
            np.savez_compressed(archive, accepted=np.packbits(addition, axis=-1), proposed=np.packbits(addition, axis=-1))
            report = dict(status='complete_unpromoted_source_supported_outline_control',
                input_bindings=inputs, output_bindings={str(archive): digest(archive)},
                states=[dict(layer=1, state=0, shape=[4, 8], accepted_pixels=1,
                             masks=dict(accepted='accepted', proposed='proposed'))])
            (output/'source-supported-outline.json').write_text(json.dumps(report))

            def encode(path, frames, shape, count):
                saved = list(frames)
                self.assertEqual(len(saved), count)
                self.assertEqual(saved[0].shape, shape)
                path.write_bytes(b'test presentation placeholder')
                return dict(path=str(path), frames=count)

            with patch('review_source_outline.encode', side_effect=encode), redirect_stdout(io.StringIO()):
                result = run(shot, aligned, output, supported=True)
            self.assertTrue(result['scope']['plate_changed'])
            self.assertFalse(result['scope']['current_candidate_changed'])
            self.assertEqual(result['totals']['healed_over30'], 479)
            self.assertEqual(result['totals']['new_bad_over30'], 0)
            self.assertTrue(all(digest(path) == value for path, value in inputs.items()))
            self.assertFalse((output/'outline-comparison.mp4').exists())
            self.assertTrue((output/'supported-outline-comparison.mp4').exists())


if __name__ == '__main__':
    unittest.main()
