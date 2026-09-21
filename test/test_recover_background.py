import json
from pathlib import Path
import tempfile
import unittest
import warnings

import cv2
import numpy as np

from recover_background import clear_counts, copy_with_plate, corrected_mask, load_initial_cache, recover_pixels, sha
from reconstruct import build_plate


class BackgroundRecoveryTests(unittest.TestCase):
    def test_positive_clear_survives_adjacent_foreground_rim_only_when_enabled(self):
        raw = np.zeros((5, 5), bool)
        raw[2, 2] = True
        clear = np.zeros_like(raw)
        clear[2, 3] = True
        before = raw.copy()
        legacy = corrected_mask(raw, clear)
        priority = corrected_mask(raw, clear, preserve_clear=True)
        self.assertTrue(legacy[2, 3])
        self.assertFalse(priority[2, 3])
        np.testing.assert_array_equal(priority[~clear], legacy[~clear])
        self.assertTrue(priority[2, 2])
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(corrected_mask(raw, np.zeros_like(raw), preserve_clear=True),
                                      corrected_mask(raw, np.zeros_like(raw)))

    def test_initial_cache_checks_hashes_bindings_and_numerical_trust(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = np.full((3, 4, 3), 12345, np.uint16)
            contested = np.zeros((3, 4), bool)
            counts = np.full((3, 4), 20, np.int32)
            spots = np.zeros((20, 2), np.float64)
            cv2.imwrite(str(root/'initial-plate.png'), initial)
            def save(trust):
                np.savez_compressed(root/'initial-evidence.npz', seen=counts, agree=counts,
                    trusted=trust, contested=contested, old_clear_seen=counts, spots=spots)
                report = dict(status='complete_actual_source_rejection_diagnostic',
                    initial_envelope_difference=0, input_bindings={'source': 'bound'},
                    output_bindings={str(root/name): sha(root/name)
                        for name in ('initial-plate.png', 'initial-evidence.npz')})
                (root/'report.json').write_text(json.dumps(report))
                return sha(root/'report.json')
            pin = save(np.ones((3, 4), bool))
            result = load_initial_cache(root, pin, {'source': 'bound'}, contested, counts, spots)
            np.testing.assert_array_equal(result[0], initial)
            self.assertEqual(len(result[-1]), 3)
            with self.assertRaisesRegex(ValueError, 'report hash'):
                load_initial_cache(root, 'bad', {'source': 'bound'}, contested, counts, spots)
            with self.assertRaisesRegex(ValueError, 'bindings differ'):
                load_initial_cache(root, pin, {'source': 'different'}, contested, counts, spots)
            with self.assertRaisesRegex(ValueError, 'geometry/baseline'):
                load_initial_cache(root, pin, {'source': 'bound'}, contested, counts-1, spots)
            pin = save(np.zeros((3, 4), bool))
            with self.assertRaisesRegex(ValueError, 'initial masks'):
                load_initial_cache(root, pin, {'source': 'bound'}, contested, counts, spots)
            pin = save(np.ones((3, 4), bool))
            cv2.imwrite(str(root/'initial-plate.png'), initial+1)
            with self.assertRaisesRegex(ValueError, 'plate.png hash'):
                load_initial_cache(root, pin, {'source': 'bound'}, contested, counts, spots)

    def test_counter_matches_existing_sampler_with_fractional_edges_and_masks(self):
        frames = np.full((3, 4, 5, 3), 12345, np.uint16)
        spots = np.array([[0., 0.], [.5, .25], [2., 1.]], np.float64)
        masks = [np.zeros((4, 5), bool) for _ in spots]
        masks[1][1, 2] = True
        masks[2][2:, 3:] = True
        shape, columns = (6, 9), (1, 7)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            _, counts = build_plate(frames, spots, masks=masks, shape=shape, columns=columns)
        replay = clear_counts(masks, spots, shape, columns)
        np.testing.assert_array_equal(replay[:, 1:7], counts[:, 1:7])
        np.testing.assert_array_equal(replay[:, :1], -1)
        np.testing.assert_array_equal(replay[:, 7:], -1)

    def test_only_newly_supported_pixels_are_replaced(self):
        plate = np.arange(32, dtype=np.uint16).reshape(1, 8, 4) + 1000
        plate[0, :3] = 0
        before = plate.copy()
        patch = np.arange(24, dtype=np.uint16).reshape(1, 8, 3) + 40001
        contested = np.array([[True, True, True, True, True, True, False, True]])
        old = np.array([[0, 0, -1, 1, 9, 10, 0, 2]], np.int32)
        new = np.array([[9, 10, 10, 11, 10, 12, 20, 2]], np.int32)
        result, accepted = recover_pixels(plate, patch, contested, old, new, 10)
        np.testing.assert_array_equal(accepted, [[False, True, True, True, True, False, False, False]])
        np.testing.assert_array_equal(result[~accepted], before[~accepted])
        np.testing.assert_array_equal(result[..., :3][accepted], patch[accepted])
        np.testing.assert_array_equal(result[..., 3][accepted], 65535)
        np.testing.assert_array_equal(plate, before)
        self.assertEqual(result[0, 0, 3], 0)

    def test_lost_original_support_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'lost original'):
            recover_pixels(np.zeros((1, 1, 4), np.uint16), np.zeros((1, 1, 3), np.uint16),
                np.ones((1, 1), bool), np.array([[11]], np.int32), np.array([[10]], np.int32), 10)

    def test_copy_keeps_drawings_manifest_and_baseline_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root/'baseline', root/'candidate'
            source.mkdir()
            plate = np.full((2, 3, 4), 54321, np.uint16)
            cv2.imwrite(str(source/'plate.png'), plate)
            drawing = np.full((2, 2, 4), 23456, np.uint16)
            cv2.imwrite(str(source/'drawing.png'), drawing)
            (source/'layers.json').write_text(json.dumps(dict(plate=dict(file='plate.png'),
                layers=[dict(states=1, placements=[dict(frame=0, state=0, x=1, y=2)])])))
            bindings = {p.name: sha(p) for p in source.iterdir()}
            candidate = plate.copy()
            candidate[0, 0] = [101, 202, 303, 65535]
            copy_with_plate(source, output, Path('plate.png'), candidate, bindings)
            for name, digest in bindings.items():
                self.assertEqual(sha(source/name), digest)
                if name != 'plate.png':
                    self.assertEqual(sha(output/name), digest)
            np.testing.assert_array_equal(cv2.imread(str(output/'plate.png'), -1), candidate)
            with self.assertRaisesRegex(ValueError, 'fresh'):
                copy_with_plate(source, output, Path('plate.png'), candidate, bindings)
            with self.assertRaisesRegex(ValueError, 'outside'):
                copy_with_plate(source, source/'inside', Path('plate.png'), candidate, bindings)


if __name__ == '__main__':
    unittest.main()
