"""Support export binds observations and preserves the original witness model."""
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from probes.export_native_donor_support import NativeFrames, collect_native_support
from probes.recover_observed_backgrounds import WorldObservations


def manifest_for(raw, count=3):
    return [dict(name=f'f{index:05d}.png', shape=list(raw.shape), dtype=str(raw.dtype),
                 pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest()) for index in range(count)]


class NativeDonorSupportTests(unittest.TestCase):
    def test_export_is_exactly_native_compatibility_not_positive_or_complement(self):
        frames = np.full((5, 32, 40, 3), 50, np.float32)
        camera = np.repeat(np.eye(3)[None], len(frames), axis=0)
        excluded = np.zeros(frames.shape[:3], bool)
        excluded[:, 15, 20] = True
        expected = WorldObservations(frames, camera, excluded)
        actual, records = collect_native_support(frames, camera, excluded)
        self.assertFalse(actual[[0, -1]].any())
        for index in range(1, len(frames) - 1):
            positive, compatible, _ = expected.measure(index)
            np.testing.assert_array_equal(actual[index], compatible)
            self.assertFalse(positive.any())
            self.assertTrue(compatible.any())
            self.assertFalse(actual[index, 15, 20])
            self.assertEqual(records[index]['native_known_pixels'], int(compatible.sum()))
        self.assertFalse(records[0]['measured'])
        self.assertFalse(records[-1]['measured'])

    def test_read_cache_preserves_raw_conversion_and_checks_manifest(self):
        raw = np.arange(10 * 12 * 3, dtype=np.uint16).reshape(10, 12, 3)
        frames = NativeFrames('/unused', manifest_for(raw), cache_size=2)
        with patch('probes.export_native_donor_support.load16', side_effect=lambda _:raw.copy()) as read:
            np.testing.assert_array_equal(frames[0], raw.astype(np.float32) / 257)
            self.assertFalse(frames[0].flags.writeable)
            frames[1], frames[2], frames[0]
            self.assertEqual(read.call_count, 4)
            self.assertEqual(frames.verified, {0, 1, 2})
            self.assertEqual(len(frames.cache), 2)

    def test_changed_source_pixels_are_rejected(self):
        raw = np.full((10, 12, 3), 100, np.uint16)
        frames = NativeFrames('/unused', manifest_for(raw))
        with patch('probes.export_native_donor_support.load16', return_value=raw + 1):
            with self.assertRaises(ValueError):
                frames[0]

    def test_lazy_frames_equal_array_witnesses_and_all_neighbors_are_verified(self):
        raw = np.full((32, 40, 3), 12850, np.uint16)
        manifest = manifest_for(raw, 5)
        lazy = NativeFrames('/unused', manifest)
        array = np.repeat((raw.astype(np.float32) / 257)[None], 5, axis=0)
        camera = np.repeat(np.eye(3)[None], 5, axis=0)
        excluded = np.zeros(array.shape[:3], bool)
        with patch('probes.export_native_donor_support.load16', side_effect=lambda _:raw.copy()):
            a, _ = collect_native_support(lazy, camera, excluded)
        b, _ = collect_native_support(array, camera, excluded)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(lazy.verified, set(range(5)))

    def test_invalid_manifest_and_indices_are_rejected(self):
        with self.assertRaises(ValueError):
            NativeFrames('/unused', [])
        raw = np.zeros((10, 12, 3), np.uint16)
        frames = NativeFrames('/unused', manifest_for(raw))
        for index in (-1, 3, .5):
            with self.assertRaises(IndexError):
                frames[index]


if __name__ == '__main__':
    unittest.main()
