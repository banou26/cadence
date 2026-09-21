import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from plate_alpha import checkerboard, mark_missing, over_state, read_plate, sample_plate, transparent_plate


class PlateAlphaTests(unittest.TestCase):
    def test_unknown_and_unmeasured_contested_only_are_transparent(self):
        plate = np.arange(15, dtype=np.uint16).reshape(1, 5, 3) + 1001
        original = plate.copy()
        contested = np.array([[True, True, True, True, False]])
        counts = np.array([[0, -1, 3, 20, 0]], np.int32)
        rgba, unknown = transparent_plate(plate, contested, counts)
        np.testing.assert_array_equal(rgba[..., 3], [[0, 0, 65535, 65535, 65535]])
        np.testing.assert_array_equal(rgba[unknown], 0)
        np.testing.assert_array_equal(rgba[..., :3][~unknown], plate[~unknown])
        np.testing.assert_array_equal(plate, original)

    def test_transparent_hidden_rgb_does_not_bleed_when_resampled(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'plate.png'
            plate = np.array([[[65535, 65535, 65535, 0], [25700, 12850, 0, 65535]]], np.uint16)
            cv2.imwrite(str(path), plate)
            color, alpha = sample_plate(*read_plate(path), .5, 0, 1, 1)
            np.testing.assert_array_equal(alpha, [[.5]])
            np.testing.assert_array_equal(color, [[[50, 25, 0]]])
            np.testing.assert_array_equal(checkerboard(color, alpha), [[[130, 105, 80]]])

    def test_opaque_state_restores_coverage_and_partial_alpha_does_not(self):
        color, alpha = np.zeros((1, 2, 3), np.float32), np.zeros((1, 2), np.float32)
        state = np.array([[[1, 2, 3, 255], [10, 20, 30, 128], [40, 50, 60, 255]]], np.uint8)
        over_state(color, alpha, state, -1, 0)
        np.testing.assert_allclose(alpha, [[128/255, 1]])
        np.testing.assert_allclose(color[0, 0], np.array([10, 20, 30]) * (128/255))
        np.testing.assert_array_equal(color[0, 1], [40, 50, 60])

    def test_plate_exterior_has_no_data_and_border_taps_have_fractional_coverage(self):
        rgb = np.full((2, 2, 3), 40, np.float32)
        opacity = np.ones((2, 2), np.float32)
        color, alpha = sample_plate(rgb, opacity, 20, 0, 1, 1)
        np.testing.assert_array_equal(color, 0)
        np.testing.assert_array_equal(alpha, 0)
        color, alpha = sample_plate(rgb, opacity, -.5, 0, 1, 2)
        np.testing.assert_array_equal(alpha, [[.5, 1]])
        np.testing.assert_array_equal(color, [[[20, 20, 20], [40, 40, 40]]])

    def test_publish_exact_png_and_unchanged_drawings_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plate = np.full((2, 3, 3), 23456, np.uint16)
            cv2.imwrite(str(root / 'plate.png'), plate)
            scene = dict(frames=1, plate=dict(file='plate.png', at=[[0, 0]]), layers=[])
            raw = json.dumps(scene).encode()
            (root / 'layers.json').write_bytes(raw)
            (root / 'drawing.png').write_bytes(b'unchanged sentinel')
            counts = np.array([[0, 2, 11], [-1, 0, 30]], np.int32)
            np.savez_compressed(root / 'plate-evidence.npz', contested=np.ones((2, 3), bool),
                                clear_seen=counts, spots=np.zeros((1, 2)))
            report = mark_missing(root)
            self.assertEqual(report['transparent_pixels'], 3)
            self.assertEqual(report['zero_clear_pixels'], 2)
            self.assertEqual(report['unmeasured_contested_pixels'], 1)
            self.assertEqual((root / 'layers.json').read_bytes(), raw)
            self.assertEqual((root / 'drawing.png').read_bytes(), b'unchanged sentinel')
            image = cv2.imread(str(root / 'plate.png'), cv2.IMREAD_UNCHANGED)
            self.assertEqual(image.dtype, np.uint16)
            self.assertEqual(image.shape, (2, 3, 4))
            np.testing.assert_array_equal(image[..., :3][counts > 0], plate[counts > 0])
            mark_missing(root)
            np.testing.assert_array_equal(cv2.imread(str(root / 'plate.png'), -1), image)


if __name__ == '__main__':
    unittest.main()
