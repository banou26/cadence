"""Fixed native placement views retain artwork and expose, rather than hide, scope."""
import unittest

import cv2
import numpy as np

from cadence.placement import placement_track
from probes.render_placement_crops import comparison_panel, corrected_exposure, fixed_crop


class PlacementCropTests(unittest.TestCase):
    def setUp(self):
        self.group = placement_track([1, 4], [dict(status='local_reference_supported', translation_xy=[-6, 0])])
        self.images = {index:np.zeros((16, 32, 3), np.uint16) for index in (1, 2, 3, 4)}
        self.images[1][4:10, 12:18] = np.asarray([70, 120, 180], np.uint16) * 257
        self.images[2][:] = 65535
        self.images[3][:] = 65535
        self.images[4][4:10, 6:12] = np.asarray([180, 70, 120], np.uint16) * 257

    def test_original_duplicate_timestamp_moves_first_drawing_without_using_later_rgb(self):
        before = {key:values.copy() for key, values in self.images.items()}
        pixels, valid, record = corrected_exposure(self.images, self.group, 2)
        self.assertEqual(record['donor'], 1)
        np.testing.assert_array_equal(record['transform'], [[1, 0, -2], [0, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(pixels[4:10, 10:16], np.broadcast_to([70, 120, 180], (6, 6, 3)))
        self.assertFalse(valid[:, -2:].any())
        for key in before:
            np.testing.assert_array_equal(self.images[key], before[key])

    def test_redraw_endpoint_uses_registered_new_art_without_crossfade(self):
        pixels, _, record = corrected_exposure(self.images, self.group, 4)
        self.assertEqual(record['donor'], 4)
        np.testing.assert_array_equal(record['transform'], np.eye(3))
        np.testing.assert_array_equal(pixels, self.images[4] // 257)

    def test_fractional_native_render_matches_one_raw_forward_warp(self):
        pixels, valid, record = corrected_exposure(self.images, self.group, 1.25)
        matrix = np.asarray(record['transform'])
        expected = cv2.warpAffine(self.images[1].astype(np.float32) / 257, matrix[:2], (32, 16),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        expected[~valid] = 0
        np.testing.assert_array_equal(pixels, np.clip(np.rint(expected), 0, 255).astype(np.uint8))

    def test_unknown_interval_is_not_rendered(self):
        unknown = placement_track([1, 4], [dict(status='unsupported')])
        with self.assertRaises(ValueError):
            corrected_exposure(self.images, unknown, 2)

    def test_fixed_crops_and_panel_do_not_resize_or_track_the_feature(self):
        image = np.random.default_rng(12).integers(0, 256, (20, 30, 3), dtype=np.uint8)
        region = (5, 4, 18, 12)
        crop = fixed_crop(image, region)
        np.testing.assert_array_equal(crop, image[4:16, 5:23])
        views = [[crop, crop, crop], [crop, crop, crop]]
        panel = comparison_panel(views, 2., 5)
        self.assertEqual(panel.shape, (78 + 2 * 40, 54, 3))
        for row in range(2):
            top = 78 + row * 40 + 28
            for column in range(3):
                np.testing.assert_array_equal(panel[top:top + 12, column * 18:(column + 1) * 18], crop)

    def test_invalid_fixed_crop_is_rejected(self):
        with self.assertRaises(ValueError):
            fixed_crop(np.zeros((20, 30, 3)), (20, 10, 20, 15))


if __name__ == '__main__':
    unittest.main()
