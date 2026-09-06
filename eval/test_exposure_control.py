"""Whole-exposure preview contracts, including its independent-motion failure."""
from fractions import Fraction
import math
import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath
from probes.render_exposure_control import exposure_schedule, relative_transform, render_exposure


def _similarity(x=0., y=0., angle=0., scale=1.):
    a, b = scale * math.cos(angle), scale * math.sin(angle)
    return np.array([[a, -b, x], [b, a, y], [0., 0., 1.]])


def _rgb8(image):
    return np.clip(np.rint(image.astype(np.float32) / 257), 0, 255).astype(np.uint8)


class ExposureScheduleTests(unittest.TestCase):
    def test_fractional_source_rate_schedule_has_no_float_accumulation(self):
        source, output = Fraction(24000, 1001), Fraction(60)
        schedule = exposure_schedule(402, source, output)
        self.assertEqual(len(schedule), math.ceil(Fraction(402) * output / source))
        self.assertTrue(all(isinstance(time, Fraction) for time in schedule))
        self.assertEqual(schedule[1001], Fraction(400))
        for index, time in enumerate(schedule):
            self.assertEqual(time, min(Fraction(index) * source / output, Fraction(401)))

    def test_last_source_exposure_holds_camera_without_extrapolating(self):
        schedule = exposure_schedule(12, Fraction(24000, 1001), Fraction(60))
        self.assertEqual(len(schedule), 31)
        self.assertEqual(schedule[-3:], [Fraction(11)] * 3)
        self.assertLess(schedule[-4], 11)
        self.assertEqual(schedule[0], 0)

    def test_equal_rates_and_single_frame_are_explicit_holds(self):
        self.assertEqual(exposure_schedule(4, Fraction(24), Fraction(24)), list(map(Fraction, range(4))))
        self.assertEqual(exposure_schedule(1, Fraction(24), Fraction(60)), [Fraction(0)] * 3)

    def test_downsampling_still_uses_output_instants_without_invented_intermediate_times(self):
        self.assertEqual(exposure_schedule(5, Fraction(60), Fraction(24)), [Fraction(0), Fraction(5, 2)])

    def test_invalid_count_and_rates_are_rejected(self):
        for count, source, output in ((0, 24, 60), (-1, 24, 60), (3, 0, 60), (3, 24, 0), (3, -24, 60)):
            with self.subTest(count=count, source=source, output=output):
                with self.assertRaises(ValueError):
                    exposure_schedule(count, Fraction(source), Fraction(output))


class ExposureTransformTests(unittest.TestCase):
    def test_registration_order_with_rotation_scale_and_nonidentity_reference(self):
        camera = CameraPath.from_matrices(np.stack([
            _similarity(4, -3, -.2, .9), _similarity(17, -4, .35, 1.1),
            _similarity(29, 8, .85, 1.5)]))
        time = Fraction(3, 2)
        donor, matrix = relative_transform(camera, time)
        self.assertEqual(donor, 1)
        expected = camera.at(float(time)) @ np.linalg.inv(camera.matrices[1])
        np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-12)
        world = np.array([[0., 0., 1.], [12., 19., 1.], [-6., 31., 1.]])
        donor_points = world @ camera.matrices[1].T
        np.testing.assert_allclose(donor_points @ matrix.T, world @ camera.at(float(time)).T,
                                   rtol=0, atol=1e-12)
        wrong_order = np.linalg.inv(camera.matrices[1]) @ camera.at(float(time))
        self.assertGreater(np.max(np.abs(matrix - wrong_order)), 1)

    def test_integer_times_select_their_own_exposure_and_identity_transform(self):
        camera = CameraPath.from_matrices(np.stack([
            _similarity(3, 8, .2, 1.2), _similarity(15, -4, .6, .8), _similarity(-2, 17, -.7, 1.6)]))
        for time in range(3):
            donor, matrix = relative_transform(camera, Fraction(time))
            self.assertEqual(donor, time)
            np.testing.assert_allclose(matrix, np.eye(3), rtol=0, atol=1e-12)

    def test_source_exposure_selection_uses_floor_not_nearest(self):
        camera = CameraPath.from_positions([[0, 0], [4, 0], [8, 0]])
        for time, expected in ((Fraction(9, 10), 0), (Fraction(1), 1), (Fraction(19, 10), 1), (Fraction(2), 2)):
            self.assertEqual(relative_transform(camera, time)[0], expected)

    def test_camera_transform_does_not_extrapolate_outside_supplied_interval(self):
        camera = CameraPath.from_positions([[0, 0], [4, 0]])
        for time in (Fraction(-1, 10), Fraction(11, 10)):
            with self.subTest(time=time):
                with self.assertRaises(ValueError):
                    relative_transform(camera, time)


class ExposureRasterTests(unittest.TestCase):
    def test_identity_rounds_native_rgb16_directly_and_preserves_full_edge_validity(self):
        values = np.array([0, 1, 128, 129, 256, 257, 258, 32767, 32768, 65535], np.uint16)
        image = np.broadcast_to(values[None, :, None], (8, 10, 3)).copy()
        actual, valid = render_exposure(image, np.eye(3))
        np.testing.assert_array_equal(actual, _rgb8(image))
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(valid.dtype, bool)
        self.assertTrue(valid.all())

    def test_subpixel_resampling_happens_before_rgb8_quantization(self):
        image = np.full((8, 10, 3), 126, np.uint16)
        image[:, 1::2] = 383
        matrix = _similarity(.5)
        actual, valid = render_exposure(image, matrix)
        expected_float = cv2.warpAffine(image.astype(np.float32) / 257, matrix[:2], (10, 8),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        expected = np.clip(np.rint(expected_float), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(actual, expected)
        early_quantized = cv2.warpAffine(_rgb8(image).astype(np.float32), matrix[:2], (10, 8),
                                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        early_quantized = np.rint(early_quantized).astype(np.uint8)
        self.assertTrue(np.any(actual[valid] != early_quantized[valid]))

    def test_integer_translation_uses_black_border_not_reflected_or_future_artwork(self):
        image = np.full((8, 10, 3), 180 * 257, np.uint16)
        image[:, 0] = (5 * 257, 30 * 257, 70 * 257)
        actual, valid = render_exposure(image, _similarity(2))
        np.testing.assert_array_equal(actual[:, 2:], _rgb8(image[:, :-2]))
        self.assertFalse(actual[:, :2].any())
        self.assertFalse(valid[:, :2].any())
        self.assertTrue(valid[:, 2:].all())

    def test_full_bilinear_footprint_rejects_partial_borders_without_eroding_valid_centers(self):
        image = np.full((8, 10, 3), 200 * 257, np.uint16)
        matrix = _similarity(.5, .25)
        actual, valid = render_exposure(image, matrix)
        expected = cv2.warpAffine(np.ones((8, 10), np.float32), matrix[:2], (10, 8),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) == 1
        np.testing.assert_array_equal(valid, expected)
        self.assertFalse(valid[0].any())
        self.assertFalse(valid[:, 0].any())
        self.assertTrue(valid[1:, 1:].all())
        self.assertFalse(actual[~valid].any())
        self.assertTrue((actual[valid] == 200).all())

    def test_distinct_drawings_are_never_blended_or_selected_early(self):
        colors = ((12, 40, 78), (225, 187, 109))
        images = [np.broadcast_to(np.array(color, np.uint16) * 257, (8, 10, 3)).copy() for color in colors]
        camera = CameraPath.from_positions([[0, 0], [0, 0]])
        for time in exposure_schedule(2, Fraction(24), Fraction(60)):
            donor, matrix = relative_transform(camera, time)
            actual, valid = render_exposure(images[donor], matrix)
            expected = colors[0 if time < 1 else 1]
            np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))
            self.assertTrue(valid.all())

    def test_input_pixels_are_not_mutated(self):
        image = np.random.default_rng(13).integers(0, 65536, (8, 10, 3), dtype=np.uint16)
        before = image.copy()
        render_exposure(image, _similarity(.7, -.35))
        np.testing.assert_array_equal(image, before)

    def test_camera_only_control_explicitly_fails_independent_placement(self):
        height, width = 64, 96
        background = np.zeros((height, width, 3), np.uint16)
        background[:, ::7] = 100 * 257

        def observed(time):
            shifted = cv2.warpAffine(background, _similarity(4 * time)[:2], (width, height),
                                     flags=cv2.INTER_LINEAR)
            # Identical flat artwork moves left while the camera moves right.
            left = int(35 - 4 * time)
            shifted[25:35, left:left + 9] = (0, 0, 255 * 257)
            return shifted

        frames = [observed(0), observed(1)]
        camera = CameraPath.from_positions([[0, 0], [4, 0]])
        donor, matrix = relative_transform(camera, Fraction(1, 2))
        candidate, _ = render_exposure(frames[donor], matrix)
        truth = _rgb8(observed(.5))
        candidate_x = np.nonzero(candidate[:, :, 2] == 255)[1].mean()
        true_x = np.nonzero(truth[:, :, 2] == 255)[1].mean()
        self.assertEqual(candidate_x - true_x, 4.)
        donor, matrix = relative_transform(camera, Fraction(1))
        endpoint, _ = render_exposure(frames[donor], matrix)
        np.testing.assert_array_equal(endpoint, _rgb8(frames[1]))


if __name__ == '__main__':
    unittest.main()
