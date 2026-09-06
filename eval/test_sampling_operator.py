"""Independent forward and adjoint checks against installed OpenCV."""
import json
import unittest

import cv2
import numpy as np
from scipy.sparse import isspmatrix_csr

from cadence.sampling_operator import bilinear_operator


def texture(shape, dtype):
    y, x = np.indices(shape)
    return np.stack(((x % 2) * 255, (y % 2) * 255, ((x + 2 * y) % 7 == 0) * 255), axis=2).astype(dtype)


class SamplingOperatorTests(unittest.TestCase):
    def check_warp(self, shape, transform, screen_shape=None, mask=None, dtype=np.float32, tolerance=None):
        screen_shape = shape if screen_shape is None else screen_shape
        image = texture(shape, dtype)
        operator = bilinear_operator(shape, transform, screen_shape, mask, source_dtype=dtype)
        expected = cv2.warpAffine(image, np.asarray(transform, np.float64)[:2], screen_shape[::-1],
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        actual = operator.matrix @ image.reshape(-1, 3)
        selected = expected.reshape(-1, 3)[operator.screen_indices]
        tolerance = (1e-2 if dtype == np.float32 else 1e-10) if tolerance is None else tolerance
        np.testing.assert_allclose(actual, selected, rtol=0, atol=tolerance)
        self.assertTrue(isspmatrix_csr(operator.matrix))
        self.assertTrue(np.all(operator.matrix.data >= 0))
        self.assertTrue(np.all(np.diff(operator.matrix.indptr) <= 4))
        self.assertTrue(np.all((operator.row_support >= 0) & (operator.row_support <= 1)))
        return operator, float(np.max(np.abs(actual - selected))) if actual.size else 0.0

    def test_identity_and_integer_translations(self):
        for dtype in (np.float32, np.float64):
            for dx, dy in ((0, 0), (3, -2), (-4, 5), (50, -30)):
                matrix = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)
                with self.subTest(dtype=dtype, shift=(dx, dy)):
                    operator, error = self.check_warp((23, 41), matrix, (27, 47), dtype=dtype)
                    self.assertEqual(error, 0)
                    self.assertTrue(np.all((operator.row_support == 0) | (operator.row_support == 1)))

    def test_fractional_translations_and_negative_coordinates(self):
        for dtype in (np.float32, np.float64):
            for dx, dy in ((.1, .7), (-.37, -.91), (1 / 64, -1 / 64), (.50049, -.49951), (-22.9, 4.1)):
                with self.subTest(dtype=dtype, shift=(dx, dy)):
                    self.check_warp((29, 37), [[1, 0, dx], [0, 1, dy]], (33, 43), dtype=dtype)

    def test_rotation_scale_and_skew(self):
        transforms = [cv2.getRotationMatrix2D((23, 19), angle, scale)
                      for angle, scale in ((11, 1.08), (-33, .71), (90, 1), (174, 1.3))]
        transforms += [np.array([[1.13, .23, -3.19], [-.07, .83, 7.21]]),
                       np.array([[-.94, .18, 43.1], [.13, 1.07, -2.8]])]
        for dtype in (np.float32, np.float64):
            for matrix in transforms:
                with self.subTest(dtype=dtype, matrix=matrix):
                    self.check_warp((39, 47), matrix, (43, 59), dtype=dtype)

    def test_mask_selects_original_destination_coordinates(self):
        mask = np.zeros((31, 53), bool)
        mask[::3, 1::4] = True
        transform = [[.96, .12, 3.57], [-.21, 1.03, -1.44]]
        for dtype in (np.float32, np.float64):
            full = bilinear_operator((29, 43), transform, mask.shape, source_dtype=dtype)
            selected, _ = self.check_warp((29, 43), transform, mask.shape, mask, dtype)
            np.testing.assert_array_equal(selected.screen_indices, np.flatnonzero(mask))
            self.assertEqual((selected.matrix - full.matrix[selected.screen_indices]).nnz, 0)

    def test_shape_one_and_empty_mask(self):
        for dtype in (np.float32, np.float64):
            for shape in ((1, 1), (1, 23), (19, 1)):
                with self.subTest(dtype=dtype, shape=shape):
                    self.check_warp(shape, [[1, .1, -.21], [.07, 1, .43]], (3, 29), dtype=dtype)
            operator, _ = self.check_warp((4, 7), np.eye(3), (8, 9), np.zeros((8, 9), bool), dtype)
            self.assertEqual(operator.matrix.shape, (0, 28))
            self.assertEqual(operator.matrix.nnz, 0)
            json.dumps(operator.summary(), allow_nan=False)

    def test_adjoint_identity(self):
        rng = np.random.default_rng(181)
        operator = bilinear_operator((31, 41), [[.91, -.12, .9], [.17, 1.04, -3.1]], (29, 47))
        x, y = rng.normal(size=operator.matrix.shape[1]), rng.normal(size=operator.matrix.shape[0])
        self.assertAlmostEqual(float((operator.matrix @ x) @ y), float(x @ (operator.matrix.T @ y)), places=11)

    def test_partition_of_unity_and_incomplete_exterior(self):
        operator = bilinear_operator((5, 7), [[1, 0, .25], [0, 1, .5]], (8, 10), source_dtype=np.float64)
        support = (operator.matrix @ np.ones(35)).reshape(8, 10)
        np.testing.assert_array_equal(support.ravel(), operator.row_support)
        self.assertEqual(support[0, 0], .375)
        self.assertEqual(support[2, 2], 1)
        self.assertEqual(support[7, 9], 0)
        np.testing.assert_array_equal(operator.row_support,
                                       cv2.warpAffine(np.ones((5, 7), np.float64),
                                                      np.array([[1., 0., .25], [0., 1., .5]]), (10, 8)).ravel())

    def test_dtype_distinction_and_legacy_phase_quantization(self):
        transform = np.array([[1., 0., .1], [0., 1., 0.]])
        a = bilinear_operator((1, 9), transform, (1, 9), source_dtype=np.float64)
        np.testing.assert_array_equal(a.matrix.getrow(4).toarray()[0, 3:5], [3 / 32, 29 / 32])
        b = bilinear_operator((1, 9), transform, (1, 9), source_dtype=np.float32)
        if int(cv2.__version__.split('.')[0]) == 5:
            self.assertGreater(np.max(np.abs(a.matrix.toarray() - b.matrix.toarray())), .005)
        self.assertEqual(b.summary()['opencv_version'], cv2.__version__)

    def test_native_coordinate_accuracy_on_thin_high_contrast_art(self):
        shape = (1080, 1920)
        mask = np.zeros(shape, bool)
        mask[::17, ::19] = True
        mask[:2, :] = True
        mask[-2:, :] = True
        mask[:, -4:] = True
        transforms = [cv2.getRotationMatrix2D((960, 540), 8.7, .97),
                      np.array([[1.021, .137, -13.57], [-.071, .991, 11.19]])]
        for dtype in (np.float32, np.float64):
            for matrix in transforms:
                with self.subTest(dtype=dtype, matrix=matrix):
                    self.check_warp(shape, matrix, shape, mask, dtype)

    def test_native_odd_width_scalar_tail(self):
        for width in (1917, 1919, 1921):
            shape = (1080, width)
            mask = np.zeros(shape, bool)
            mask[::31, ::23] = True
            mask[:, -40:] = True
            matrix = cv2.getRotationMatrix2D((width / 2, 540), 8.7, .97)
            with self.subTest(width=width):
                self.check_warp(shape, matrix, shape, mask, np.float32)

    def test_float32_alpha_and_color_share_coordinates(self):
        rng = np.random.default_rng(553)
        shape, screen_shape = (41, 67), (39, 79)
        matrix = np.array([[.89, -.24, 4.39], [.16, 1.13, -2.07]])
        operator = bilinear_operator(shape, matrix, screen_shape)
        for channels in (1, 3, 4):
            image = rng.uniform(0, 255, (*shape, channels)).astype(np.float32)
            expected = cv2.warpAffine(image, matrix, screen_shape[::-1],
                                       borderMode=cv2.BORDER_CONSTANT).reshape(-1, channels)
            actual = operator.matrix @ image.reshape(-1, channels)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-3)

    def test_random_affines_match_independent_cv2(self):
        rng = np.random.default_rng(101)
        for index in range(20):
            linear = np.eye(2) + rng.normal(0, .25, (2, 2))
            matrix = np.column_stack((linear, rng.uniform(-12, 12, 2)))
            for dtype in (np.float32, np.float64):
                with self.subTest(index=index, dtype=dtype):
                    self.check_warp((37, 51), matrix, (43, 67), dtype=dtype)

    def test_unrepresentable_coordinate_transform_fails_explicitly(self):
        for dtype in (np.float32, np.float64):
            with self.assertRaisesRegex(ValueError, 'coordinate'):
                bilinear_operator((3, 4), [[1, 0, 1e20], [0, 1, 0]], (3, 4), source_dtype=dtype)

    def test_invalid_inputs_and_owned_metadata(self):
        for shape in ((0, 2), (1.5, 2), (True, 2), (1,), (1, 2, 3), 4, (32767, 1)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                bilinear_operator(shape, np.eye(3), (3, 4))
        matrices = [np.zeros((2, 3)), np.eye(2), np.full((3, 3), np.nan),
                    [[1, 2, 0], [2, 4, 0]], [[1, 0, 0], [0, 1, 0], [.01, 0, 1]],
                    np.eye(3).astype(complex)]
        for matrix in matrices:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                bilinear_operator((3, 4), matrix, (3, 4))
        for mask in (np.zeros((2, 4), bool), np.zeros((3, 4), np.uint8)):
            with self.assertRaises(ValueError):
                bilinear_operator((3, 4), np.eye(3), (3, 4), mask)
        for dtype in (np.uint8, np.uint16, np.int32, np.complex64):
            with self.assertRaises(ValueError):
                bilinear_operator((3, 4), np.eye(3), (3, 4), source_dtype=dtype)
        transform = np.eye(3)
        operator = bilinear_operator((3, 4), transform, (3, 4))
        transform[0, 2] = 91
        np.testing.assert_array_equal(operator.local_to_screen, np.eye(3))
        for array in (operator.local_to_screen, operator.screen_indices, operator.row_support):
            with self.assertRaises(ValueError):
                array.setflags(write=True)


if __name__ == '__main__':
    unittest.main()
