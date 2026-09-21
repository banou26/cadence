import unittest

import numpy as np

from source_joint_sampling import joint_sample


def texture(colors, alpha):
    colors = np.asarray(colors, np.uint16)
    alpha = np.asarray(alpha, np.uint16)
    return np.concatenate((colors * 257, (alpha * 257)[..., None]), axis=2)


class JointSamplingTests(unittest.TestCase):
    def complement(self):
        plate = texture([[[10, 20, 200], [10, 20, 200]]], [[0, 255]])
        drawing = texture([[[200, 40, 20], [200, 40, 20]]], [[255, 0]])
        return plate, drawing

    def test_shared_grid_binary_complements_do_not_create_false_hole(self):
        plate, drawing = self.complement()
        result = joint_sample(np.array([[1, 0]]), plate, (.5, 0), [(drawing, (.5, 0))])
        np.testing.assert_array_equal(result.opacity, [1.])
        np.testing.assert_array_equal(result.color, [[105., 30., 110.]])
        self.assertTrue(result.fully_observed[0])
        self.assertTrue(result.source_rectangle_whole.all())
        # The separated-filter formula loses one quarter of the covered pixel.
        self.assertEqual(.5 + .5 * (1-.5), .75)
        self.assertEqual(result.subcell_count, 2)

    def test_same_grid_two_axis_complements_preserve_coverage_and_source_color(self):
        rgb = np.array([[[12, 24, 36], [72, 84, 96]], [[132, 144, 156], [192, 204, 216]]])
        mask = np.array([[255, 0], [0, 255]])
        plate, drawing = texture(rgb, 255-mask), texture(rgb, mask)
        result = joint_sample(np.array([[1, 1]]), plate, (.5, .5), [(drawing, (.5, .5))])
        np.testing.assert_array_equal(result.color[0], rgb.mean(axis=(0, 1)))
        self.assertEqual(result.opacity[0], 1)
        self.assertTrue(result.fully_observed[0])
        self.assertEqual(result.subcell_count, 4)

    def test_known_flat_background_and_fractional_foreground_matches_expected_blend(self):
        plate = texture(np.full((4, 4, 3), [10, 30, 50]), np.full((4, 4), 255))
        drawing = texture([[[210, 130, 70]]], [[255]])
        result = joint_sample(np.array([[0, 0]]), plate, (-1, -1), [(drawing, (.5, 0))])
        np.testing.assert_array_equal(result.color, [[110., 80., 60.]])
        self.assertEqual(result.opacity[0], 1)
        self.assertTrue(result.fully_observed[0])
        np.testing.assert_array_equal(result.source_rectangle_coverage, [[1., .5]])
        np.testing.assert_array_equal(result.source_rectangle_whole, [[True, False]])

    def test_different_motion_can_create_genuine_unobserved_gap(self):
        plate, drawing = self.complement()
        result = joint_sample(np.array([[1, 0]]), plate, (.5, 0), [(drawing, (.25, 0))])
        self.assertEqual(result.opacity[0], .75)
        np.testing.assert_array_equal(result.color, [[55., 20., 105.]])
        self.assertFalse(result.fully_observed[0])
        self.assertTrue(result.source_rectangle_whole.all())
        self.assertEqual(result.subcell_count, 3)

    def test_different_motion_overlap_covers_background_once(self):
        plate, drawing = self.complement()
        result = joint_sample(np.array([[1, 0]]), plate, (.25, 0), [(drawing, (.5, 0))])
        self.assertEqual(result.opacity[0], 1)
        np.testing.assert_array_equal(result.color, [[105., 30., 110.]])
        self.assertTrue(result.fully_observed[0])

    def test_painter_order_is_applied_inside_subcells_not_to_average_masks(self):
        plate = np.zeros((4, 4, 4), np.uint16)
        red, green = texture([[[0, 0, 200]]], [[255]]), texture([[[0, 200, 0]]], [[255]])
        first = joint_sample(np.array([[0, 0]]), plate, (-1, -1), [(red, (-.25, 0)), (green, (.25, 0))])
        second = joint_sample(np.array([[0, 0]]), plate, (-1, -1), [(green, (.25, 0)), (red, (-.25, 0))])
        np.testing.assert_array_equal(first.color, [[0, 150, 50]])
        np.testing.assert_array_equal(second.color, [[0, 50, 150]])
        self.assertTrue(first.fully_observed[0] and second.fully_observed[0])

    def test_integer_path_preserves_exact_source_codes_and_hidden_color_never_leaks(self):
        rng = np.random.default_rng(81)
        plate = rng.integers(0, 65536, (3, 4, 4), dtype=np.uint16)
        plate[..., 3] = 65535
        drawing = rng.integers(0, 65536, (2, 2, 4), dtype=np.uint16)
        drawing[..., 3] = [[65535, 0], [0, 65535]]
        points = np.array([[0, 0], [1, 1], [2, 1], [1, 2], [2, 2], [3, 2]])
        result = joint_sample(points, plate, (0, 0), [(drawing, (1, 1))])
        expected = plate[points[:, 1], points[:, 0], :3].astype(np.float64)/257.
        expected[1] = drawing[0, 0, :3].astype(np.float64)/257.
        expected[4] = drawing[1, 1, :3].astype(np.float64)/257.
        np.testing.assert_array_equal(result.color, expected)
        np.testing.assert_array_equal(result.opacity, np.ones(len(points)))
        self.assertEqual(result.subcell_count, 1)

    def test_outside_texture_is_not_clamped_or_made_opaque(self):
        plate = texture([[[90, 60, 30]]], [[255]])
        result = joint_sample(np.array([[-1, 0], [0, 0], [1, 0], [0, -1]]), plate, (.5, 0), [])
        np.testing.assert_array_equal(result.opacity, [0, .5, .5, 0])
        np.testing.assert_array_equal(result.color, [[0, 0, 0], [45, 30, 15], [45, 30, 15], [0, 0, 0]])
        self.assertFalse(result.fully_observed.any())
        np.testing.assert_array_equal(result.source_rectangle_coverage[:, 0], result.opacity)

    def test_fully_unobserved_cells_stay_unknown_despite_hidden_rgb(self):
        plate = texture(np.full((2, 2, 3), 255), np.zeros((2, 2)))
        drawing = texture(np.full((2, 2, 3), 123), np.zeros((2, 2)))
        result = joint_sample(np.array([[0, 0], [1, 1]]), plate, (.125, -.375), [(drawing, (-.625, .375))])
        self.assertTrue((result.color == 0).all())
        self.assertTrue((result.opacity == 0).all())
        self.assertFalse(result.fully_observed.any())

    def test_tiny_source_boundary_loss_cannot_round_up_to_strict_observation(self):
        plate = np.full((1, 1, 4), 65535, np.uint16)
        for origin in ((1e-20, 0), (-1e-20, 0), (1e-200, -1e-200)):
            result = joint_sample(np.array([[0, 0]]), plate, origin, [])
            self.assertEqual(result.opacity[0], 1.)
            self.assertFalse(result.fully_observed[0])
            self.assertFalse(result.source_rectangle_whole[0, 0])

    def test_fractional_input_alpha_remains_a_matte_not_binary_observation(self):
        plate = np.zeros((1, 1, 4), np.uint16)
        drawing = np.array([[[2570, 5140, 7710, 32768]]], np.uint16)
        result = joint_sample(np.array([[0, 0]]), plate, (0, 0), [(drawing, (0, 0))])
        alpha = 32768/65535.
        self.assertEqual(result.opacity[0], alpha)
        np.testing.assert_array_equal(result.color, [[10*alpha, 20*alpha, 30*alpha]])
        self.assertFalse(result.fully_observed[0])

    def test_random_quarter_pixel_origins_match_independent_dense_quadrature(self):
        rng = np.random.default_rng(19)
        images = [rng.integers(0, 65536, (4, 5, 4), dtype=np.uint16) for _ in range(3)]
        for image in images:
            image[..., 3] = (image[..., 3] > 32768).astype(np.uint16)*65535
        origins = [(-.25, .5), (.75, -.5), (-.5, -.25)]
        points = np.array([[0, 0], [1, 1], [2, 2], [3, 2], [-1, 0], [5, 4]])
        result = joint_sample(points, images[0], origins[0], list(zip(images[1:], origins[1:])))
        expected_color, expected_alpha = [], []
        for x, y in points:
            colors, coverages = [], []
            for dx in (-.375, -.125, .125, .375):
                for dy in (-.375, -.125, .125, .375):
                    color, alpha = np.zeros(3), 0.
                    for image, origin in zip(images, origins):
                        sx, sy = int(np.floor(x+dx-origin[0]+.5)), int(np.floor(y+dy-origin[1]+.5))
                        if 0 <= sx < image.shape[1] and 0 <= sy < image.shape[0]:
                            a = image[sy, sx, 3]/65535.
                            color = image[sy, sx, :3].astype(np.float64)/257.*a + color*(1-a)
                            alpha = a+alpha*(1-a)
                    colors.append(color)
                    coverages.append(alpha)
            expected_color.append(np.mean(colors, axis=0))
            expected_alpha.append(np.mean(coverages))
        np.testing.assert_allclose(result.color, expected_color, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(result.opacity, expected_alpha)
        np.testing.assert_array_equal(result.fully_observed, np.array(expected_alpha) == 1)

    def test_inputs_immutable_valid_color_bounds_and_empty_query_shape(self):
        plate, drawing = self.complement()
        saved = [image.copy() for image in (plate, drawing)]
        result = joint_sample(np.array([[0, 0], [1, 0], [2, 0]]), plate, (.123, .456), [(drawing, (-.321, -.654))])
        self.assertEqual(result.color.dtype, np.float64)
        self.assertEqual(result.opacity.dtype, np.float64)
        self.assertTrue((result.color >= 0).all())
        self.assertTrue((result.color <= 255*result.opacity[:, None]+1e-12).all())
        for image, before in zip((plate, drawing), saved):
            np.testing.assert_array_equal(image, before)
        empty = joint_sample(np.empty((0, 2), np.int64), plate, (0, 0), [])
        self.assertEqual(empty.color.shape, (0, 3))
        self.assertEqual(empty.source_rectangle_coverage.shape, (0, 1))

    def test_invalid_inputs_refuse_without_coordinate_wrap_or_implicit_cast(self):
        plate, drawing = self.complement()
        for points in (None, np.zeros((1, 2), np.float64), np.zeros((1, 3), np.int64),
                       np.array([[2**63, 0]], np.uint64), np.zeros((1, 2), bool)):
            with self.assertRaises(ValueError):
                joint_sample(points, plate, (0, 0), [])
        for origin in ((True, 0), (np.inf, 0), (0, np.nan), (2**40, 0), (0,), None, np.array(0)):
            with self.assertRaises(ValueError):
                joint_sample(np.array([[0, 0]]), plate, origin, [])
        for image in (None, plate.astype(np.uint8), plate[..., :3], plate[:0]):
            with self.assertRaises(ValueError):
                joint_sample(np.array([[0, 0]]), image, (0, 0), [])
        for layers in (None, [(drawing,)], [(drawing, (0, 0), 'extra')]):
            with self.assertRaises(ValueError):
                joint_sample(np.array([[0, 0]]), plate, (0, 0), layers)


if __name__ == '__main__':
    unittest.main()
