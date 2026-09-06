"""Independent placement, exposure, and visible-unknown renderer controls."""
import unittest

import numpy as np

from cadence.cels import CelDrawing, CelLayer, CelSceneRenderer, TransformTrack


def translation(x=0, y=0):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def constant(matrix=None):
    matrix = translation() if matrix is None else matrix
    return TransformTrack([0, 4], [matrix, matrix])


def opaque(color, shape, *, known=None, to_local=None):
    pixels = np.broadcast_to(np.asarray(color, np.float32), (*shape, 3)).copy()
    return CelDrawing(pixels, np.ones(shape, np.float32), known=known, to_local=to_local)


def backdrop(shape=(32, 48)):
    return CelLayer('backdrop', [opaque([11, 29, 47], shape)], [0], [0],
                    constant(), space='screen')


class CelIndependentAuditTests(unittest.TestCase):
    def test_noncommuting_camera_placement_registration_order(self):
        camera = np.array([[0, -2, 60], [2, 0, 30], [0, 0, 1]], np.float64)
        placement = np.array([[0, 1, 8], [-1, 0, 10], [0, 0, 1]], np.float64)
        drawing = opaque([191, 63, 127], (3, 3), to_local=translation(-2, -1))
        world = CelLayer('world', [drawing], [0], [0], constant(placement))
        screen = CelLayer('screen', [drawing], [0], [0], constant(placement), space='screen')
        frame = CelSceneRenderer((96, 96), constant(camera),
                                 [backdrop((96, 96)), world, screen]).render(1)
        expected_world = np.array([[2, 0, 36], [0, 2, 44], [0, 0, 1]], np.float64)
        expected_screen = np.array([[0, 1, 7], [-1, 0, 12], [0, 0, 1]], np.float64)
        np.testing.assert_allclose(frame.transforms[1], expected_world, atol=1e-12)
        np.testing.assert_allclose(frame.transforms[2], expected_screen, atol=1e-12)
        np.testing.assert_array_equal(frame.image[46, 38], [191, 63, 127])
        np.testing.assert_array_equal(frame.image[11, 8], [191, 63, 127])

    def test_repeated_exposures_do_not_insert_pose_keys(self):
        drawing = opaque([197, 71, 23], (3, 3))
        sparse = TransformTrack([0, 2, 4], [translation(x, 8) for x in (4, 12, 20)])
        dense = TransformTrack([0, 1, 2, 3, 4],
                               [translation(x, 8) for x in (4, 4, 12, 12, 20)])
        renderers = []
        for motion in (sparse, dense):
            actor = CelLayer('actor', [drawing], [0, 1, 2, 3, 4], [0] * 5,
                             motion, space='screen')
            renderers.append(CelSceneRenderer((32, 48), constant(), [backdrop(), actor]))
        for time, sparse_x, dense_x in ((1, 8, 4), (3, 16, 12)):
            smooth, observed = [renderer.render(time) for renderer in renderers]
            self.assertEqual(smooth.transforms[1][0, 2], sparse_x)
            self.assertEqual(observed.transforms[1][0, 2], dense_x)
            self.assertEqual(smooth.drawing_indices, observed.drawing_indices)
            np.testing.assert_array_equal(smooth.image[8:11, sparse_x:sparse_x + 3],
                                          drawing.premultiplied)
            np.testing.assert_array_equal(observed.image[8:11, dense_x:dense_x + 3],
                                          drawing.premultiplied)
            self.assertFalse(np.array_equal(smooth.image, observed.image))

    def test_art_exposure_boundary_does_not_restart_placement(self):
        motion = TransformTrack([0, 4], [translation(2, 8), translation(18, 8)])
        drawings = [opaque(color, (3, 3)) for color in ([210, 40, 20], [20, 40, 210])]
        actor = CelLayer('actor', drawings, [0, 1.5], [0, 1], motion, space='screen')
        renderer = CelSceneRenderer((32, 48), constant(), [backdrop(), actor])
        before = renderer.render(1.25)
        boundary = renderer.render(1.5)
        after = renderer.render(1.75)
        self.assertEqual([frame.transforms[1][0, 2] for frame in (before, boundary, after)],
                         [7, 8, 9])
        self.assertEqual([frame.drawing_indices[1] for frame in (before, boundary, after)],
                         [0, 1, 1])
        for frame, x, drawing in ((before, 7, drawings[0]), (boundary, 8, drawings[1]),
                                  (after, 9, drawings[1])):
            np.testing.assert_array_equal(frame.image[8:11, x:x + 3], drawing.premultiplied)

    def test_unknown_background_placeholder_cannot_affect_occluded_output(self):
        known = np.ones((32, 48), bool)
        known[8, 9] = False
        results = []
        front = CelLayer('front', [opaque([201, 99, 17], (3, 3))], [0], [0],
                         constant(translation(8, 7)), space='screen')
        for placeholder in (0, 255):
            pixels = np.full((32, 48, 3), 41, np.float32)
            pixels[~known] = placeholder
            plate = CelDrawing(pixels, np.ones(known.shape, np.float32), known=known)
            back = CelLayer('back', [plate], [0], [0], constant(), space='screen')
            frame = CelSceneRenderer(known.shape, constant(), [back, front]).render(1)
            self.assertTrue(frame.known.all())
            results.append(frame.image)
        np.testing.assert_array_equal(*results)

    def test_fractional_opacity_cannot_hide_unknown_background(self):
        known = np.ones((32, 48), bool)
        known[8, 8] = False
        back = CelLayer('back', [opaque([41, 41, 41], known.shape, known=known)],
                        [0], [0], constant(), space='screen')
        front = CelLayer('front', [opaque([201, 99, 17], (1, 1))], [0], [0],
                         TransformTrack([0, 4], [translation(8, 8), translation(8.125, 8)]),
                         space='screen')
        renderer = CelSceneRenderer(known.shape, constant(), [back, front])
        self.assertTrue(renderer.render(0).known.all())
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            renderer.render(1)
        self.assertFalse(renderer.render(1, require_complete=False).known[8, 8])

    def test_unknown_foreground_invalidates_entire_nonzero_linear_footprint(self):
        known = np.ones((3, 3), bool)
        known[1, 1] = False
        front = CelLayer('front', [opaque([210, 80, 30], known.shape, known=known)],
                         [0], [0], constant(translation(8.5, 7.5)), space='screen')
        renderer = CelSceneRenderer((32, 48), constant(), [backdrop(), front])
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            renderer.render(1)
        frame = renderer.render(1, require_complete=False)
        expected = np.ones((32, 48), bool)
        expected[8:10, 9:11] = False
        np.testing.assert_array_equal(frame.known, expected)

    def test_unknown_alpha_zero_placeholder_is_not_confirmed_transparency(self):
        drawing = CelDrawing(np.zeros((1, 1, 3), np.float32), np.zeros((1, 1), np.float32),
                             known=np.zeros((1, 1), bool))
        front = CelLayer('front', [drawing], [0], [0], constant(translation(8, 9)), space='screen')
        renderer = CelSceneRenderer((32, 48), constant(), [backdrop(), front])
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            renderer.render(1)
        self.assertFalse(renderer.render(1, require_complete=False).known[9, 8])

    def test_transparent_extent_does_not_certify_uncovered_output_canvas(self):
        actor = CelLayer('actor', [opaque([210, 80, 30], (3, 3))], [0], [0],
                         constant(translation(8, 9)), space='screen')
        renderer = CelSceneRenderer((32, 48), constant(), [actor])
        with self.assertRaisesRegex(ValueError, 'unobserved'):
            renderer.render(1)
        frame = renderer.render(1, require_complete=False)
        expected = np.zeros((32, 48), bool)
        expected[9:12, 8:11] = True
        np.testing.assert_array_equal(frame.known, expected)


if __name__ == '__main__':
    unittest.main()
