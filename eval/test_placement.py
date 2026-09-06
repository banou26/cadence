"""Independent placement witnesses and explicit assumptions, never art blending."""
import unittest

import numpy as np

from cadence.cels import CelDrawing, CelLayer, CelSceneRenderer, TransformTrack
from cadence.placement import placement_at, placement_track, source_registration, translation_witness


def supported(shift):
    return dict(status='local_reference_supported', translation_xy=list(shift))


class PlacementTests(unittest.TestCase):
    def test_consensus_uses_correspondences_not_coordinate_origin(self):
        points = np.asarray([(x, y) for y in (0, 20, 40) for x in (0, 20, 40)], float)
        target = points + [-19, 3]
        result = translation_witness(points, target)
        self.assertEqual(result['status'], 'local_reference_supported')
        np.testing.assert_allclose(result['translation_xy'], [-19, 3])
        shifted = translation_witness(points + [500, -70], target + [500, -70])
        self.assertEqual(result, shifted)

    def test_two_competing_parts_do_not_become_one_placement(self):
        points = np.asarray([(x, y) for y in (0, 20, 40) for x in (0, 20, 40)], float)
        first = np.vstack([points, points + 100])
        second = np.vstack([points + [-20, 1], points + [90, 4]])
        result = translation_witness(first, second)
        self.assertEqual(result['status'], 'unsupported')
        self.assertEqual(result['alternative_cluster_points'], 9)

    def test_too_few_or_collinear_points_remain_local_unknown(self):
        first = np.asarray([[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]], float)
        self.assertEqual(translation_witness(first, first - 5)['status'], 'unsupported')
        self.assertEqual(translation_witness(first[:2], first[:2] - 5)['status'], 'unsupported')

    def test_empty_and_invalid_witness_inputs(self):
        result = translation_witness(np.empty((0, 2)), np.empty((0, 2)))
        self.assertIsNone(result['translation_xy'])
        for first, second in [(np.ones((4, 3)), np.ones((4, 3))),
                              (np.ones((4, 2)), np.ones((3, 2))),
                              (np.full((4, 2), np.nan), np.ones((4, 2)))]:
            with self.assertRaises(ValueError):
                translation_witness(first, second)

    def test_unsupported_interval_is_not_silently_filled(self):
        witnesses = [dict(status='unsupported', translation_xy=[-400, 5]), supported([-18, 0])]
        track = placement_track([1, 4, 7], witnesses)
        self.assertFalse(track['complete'])
        self.assertFalse(track['contains_assumptions'])
        self.assertTrue(np.isnan(track['positions_xy'][1:]).all())
        with self.assertRaises(ValueError):
            placement_at(track, 2)

    def test_continuity_is_opt_in_and_ignores_failed_proposal(self):
        witnesses = [dict(status='unsupported', translation_xy=[-400, 5]), supported([-18, 0])]
        track = placement_track([1, 4, 7], witnesses, allow_continuity=True)
        self.assertTrue(track['complete'])
        self.assertTrue(track['contains_assumptions'])
        self.assertEqual(track['interval_provenance'][0], 'assumed_median_measured_velocity')
        np.testing.assert_array_equal(track['positions_xy'], [[0, 0], [-18, 0], [-36, 0]])

    def test_screen_reference_requires_its_own_explicit_option(self):
        witnesses = [dict(status='unsupported')]
        unknown = placement_track([1, 4], witnesses, allow_continuity=True)
        self.assertFalse(unknown['complete'])
        assumed = placement_track([1, 4], witnesses, allow_screen_reference=True)
        self.assertTrue(assumed['contains_assumptions'])
        self.assertEqual(assumed['interval_provenance'], ['assumed_screen_reference'])
        np.testing.assert_array_equal(assumed['positions_xy'], np.zeros((2, 2)))

    def test_motion_changes_at_old_duplicate_source_times(self):
        track = placement_track([1, 4], [supported([-18, 0])])
        for time in (1, 2, 3):
            drawing, registration = source_registration(track, time)
            self.assertEqual(drawing, 0)
            np.testing.assert_array_equal(registration, np.eye(3))
            np.testing.assert_allclose(placement_at(track, time), [-6 * (time - 1), 0])
        drawing, registration = source_registration(track, 4)
        self.assertEqual(drawing, 1)
        np.testing.assert_array_equal(registration[:2, 2], [18, 0])

    def test_motion_endpoint_does_not_create_an_extra_drawing_exposure(self):
        track = placement_track([1, 5, 9, 10],
                                [supported([2, 0]), supported([1, 0]), supported([.1, 0])])
        track['exposure_times'] = track['exposure_times'][:-1]
        index, registration = source_registration(track, 10)
        self.assertEqual(index, 2)
        np.testing.assert_array_equal(registration[:2, 2], [-3, 0])
        np.testing.assert_allclose(placement_at(track, 10), [3.1, 0])

    def test_discrete_drawings_render_rigidly_with_no_source_timestamp_bypass(self):
        shape = (30, 64)
        track = placement_track([1, 4], [supported([-18, 0])])
        matrices = np.repeat(np.eye(3)[None], 2, axis=0)
        matrices[:, :2, 2] = track['positions_xy']
        motion = TransformTrack([1, 4], matrices)
        camera = TransformTrack([1, 4], np.repeat(np.eye(3)[None], 2, axis=0))
        background = CelDrawing(np.full((*shape, 3), 20, np.float32), np.ones(shape, np.float32))
        drawings = []
        originals = []
        for source, x, color in [(1, 40, [0, 200, 0]), (4, 22, [200, 0, 0])]:
            alpha = np.zeros(shape, np.float32)
            alpha[10:15, x:x + 5] = 1
            pixels = alpha[..., None] * np.asarray(color, np.float32)
            originals.append(pixels.copy())
            _, registration = source_registration(track, source)
            drawings.append(CelDrawing(pixels, alpha, to_local=registration))
        renderer = CelSceneRenderer(shape, camera, [
            CelLayer('background', [background], [1], [0], camera, space='screen'),
            CelLayer('drawing', drawings, [1, 4], [0, 1], motion, space='screen')])
        for time, x, index in [(1, 40, 0), (2, 34, 0), (3, 28, 0), (4, 22, 1)]:
            frame = renderer.render(time)
            self.assertEqual(frame.drawing_indices[-1], index)
            np.testing.assert_array_equal(frame.image[10:15, x:x + 5],
                                          np.broadcast_to([0, 200, 0] if index == 0 else [200, 0, 0], (5, 5, 3)))
            self.assertEqual(int(np.count_nonzero((frame.image != 20).any(axis=2))), 25)
        for drawing, original in zip(drawings, originals):
            np.testing.assert_array_equal(drawing.premultiplied, original)

    def test_invalid_times_and_extrapolation_raise(self):
        for times in ([1, 1], [4, 1], [1, float('nan')]):
            with self.assertRaises(ValueError):
                placement_track(times, [supported([0, 0])])
        track = placement_track([1, 4], [supported([-18, 0])])
        for time in (0, 5, float('nan')):
            with self.assertRaises(ValueError):
                placement_at(track, time)
            with self.assertRaises(ValueError):
                source_registration(track, time)


if __name__ == '__main__':
    unittest.main()
