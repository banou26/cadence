"""Recovery contracts, including failures that must not become transparent holes."""
import cv2
import numpy as np
import unittest

from cadence.drawing_recovery import DrawingObservation, recover_drawing


def observation(source_id=0, *, image=None, opaque=None, transparent=None,
                matrix=None, drawing='a'):
    shape = (8, 12)
    if image is None:
        image = np.full((*shape, 3), 81.125, np.float32)
    return DrawingObservation(source_id, drawing, image,
                              np.eye(3) if matrix is None else matrix,
                              np.ones(shape, bool) if opaque is None else opaque,
                              np.zeros(shape, bool) if transparent is None else transparent)


class DrawingRecoveryTests(unittest.TestCase):
    def test_complementary_views_recover_missing_pixels_without_averaging(self):
        left = np.zeros((8, 12), bool)
        left[:, :7] = True
        right = np.zeros_like(left)
        right[:, 5:] = True
        first = observation(0, opaque=left)
        image = np.full((8, 12, 3), 81.375, np.float32)
        second = observation(1, opaque=right, image=image)
        recovered = recover_drawing([first, second], left.shape, color_tolerance=.3)
        sample = recovered.render(np.eye(3), left.shape)
        np.testing.assert_array_equal(sample.premultiplied[:, :7], first.image[:, :7])
        np.testing.assert_array_equal(sample.premultiplied[:, 7:], second.image[:, 7:])
        assert recovered.observation_count[:, 5:7].min() == 2
        assert np.all(sample.source_ids[:, :7] == 0)
        assert np.all(sample.source_ids[:, 7:] == 1)


    def test_occluded_is_not_transparent_and_unknown_render_refuses(self):
        opaque = np.ones((8, 12), bool)
        opaque[3, 4] = False
        recovered = recover_drawing([observation(opaque=opaque)], opaque.shape, color_tolerance=0)
        with self.assertRaisesRegex(ValueError, 'unknown drawing'):
            recovered.render(np.eye(3), opaque.shape)
        sample = recovered.render(np.eye(3), opaque.shape, require_complete=False)
        assert not sample.known[3, 4]
        assert sample.source_ids[3, 4] == -1


    def test_changed_drawing_cannot_be_silently_merged(self):
        with self.assertRaisesRegex(ValueError, 'one drawing'):
            recover_drawing([observation(), observation(1, drawing='b')], (8, 12), color_tolerance=0)
        changed = observation(1, image=np.full((8, 12, 3), 130, np.float32))
        result = recover_drawing([observation(), changed], (8, 12), color_tolerance=3)
        assert result.conflict.all()
        assert not result.known.any()


    def test_opaque_transparent_conflict_is_not_resolved_by_majority(self):
        transparent = observation(2, opaque=np.zeros((8, 12), bool),
                                  transparent=np.ones((8, 12), bool))
        result = recover_drawing([observation(0), observation(1), transparent], (8, 12), color_tolerance=0)
        assert result.conflict.all()
        assert not result.known.any()


    def test_registration_uses_fixed_coordinates_not_crop_center(self):
        image = np.arange(8 * 12 * 3, dtype=np.float32).reshape(8, 12, 3) / 3
        shift = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]], np.float64)
        shifted = cv2.warpAffine(image, shift[:2], (12, 8))
        mask = np.ones((8, 12), bool)
        mask[:, :2] = False
        result = recover_drawing([observation(0, image=image),
                                  observation(1, image=shifted, matrix=shift, opaque=mask)],
                                 (8, 12), color_tolerance=0)
        assert not result.conflict.any()
        np.testing.assert_array_equal(result.render(np.eye(3), (8, 12)).premultiplied, image)


    def test_grain_and_fractional_values_remain_from_original_donor(self):
        rng = np.random.default_rng(12)
        a = 100 + rng.normal(0, .4, (8, 12, 3)).astype(np.float32)
        b = 100 + rng.normal(0, .4, (8, 12, 3)).astype(np.float32)
        result = recover_drawing([observation(0, image=a), observation(1, image=b)],
                                 (8, 12), color_tolerance=4)
        np.testing.assert_array_equal(result.render(np.eye(3), (8, 12)).premultiplied, a)


    def test_render_samples_source_once_and_carries_alpha_with_it(self):
        opaque = np.zeros((8, 12), bool)
        opaque[2:6, 4] = True
        obs = observation(opaque=opaque, transparent=~opaque)
        result = recover_drawing([obs], (8, 12), color_tolerance=0, outside_known=True)
        shift = np.array([[1, 0, .5], [0, 1, 0], [0, 0, 1]], np.float64)
        sample = result.render(shift, (8, 12), require_complete=False)
        expected = cv2.warpAffine(obs.image * opaque[..., None], shift[:2], (12, 8))
        np.testing.assert_array_equal(sample.premultiplied[sample.known], expected[sample.known])
        np.testing.assert_array_equal(sample.alpha[3, 4:6], [.5, .5])


    def test_unknown_footprint_cannot_leak_neighboring_color(self):
        opaque = np.ones((8, 12), bool)
        opaque[:, 5] = False
        obs = observation(opaque=opaque)
        result = recover_drawing([obs], (8, 12), color_tolerance=0)
        shift = np.array([[1, 0, .5], [0, 1, 0], [0, 0, 1]], np.float64)
        sample = result.render(shift, (8, 12), require_complete=False)
        assert not sample.known[:, 5:7].any()


    def test_sensor_crop_exterior_is_unknown_unless_explicitly_complete(self):
        shift = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]], np.float64)
        result = recover_drawing([observation()], (8, 12), color_tolerance=0)
        sample = result.render(shift, (8, 12), require_complete=False)
        assert not sample.known[:, :2].any()
        result = recover_drawing([observation()], (8, 12), color_tolerance=0, outside_known=True)
        sample = result.render(shift, (8, 12), require_complete=False)
        assert sample.known[:, :2].all()
        assert (sample.alpha[:, :2] == 0).all()


    def test_input_and_recovered_evidence_are_owned_readonly(self):
        image = np.full((8, 12, 3), 100, np.float32)
        obs = observation(image=image)
        image[:] = 50
        assert np.all(obs.image == 100)
        result = recover_drawing([obs], (8, 12), color_tolerance=0)
        for array in (obs.image, obs.opaque, obs.transparent, obs.local_to_screen,
                      result.known, result.conflict, result.donor_index):
            assert not array.flags.writeable


    def test_invalid_color_tolerance_refuses(self):
        for tolerance in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                recover_drawing([observation()], (8, 12), color_tolerance=tolerance)


    def test_duplicate_source_ids_and_singular_registration_refuse(self):
        with self.assertRaises(ValueError):
            recover_drawing([observation(), observation()], (8, 12), color_tolerance=0)
        with self.assertRaises(ValueError):
            observation(matrix=np.zeros((3, 3)))


    def test_minimum_observations_cannot_silently_accept_single_view(self):
        result = recover_drawing([observation()], (8, 12), color_tolerance=0, minimum_observations=2)
        assert not result.known.any()


if __name__ == '__main__':
    unittest.main()
