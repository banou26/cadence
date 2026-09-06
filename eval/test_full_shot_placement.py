import unittest
import numpy as np

from cadence.full_shot_placement import complete_reference_track, placement_delta


def witness(shift, held=True):
    return dict(status='local_reference_supported', translation_xy=list(shift), held_art=held)


class FullShotPlacementTests(unittest.TestCase):
    def test_actual_held_donor_offsets_are_registered(self):
        rows = [witness((.3, -.2)), witness((-.3, .2)), witness((-6, 0), False)]
        track = complete_reference_track(rows, fallback_velocity=np.zeros((3, 2)))
        np.testing.assert_allclose(track['observed_position_xy'][1], [.3, -.2])
        for donor in range(3):
            np.testing.assert_allclose(track['observed_position_xy'][donor] +
                placement_delta(track, 1.5, donor), [-3, 0], atol=1e-8)

    def test_unknown_is_completed_but_remains_assumed(self):
        rows = [witness((0, 0)), dict(status='unsupported', held_art=False),
                witness((0, 0)), witness((-8, 2), False)]
        track = complete_reference_track(rows, fallback_velocity=np.zeros((4, 2)))
        np.testing.assert_allclose(track['interval_translation_xy'][1], [-8, 2])
        self.assertTrue(track['registration_assumed'][2])
        self.assertFalse(track['observed_position_known'][2])
        self.assertTrue(track['contains_assumptions'])

    def test_missing_evidence_uses_explicit_prior_not_silent_freeze(self):
        track = complete_reference_track([dict(status='unsupported', held_art=False)] * 3,
                                          fallback_velocity=np.tile([-4, 1], (3, 1)))
        np.testing.assert_allclose(track['observed_position_xy'][-1], [-12, 3])
        self.assertEqual(track['interval_provenance'], ['assumed_declared_fallback_velocity']*3)

    def test_fixed_first_keys_preserved_and_extension_aligned(self):
        rows = [witness((-3, 0), False)] * 5
        fixed = np.full((6, 2), np.nan)
        fixed[1:3] = [[8, 1], [5, 1]]
        track = complete_reference_track(rows, fallback_velocity=np.zeros((5,2)),
                                         fixed_observed=fixed, fixed_desired=fixed,
                                         fixed_known=np.array([False, True, True, False, False, False]))
        np.testing.assert_array_equal(track['observed_position_xy'][1:3], fixed[1:3])
        np.testing.assert_array_equal(track['desired_position_xy'][1:3], fixed[1:3])
        np.testing.assert_allclose(track['observed_position_xy'][-1], [-4, 1])
        self.assertFalse(track['registration_assumed'][1])

    def test_no_source_timestamp_bypass(self):
        track = complete_reference_track([witness((0,0)),witness((0,0)),witness((-9,0),False)],
                                         fallback_velocity=np.zeros((3,2)))
        np.testing.assert_allclose(placement_delta(track, 1., 1), [-3,0])

    def test_sparse_fixed_anchors_keep_inner_source_jitter(self):
        rows = [witness((2,0),False),witness((.3,0)),witness((-.3,0)),witness((-6,0),False)]
        fixed = np.full((5,2),np.nan)
        fixed[1],fixed[4] = [0,0],[-6,0]
        track = complete_reference_track(rows,fallback_velocity=np.zeros((4,2)),fixed_observed=fixed)
        np.testing.assert_allclose(track['observed_position_xy'][:,0],[-2,0,.3,0,-6],atol=1e-12)

    def test_drawing_clock_is_separate_from_source_registration(self):
        track = complete_reference_track([witness((.2,0)),witness((.1,0)),witness((-3,0),False)],
                                         fallback_velocity=np.zeros((3,2)))
        np.testing.assert_array_equal(track['drawing_source_indices'], [0,0,0,3])
        self.assertNotEqual(track['source_to_drawing'][0,0,2], track['source_to_drawing'][1,0,2])

    def test_invalid_fallback_rejected(self):
        with self.assertRaises(ValueError):
            complete_reference_track([witness((0,0))], fallback_velocity=[[np.nan,0]])

    def test_single_source_track(self):
        track = complete_reference_track([], fallback_velocity=np.empty((0,2)))
        np.testing.assert_array_equal(placement_delta(track, 0, 0), [0,0])

    def test_complete_hundred_frame_pan_has_no_donor_reset(self):
        observed = np.zeros((100,2))
        observed[:,0] = -36*(np.arange(100)//3) + np.tile([0,.2,-.1],34)[:100]
        rows = [witness(observed[i+1]-observed[i],(i+1)%3!=0) for i in range(99)]
        track = complete_reference_track(rows,fallback_velocity=np.tile([-12,0],(99,1)))
        times = np.arange(248)*(24000/1001)/60
        rendered = np.stack([observed[int(t)] + placement_delta(track,t,int(t)) for t in times])
        self.assertTrue((np.diff(rendered[:,0])<0).all())
        np.testing.assert_allclose(rendered[:,0],-12*times,atol=1e-10)


if __name__ == '__main__':
    unittest.main()
