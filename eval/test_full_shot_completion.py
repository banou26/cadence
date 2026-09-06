import unittest
import numpy as np

from cadence.full_shot_placement import complete_reference_track
from probes.complete_full_shot_head_prior import complete as head_complete
from probes.complete_photometric_holds import complete as hold_complete
from probes.complete_truncated_exposure_prior import complete as truncate_complete
from probes.probe_full_shot_instances import safe


def row(shift=None, *, measured=False, held=False, photo_held=False):
    return dict(status='local_reference_supported' if measured else 'unsupported',
        translation_xy=shift,held_art=held,
        photometry=dict(status='observed_translated_local_hold' if photo_held else 'changed_or_mixed_visible_raster',
                        pixels=4000,p90=1.,median=.3))


def group(rows):
    return safe(dict(name='test_reference',evidence=rows,
        **complete_reference_track(rows,fallback_velocity=np.tile([-6.,0.],(len(rows),1)))))


class FullShotCompletionTests(unittest.TestCase):
    def test_feature_poor_rgb_holds_keep_approximate_source_registration(self):
        g=group([row(),row(photo_held=True),row([.02,-.01],photo_held=True),row()])
        change=hold_complete(g)
        self.assertEqual(len(change['held_registration_priors']),2)
        observed=np.asarray(g['observed_position_xy'])
        np.testing.assert_allclose(observed[2]-observed[1],[0,0])
        np.testing.assert_allclose(observed[3]-observed[2],[.02,-.01],atol=1e-12)
        self.assertFalse(g['interval_measured'][1])
        self.assertTrue(g['registration_assumed'][2])
        self.assertFalse(g['observed_position_known'][2])
        self.assertEqual(g['drawing_source_indices'][1:4],[1,1,1])

    def test_nonzero_unsupported_translation_is_not_near_zero_prior(self):
        g=group([row([8,0],photo_held=True)])
        self.assertIsNone(hold_complete(g))

    def test_measured_feature_shifts_are_never_replaced_by_rgb_prior(self):
        g=group([row([.3,.2],measured=True,held=True,photo_held=True)])
        self.assertIsNone(hold_complete(g))
        np.testing.assert_allclose(g['interval_translation_xy'],[[.3,.2]])

    def test_final_source_can_have_feature_poor_held_prior(self):
        g=group([row(photo_held=True),row(photo_held=True)])
        hold_complete(g)
        np.testing.assert_allclose(g['observed_position_xy'],np.zeros((3,2)))
        self.assertEqual(g['drawing_source_indices'],[0,0,0])

    def test_head_prior_changes_unknown_jumps_not_measured_steps(self):
        g=group([row(),row([.2,0],measured=True,held=True),row(),
                 row([-.1,.1],measured=True,held=True)])
        old_observed=np.asarray(g['observed_position_xy'])
        old_desired=np.asarray(g['desired_position_xy'])
        changes,start=head_complete(g,np.array([[0,0,0],[4,20,4]]),0,3)
        self.assertEqual(len(changes),2)
        np.testing.assert_allclose(np.asarray(g['interval_translation_xy'])[[1,3]],[[.2,0],[-.1,.1]])
        np.testing.assert_allclose((np.asarray(g['desired_position_xy'])-
            np.asarray(g['observed_position_xy']))[start:],(old_desired-old_observed)[start:],atol=1e-12)

    def test_first_partial_exposure_is_registration_not_velocity(self):
        g=group([row([-60,0],measured=True),row([0,0],measured=True,held=True),
            row([0,0],measured=True,held=True),row(),row([0,0],measured=True,held=True),
            row([0,0],measured=True,held=True),row([-18,0],measured=True)])
        first=np.asarray(g['observed_position_xy'])[:2].copy()
        change=truncate_complete(g,np.tile([-4.,0.],(7,1)))
        self.assertEqual(len(change['changes']),1)
        np.testing.assert_allclose(g['interval_translation_xy'][3],[-18,0])
        np.testing.assert_array_equal(np.asarray(g['observed_position_xy'])[:2],first)
        np.testing.assert_array_equal(g['interval_translation_xy'][0],[-60,0])

    def test_only_initial_redraw_uses_declared_fallback_afterward(self):
        g=group([row([-60,0],measured=True),row()])
        truncate_complete(g,np.tile([-4.,.2],(2,1)))
        np.testing.assert_allclose(g['interval_translation_xy'][1],[-4,.2])
        self.assertEqual(g['interval_provenance'][1],'assumed_declared_fallback_velocity')

    def test_truncated_completion_preserves_photometric_hold_prior(self):
        g=group([row([-60,0],measured=True),row(photo_held=True),row()])
        hold_complete(g)
        truncate_complete(g,np.tile([-4.,0.],(3,1)))
        np.testing.assert_array_equal(g['interval_translation_xy'][1],[0,0])
        self.assertEqual(g['interval_provenance'][1],'assumed_photometric_near_zero_held_reference')


if __name__=='__main__':
    unittest.main()
