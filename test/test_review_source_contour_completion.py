from copy import deepcopy
import unittest

import numpy as np

from review_source_clear_outline import checked_masks
from review_source_contour_completion import check_control_pair
from review_source_outline import add_fringe


class ContourReviewTests(unittest.TestCase):
    def reports(self):
        before = dict(status='complete_unpromoted_source_clear_outline_control',
                      totals=dict(accepted_pixels=5, proposed_pixels=8))
        after = dict(status='complete_unpromoted_source_contour_completion', totals=dict(prior_pixels=5),
                     scope=dict(method='ridge', prior_fringe_preserved=True, current_changed=False,
                                source_rgb_changed=False, plate_changed=False, phase_refit=False))
        return before, after

    def masks(self):
        state = np.zeros((7, 8, 4), np.uint16)
        state[..., :3] = 30000
        state[3:5, 3:5, 3] = 65535
        prior = np.zeros(state.shape[:2], bool)
        prior[1, 1] = True
        proposed = prior.copy()
        proposed[6, 6] = True
        phases = {0: (0., 0.), 1: (.25, -.5)}
        component = dict(component=1, pixels=1, phase_accepted=True,
            phase_source_over30_occurrences=0, phase_missing_tap_occurrences=0,
            target_offscreen_occurrences=0, phase_max_source_error=20.,
            held_frames=[dict(frame=frame, sampling_phase=list(phase), phase_over30=0,
                missing_source_taps=0, target_offscreen=0, phase_max_source_error=20.)
                for frame, phase in phases.items()])
        row = dict(prior_pixels=1, proposed_pixels=2, accepted_pixels=2,
                   new_proposed_pixels=1, new_accepted_pixels=1, new_rejected_pixels=0,
                   components=[component])
        return state, prior, proposed, proposed.copy(), prior.copy(), row, phases

    def test_latest_accepted_clear_fringe_is_the_reference(self):
        before, after = self.reports()
        check_control_pair(before, after)
        after['totals']['prior_pixels'] = before['totals']['proposed_pixels']
        with self.assertRaisesRegex(ValueError, 'latest accepted clear fringe'):
            check_control_pair(before, after)

    def test_old_grabcut_and_incomplete_controls_are_not_rendered_as_ridge(self):
        for change in ('grabcut', 'incomplete', 'wrong_before'):
            before, after = self.reports()
            if change == 'grabcut':
                after['scope']['method'] = 'grabcut'
            elif change == 'incomplete':
                after['status'] = 'running'
            else:
                before['status'] = 'complete_unpromoted_source_supported_outline_control'
            with self.assertRaises(ValueError):
                check_control_pair(before, after)

    def test_changed_plate_motion_rgb_or_missing_preservation_refuses(self):
        for field in ('current_changed', 'source_rgb_changed', 'plate_changed', 'phase_refit', 'prior_fringe_preserved'):
            before, after = self.reports()
            after['scope'][field] = not after['scope'][field]
            with self.assertRaisesRegex(ValueError, 'fringe-only'):
                check_control_pair(before, after)

    def test_shared_component_validator_accepts_complete_ridge_masks_without_rgb_changes(self):
        values = self.masks()
        result = checked_masks(*values)
        self.assertEqual(result['new_accepted_pixels'], 1)
        original = values[0].copy()
        candidate = add_fringe(values[0], values[3])
        np.testing.assert_array_equal(values[0], original)
        np.testing.assert_array_equal(candidate[..., :3], original[..., :3])

    def test_previous_rejected_proposal_cannot_reappear_as_frozen_prior(self):
        values = list(self.masks())
        values[4][1, 2] = True
        with self.assertRaisesRegex(ValueError, 'exactly reproduce'):
            checked_masks(*values)

    def test_ridge_component_and_all_pose_rosters_must_be_exact(self):
        for mode in ('duplicate_component', 'missing_pose', 'changed_phase'):
            values = list(self.masks())
            component = values[5]['components'][0]
            if mode == 'duplicate_component':
                values[5]['components'].append(deepcopy(component))
            elif mode == 'missing_pose':
                component['held_frames'].pop()
            else:
                component['held_frames'][1]['sampling_phase'] = [.5, -.5]
            with self.assertRaises(ValueError):
                checked_masks(*values)


if __name__ == '__main__':
    unittest.main()
