from copy import deepcopy
import unittest

import numpy as np

from review_source_phase_joint import checked_masks, merge_bindings, unique_rows
from review_source_outline import add_fringe


class JointReviewTests(unittest.TestCase):
    def fixture(self):
        state = np.zeros((8, 10, 4), np.uint16)
        state[..., :3] = 30000
        state[3:5, 3:5, 3] = 65535
        proposed, accepted = np.zeros((8, 10), bool), np.zeros((8, 10), bool)
        proposed[1, 1:3] = True
        proposed[6, 7:9] = True
        accepted[1, 1:3] = True
        prior, checked = [], []
        phases = {0: (0., 0.), 1: (.25, -.5)}
        for component in (1, 2):
            is_accepted = component == 1
            prior.append(dict(component=component, pixels=2, accepted=is_accepted,
                source_over30_occurrences=int(not is_accepted), offscreen_occurrences=0,
                max_source_error=20. if is_accepted else 31.))
            checked.append(dict(component=component, pixels=2, original_accepted=is_accepted, phase_accepted=True,
                original_source_over30_occurrences=int(not is_accepted), phase_source_over30_occurrences=0,
                phase_missing_tap_occurrences=0, target_offscreen_occurrences=0,
                original_max_source_error=20. if is_accepted else 31., phase_max_source_error=20.,
                transition='pass_to_pass' if is_accepted else 'refuse_to_pass',
                held_frames=[dict(frame=frame, sampling_phase=list(phase), phase_over30=0,
                    missing_source_taps=0, target_offscreen=0, phase_max_source_error=20.) for frame, phase in phases.items()]))
        old = dict(proposed_pixels=4, accepted_pixels=2, rejected_pixels=2, components=prior)
        check = dict(proposed_pixels=4, components=checked)
        return state, proposed, accepted, old, check, phases

    def test_all_proposals_admitted_only_with_preserved_prior_whole_components(self):
        inputs = self.fixture()
        result = checked_masks(*inputs)
        self.assertEqual(result, {'pass_to_pass': dict(components=1, pixels=2),
                                  'refuse_to_pass': dict(components=1, pixels=2)})
        original = inputs[0].copy()
        candidate = add_fringe(inputs[0], inputs[1])
        np.testing.assert_array_equal(inputs[0], original)
        np.testing.assert_array_equal(candidate[..., :3], original[..., :3])
        self.assertTrue((candidate[..., 3][original[..., 3] == 65535] == 65535).all())

    def test_count_preserving_accepted_pixel_swap_is_refused(self):
        inputs = list(self.fixture())
        inputs[2][1, 1] = False
        inputs[2][6, 7] = True
        with self.assertRaisesRegex(ValueError, 'whole prior component'):
            checked_masks(*inputs)

    def test_missing_duplicate_or_changed_component_refused(self):
        for change in ('missing', 'duplicate', 'size'):
            inputs = list(self.fixture())
            rows = inputs[4]['components']
            if change == 'missing':
                rows.pop()
            elif change == 'duplicate':
                rows.append(deepcopy(rows[0]))
            else:
                rows[0]['pixels'] = 3
            with self.assertRaises(ValueError):
                checked_masks(*inputs)

    def test_new_failure_or_missing_source_support_refused(self):
        for field, value in [('phase_accepted', False), ('phase_source_over30_occurrences', 1),
                             ('phase_missing_tap_occurrences', 1), ('target_offscreen_occurrences', 1),
                             ('phase_max_source_error', 30.01)]:
            inputs = list(self.fixture())
            inputs[4]['components'][1][field] = value
            with self.assertRaisesRegex(ValueError, 'complete frozen source-phase check'):
                checked_masks(*inputs)

    def test_changed_phase_or_missing_held_frame_refused(self):
        inputs = list(self.fixture())
        inputs[4]['components'][0]['held_frames'][1]['sampling_phase'] = [.5, -.5]
        with self.assertRaisesRegex(ValueError, 'held-frame phase'):
            checked_masks(*inputs)
        inputs = list(self.fixture())
        inputs[4]['components'][0]['held_frames'].pop()
        with self.assertRaisesRegex(ValueError, 'held-frame'):
            checked_masks(*inputs)

    def test_proposal_must_not_overlap_existing_alpha(self):
        inputs = list(self.fixture())
        inputs[1][3, 3] = True
        with self.assertRaisesRegex(ValueError, 'outside current binary alpha'):
            checked_masks(*inputs)

    def test_binding_conflict_and_state_roster_mismatch_refused(self):
        bindings = {'manifest': 'one'}
        merge_bindings(bindings, {'manifest': 'one', 'state': 'two'})
        self.assertEqual(bindings['state'], 'two')
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            merge_bindings(bindings, {'manifest': 'other'})
        with self.assertRaisesRegex(ValueError, 'roster'):
            unique_rows([dict(layer=1, state=0), dict(layer=1, state=0)], ('layer', 'state'), {(1, 0)}, 'test')


if __name__ == '__main__':
    unittest.main()
