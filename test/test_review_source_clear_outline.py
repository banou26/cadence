from copy import deepcopy
import unittest

import numpy as np

from review_source_clear_outline import checked_masks, visible_nonwhole
from review_source_outline import add_fringe
from source_phase_render import phase_sample


class ClearOutlineReviewTests(unittest.TestCase):
    def fixture(self):
        state = np.zeros((9, 12, 4), np.uint16)
        state[..., :3] = 30000
        state[4:6, 4:6, 3] = 65535
        prior = np.zeros((9, 12), bool)
        prior[1, 1:3] = True
        proposed = prior.copy()
        proposed[1, 7:9] = True
        proposed[7, 8:10] = True
        accepted = proposed.copy()
        accepted[7, 8:10] = False
        phases = {0: (0., 0.), 1: (.25, -.5)}
        components = []
        for label in (1, 2):
            passing = label == 1
            error = 20. if passing else 31.
            components.append(dict(component=label, pixels=2, phase_accepted=passing,
                phase_source_over30_occurrences=0 if passing else 2,
                phase_missing_tap_occurrences=0, target_offscreen_occurrences=0,
                phase_max_source_error=error,
                held_frames=[dict(frame=frame, sampling_phase=list(phase), phase_over30=0 if passing else 1,
                    missing_source_taps=0, target_offscreen=0, phase_max_source_error=error)
                    for frame, phase in phases.items()]))
        row = dict(prior_pixels=2, proposed_pixels=6, accepted_pixels=4, new_proposed_pixels=4,
                   new_accepted_pixels=2, new_rejected_pixels=2, components=components)
        return state, prior, proposed, accepted, prior.copy(), row, phases

    def test_preserves_prior_pixels_and_only_whole_passing_new_components(self):
        values = self.fixture()
        populations = checked_masks(*values)
        self.assertEqual(populations['prior_pixels'], 2)
        self.assertEqual(populations['new_accepted_pixels'], 2)
        self.assertEqual(populations['new_rejected_pixels'], 2)
        state = values[0].copy()
        revised = add_fringe(values[0], values[3])
        np.testing.assert_array_equal(state, values[0])
        np.testing.assert_array_equal(state[..., :3], revised[..., :3])
        self.assertTrue((revised[..., 3][values[1]] == 65535).all())

    def test_count_preserving_prior_pixel_swap_refused(self):
        values = list(self.fixture())
        values[1][1, 1], values[1][1, 7] = False, True
        with self.assertRaisesRegex(ValueError, 'exactly reproduce'):
            checked_masks(*values)

    def test_count_preserving_new_pixel_swap_refused(self):
        values = list(self.fixture())
        values[3][1, 7], values[3][7, 8] = False, True
        with self.assertRaisesRegex(ValueError, 'whole new component'):
            checked_masks(*values)

    def test_missing_duplicate_and_wrong_size_components_refused(self):
        for mode in ('missing', 'duplicate', 'size'):
            values = list(self.fixture())
            rows = values[5]['components']
            if mode == 'missing':
                rows.pop()
            elif mode == 'duplicate':
                rows.append(deepcopy(rows[0]))
            else:
                rows[0]['pixels'] = 3
            with self.assertRaises(ValueError):
                checked_masks(*values)

    def test_changed_or_missing_held_phase_refused(self):
        values = list(self.fixture())
        values[5]['components'][0]['held_frames'][1]['sampling_phase'][0] = .5
        with self.assertRaisesRegex(ValueError, 'phase differs'):
            checked_masks(*values)
        values = list(self.fixture())
        values[5]['components'][0]['held_frames'].pop()
        with self.assertRaisesRegex(ValueError, 'held-frame'):
            checked_masks(*values)

    def test_component_aggregate_cannot_hide_failed_frame(self):
        values = list(self.fixture())
        values[5]['components'][0]['held_frames'][0]['missing_source_taps'] = 1
        with self.assertRaisesRegex(ValueError, 'aggregates differ'):
            checked_masks(*values)
        values = list(self.fixture())
        component = values[5]['components'][0]
        component['phase_missing_tap_occurrences'] = 1
        component['held_frames'][0]['missing_source_taps'] = 1
        with self.assertRaisesRegex(ValueError, 'whole new component'):
            checked_masks(*values)

    def test_negative_and_inconsistent_threshold_evidence_refused(self):
        for field, value in (('phase_over30', -1), ('phase_max_source_error', 31.),
                             ('missing_source_taps', 3), ('phase_max_source_error', float('nan'))):
            values = list(self.fixture())
            values[5]['components'][0]['held_frames'][0][field] = value
            with self.assertRaises(ValueError):
                checked_masks(*values)

    def test_existing_alpha_overlap_and_lost_prior_refused(self):
        values = list(self.fixture())
        values[2][4, 4] = True
        with self.assertRaisesRegex(ValueError, 'outside current alpha'):
            checked_masks(*values)
        values = list(self.fixture())
        values[3][1, 1] = False
        with self.assertRaisesRegex(ValueError, 'preserve prior'):
            checked_masks(*values)

    def test_source_boundary_audit_counts_real_positive_edge_taps_not_padding(self):
        drawing = np.full((4, 4, 4), 65535, np.uint16)
        sample = phase_sample(drawing, .5, 0)
        self.assertEqual(visible_nonwhole(sample, 2, 1, (8, 8)), 8)
        self.assertEqual(visible_nonwhole(sample, 0, 1, (8, 8)), 4)
        self.assertEqual(visible_nonwhole(sample, 20, 1, (8, 8)), 0)
        self.assertEqual(visible_nonwhole(phase_sample(drawing), 2, 1, (8, 8)), 0)
        drawing[:, (0, -1), 3] = 0
        self.assertEqual(visible_nonwhole(phase_sample(drawing, .5, 0), 2, 1, (8, 8)), 0)


if __name__ == '__main__':
    unittest.main()
