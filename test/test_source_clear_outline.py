import unittest

import numpy as np

from source_clear_outline import retain_passing


class ClearOutlineTests(unittest.TestCase):
    def fixture(self):
        prior = np.zeros((5, 8), bool)
        prior[2, 2] = True
        proposed = prior.copy()
        proposed[2, 3:5] = True
        row = dict(component=1, pixels=2, phase_accepted=True, phase_source_over30_occurrences=0,
                   phase_missing_tap_occurrences=0, target_offscreen_occurrences=0, phase_max_source_error=25.)
        return prior, proposed, row

    def test_new_component_acceptance_keeps_old_pixels_and_inputs(self):
        prior, proposed, row = self.fixture()
        old = prior.copy()
        np.testing.assert_array_equal(retain_passing(prior, proposed, [row]), proposed)
        np.testing.assert_array_equal(prior, old)

    def test_new_refusal_does_not_remove_touching_prior_component(self):
        prior, proposed, row = self.fixture()
        row['phase_accepted'] = False
        np.testing.assert_array_equal(retain_passing(prior, proposed, [row]), prior)

    def test_changed_prior_universe_refuses(self):
        prior, proposed, row = self.fixture()
        proposed[2, 2] = False
        with self.assertRaises(ValueError):
            retain_passing(prior, proposed, [row])

    def test_bad_roster_and_accepted_evidence_refuse(self):
        prior, proposed, row = self.fixture()
        for checks in ([], [row, row], [dict(row, pixels=1)], [dict(row, phase_missing_tap_occurrences=1)],
                       [dict(row, phase_max_source_error=30.01)]):
            with self.assertRaises(ValueError):
                retain_passing(prior, proposed, checks)

    def test_no_new_pixels_preserves_exact_control(self):
        prior, _, _ = self.fixture()
        np.testing.assert_array_equal(retain_passing(prior, prior, []), prior)


if __name__ == '__main__':
    unittest.main()
