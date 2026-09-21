import unittest

import numpy as np

from source_clear_support import choose_stable_clear
from source_plate_context import observed_consensus


class SourceClearSupportTests(unittest.TestCase):
    def fixture(self):
        frames = np.array([0, 6, 12, 18, 24, 30])
        samples = np.array([100, 102, 104, 106, 180, 185], np.float32)[:, None, None]
        samples = np.broadcast_to(samples, (6, 1, 3)).copy()
        clear = np.array([True, True, True, True, False, False])[:, None]
        return samples, clear, frames

    def test_stable_observations_do_not_need_covered_contradictions(self):
        samples, clear, frames = self.fixture()
        old = observed_consensus(samples, clear, np.zeros_like(clear), frames)
        new = choose_stable_clear(samples, clear, frames)
        self.assertFalse(old['accepted'][0])
        self.assertTrue(new['stable'][0])
        self.assertEqual(new['chosen_slot'][0], 1)

    def test_prior_accepted_uses_exact_same_original_observation(self):
        samples, clear, frames = self.fixture()
        old = observed_consensus(samples, clear, ~clear, frames)
        new = choose_stable_clear(samples, clear, frames)
        self.assertTrue(old['accepted'][0])
        self.assertEqual(old['chosen_slot'][0], new['chosen_slot'][0])
        np.testing.assert_array_equal(samples[old['chosen_slot'][0], 0], samples[new['chosen_slot'][0], 0])

    def test_no_median_or_average_rgb_is_invented(self):
        samples, clear, frames = self.fixture()
        choice = choose_stable_clear(samples, clear, frames)['chosen_slot'][0]
        self.assertEqual(float(samples[choice, 0, 0]), 102.)
        self.assertNotEqual(float(samples[choice, 0, 0]), 103.)

    def test_three_clear_frames_are_insufficient(self):
        samples, clear, frames = self.fixture()
        clear[3] = False
        self.assertFalse(choose_stable_clear(samples, clear, frames)['stable'][0])

    def test_short_temporal_span_is_not_relaxed(self):
        samples, clear, frames = self.fixture()
        frames[:4] = [0, 1, 2, 17]
        self.assertFalse(choose_stable_clear(samples, clear, frames)['stable'][0])

    def test_competing_clear_appearances_still_refuse(self):
        samples, clear, frames = self.fixture()
        samples[3] = 113
        self.assertFalse(choose_stable_clear(samples, clear, frames)['stable'][0])

    def test_unobserved_site_stays_unknown(self):
        samples, clear, frames = self.fixture()
        clear[:] = False
        result = choose_stable_clear(samples, clear, frames)
        self.assertFalse(result['stable'][0])
        self.assertEqual(result['chosen_slot'][0], -1)

    def test_duplicate_frames_cannot_count_as_independent_observations(self):
        samples, clear, frames = self.fixture()
        frames[3] = frames[2]
        with self.assertRaises(ValueError):
            choose_stable_clear(samples, clear, frames)


if __name__ == '__main__':
    unittest.main()
