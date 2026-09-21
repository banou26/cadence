import unittest

import numpy as np

from state_geometry import integer_fit, GeometryRefusal, states_in_fitted_coordinates


class StateGeometryTests(unittest.TestCase):
    def fixture(self, xs, width=40, sprite_width=8):
        rng = np.random.default_rng(703)
        sprite = rng.integers(30, 230, (8, sprite_width, 3), dtype=np.uint8).astype(np.uint16) * 257
        frames = np.zeros((len(xs), 24, width, 3), np.uint16)
        entries = []
        for index, x in enumerate(xs):
            left, right = max(0, x), min(width, x + sprite_width)
            frames[index, 8:16, left:right] = sprite[:, left - x:right - x]
            entries.append((index, left, 8, right - left, 8, np.ones((8, right - left), bool)))
        return frames, entries, np.zeros((len(xs), 2)), sprite

    def run_geometry(self, frames, entries, spots, **kwargs):
        return states_in_fitted_coordinates(frames, entries, [list(range(len(frames)))], spots,
                                            search=6, max_wrong=0, **kwargs)

    def test_translating_held_art_has_one_unresampled_source(self):
        frames, entries, spots, sprite = self.fixture([8, 10, 12])
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        self.assertEqual(len(result.states), 1)
        np.testing.assert_array_equal(result.states[0][0], sprite)
        self.assertEqual([p['x'] for p in result.placements], [8, 10, 12])

    def test_fractional_camera_does_not_displace_pooled_edge(self):
        frames, entries, spots, sprite = self.fixture([8, 8])
        spots[1, 0] = 0.51
        entries[0][5][:, -1] = False
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        np.testing.assert_array_equal(result.states[0][0], sprite)
        self.assertTrue(result.states[0][1].all())
        self.assertEqual([p['x'] for p in result.placements], [8, 8])

    def test_complementary_masks_pool_through_fitted_translation(self):
        frames, entries, spots, sprite = self.fixture([8, 9])
        entries[0][5][:, 4:] = False
        entries[1][5][:, :4] = False
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        np.testing.assert_array_equal(result.states[0][0], sprite)
        self.assertEqual(int(result.states[0][1].sum()), 64)
        self.assertGreaterEqual(result.diagnostics[0]['rounds'], 2)

    def test_distinct_drawing_is_not_hidden_by_expanded_alpha(self):
        frames, entries, spots, _ = self.fixture([8, 9])
        entries[0][5][:, 4:] = False
        entries[1][5][:, :4] = False
        frames[1, 8:16, 13:17] = 65535 - frames[1, 8:16, 13:17]
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.states, [])
        self.assertEqual(result.refusals[0]['run'], [0, 1])

    def test_entering_art_uses_full_later_source_with_clipped_placements(self):
        frames, entries, spots, sprite = self.fixture([-4, -2, 0])
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        self.assertEqual(result.diagnostics[0]['home'], 2)
        np.testing.assert_array_equal(result.states[0][0], sprite)
        self.assertEqual([p['x'] for p in result.placements], [-4, -2, 0])

    def test_no_source_holds_union_is_refused_without_hallucination(self):
        frames, entries, spots, _ = self.fixture([-4, -1], width=8, sprite_width=12)
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.states, [])
        self.assertEqual(result.refusals[0]['run'], [0, 1])

    def test_exact_placement_tie_is_refused(self):
        frame = np.full((20, 20, 3), 50, np.uint8)
        with self.assertRaisesRegex(GeometryRefusal, 'ambiguous'):
            integer_fit(frame, frame[5:9, 5:9], np.ones((4, 4), bool), 5, 5, search=2)

    def test_nonconverged_pool_is_not_emitted(self):
        frames, entries, spots, _ = self.fixture([8, 9])
        entries[0][5][:, 4:] = False
        entries[1][5][:, :4] = False
        result = self.run_geometry(frames, entries, spots, max_rounds=1)
        self.assertEqual(result.states, [])
        self.assertTrue(all(attempt['reason'] == 'mask and placement did not converge'
                            for attempt in result.refusals[0]['attempts']))

    def test_singleton_keeps_exact_raw_rectangle_and_placement(self):
        frames, entries, spots, _ = self.fixture([8])
        entries[0][5][:, -1] = False
        result = self.run_geometry(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        np.testing.assert_array_equal(result.states[0][0], frames[0, 8:16, 8:16])
        np.testing.assert_array_equal(result.states[0][1], entries[0][5])
        self.assertEqual(result.placements[0]['x'], 8)

    def test_fractional_identity_budget_can_be_disabled(self):
        frames, entries, spots, _ = self.fixture([8, 9])
        frames[1, 10, 11] = 65535 - frames[1, 10, 11]
        result = states_in_fitted_coordinates(frames, entries, [[0, 1]], spots,
                                               max_wrong=1, max_wrong_fraction=None)
        self.assertEqual(result.refusals, [])


if __name__ == '__main__':
    unittest.main()
