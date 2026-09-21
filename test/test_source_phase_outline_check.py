import unittest

import numpy as np

from source_phase_outline_check import component_phase_check


class PhaseOutlineCheckTests(unittest.TestCase):
    def fixture(self):
        source = np.zeros((8, 10, 3), np.uint16)
        source[:, 5:] = 240 * 257
        proposed = np.zeros((8, 10), bool)
        proposed[3:5, 4] = True
        target = source.copy()
        target[3:5, 4] = 120 * 257
        return source, proposed, target

    def test_independent_phase_can_explain_previously_refused_frozen_pixels(self):
        source, proposed, target = self.fixture()
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0)], {0: (.5, 0.)}, lambda _: target)
        self.assertFalse(rows[0]['original_accepted'])
        self.assertTrue(rows[0]['phase_accepted'])
        self.assertEqual(rows[0]['pixels'], 2)
        self.assertEqual(rows[0]['phase_max_source_error'], 0)

    def test_phase_can_also_invalidate_a_previously_passing_component(self):
        source, proposed, _ = self.fixture()
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0)], {0: (.5, 0.)}, lambda _: source)
        self.assertTrue(rows[0]['original_accepted'])
        self.assertFalse(rows[0]['phase_accepted'])

    def test_zero_phase_reproduces_integer_decisions_and_preserves_inputs(self):
        source, proposed, target = self.fixture()
        old_source, old_proposed = source.copy(), proposed.copy()
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0)], {0: (0., 0.)}, lambda _: target)
        self.assertEqual(rows[0]['original_accepted'], rows[0]['phase_accepted'])
        self.assertEqual(rows[0]['original_max_source_error'], rows[0]['phase_max_source_error'])
        np.testing.assert_array_equal(source, old_source)
        np.testing.assert_array_equal(proposed, old_proposed)

    def test_single_bad_member_pixel_refuses_whole_component(self):
        source, proposed, target = self.fixture()
        second = target.copy()
        second[4, 4] = 200 * 257
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0), dict(frame=1, x=0, y=0)],
                                     {0: (.5, 0.), 1: (.5, 0.)}, lambda frame: target if frame == 0 else second)
        self.assertFalse(rows[0]['phase_accepted'])
        self.assertEqual(rows[0]['phase_source_over30_occurrences'], 1)

    def test_even_tiny_missing_crop_tap_refuses_whole_component(self):
        source = np.full((8, 10, 3), 100 * 257, np.uint16)
        proposed = np.zeros((8, 10), bool)
        proposed[3:5, -1] = True
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0)], {0: (.01, 0.)}, lambda _: source)
        self.assertFalse(rows[0]['phase_accepted'])
        self.assertEqual(rows[0]['phase_missing_tap_occurrences'], 2)

    def test_offscreen_target_never_becomes_valid_by_phase(self):
        source, proposed, target = self.fixture()
        rows = component_phase_check(source, proposed, [dict(frame=0, x=6, y=0)], {0: (.5, 0.)}, lambda _: target)
        self.assertFalse(rows[0]['original_accepted'])
        self.assertFalse(rows[0]['phase_accepted'])
        self.assertEqual(rows[0]['target_offscreen_occurrences'], 2)

    def test_exact_thirty_code_limit_remains_inclusive(self):
        source, proposed, _ = self.fixture()
        target = source.copy()
        target[proposed] = 30 * 257
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0)], {0: (0., 0.)}, lambda _: target)
        self.assertTrue(rows[0]['original_accepted'])
        self.assertTrue(rows[0]['phase_accepted'])

    def test_empty_proposals_do_not_load_frames_or_create_regions(self):
        source, proposed, _ = self.fixture()
        proposed[:] = False
        rows = component_phase_check(source, proposed, [dict(frame=0, x=0, y=0)], {0: (.5, 0.)},
                                     lambda _: self.fail('empty proposals must not load originals'))
        self.assertEqual(rows, [])


if __name__ == '__main__':
    unittest.main()
