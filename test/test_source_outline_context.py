import unittest

import numpy as np

from source_outline_context import exterior_flat_regions, outline_proposals, validate_components


class OutlineContextTests(unittest.TestCase):
    def fixture(self):
        rgb = np.full((24, 40, 3), 220 * 257, np.uint16)
        rgb[:, :12] = 40 * 257
        rgb[:, 12] = 130 * 257
        rgb[:, 13] = 190 * 257
        alpha = np.zeros((24, 40), bool)
        alpha[:, :12] = True
        ink = np.zeros_like(alpha)
        ink[:, 11:15] = True
        background = np.zeros_like(alpha)
        background[:, 14:] = True
        return rgb, alpha, ink, background

    def test_observed_mixed_fringe_can_extend_without_changing_rgb_or_current_alpha(self):
        rgb, alpha, ink, background = self.fixture()
        old_rgb, old_alpha = rgb.copy(), alpha.copy()
        proposed, report = outline_proposals(rgb, alpha, ink, background)
        self.assertTrue(proposed[2:-2, 12:14].all())
        self.assertFalse(proposed[:, 14:].any())
        self.assertFalse((proposed & alpha).any())
        self.assertGreater(report['proposed_pixels'], 0)
        np.testing.assert_array_equal(rgb, old_rgb)
        np.testing.assert_array_equal(alpha, old_alpha)

    def test_flat_background_is_not_admitted_just_because_it_touches_foreground(self):
        rgb, alpha, ink, background = self.fixture()
        rgb[:, 12:] = 220 * 257
        proposed, _ = outline_proposals(rgb, alpha, ink, background)
        self.assertFalse(proposed.any())

    def test_missing_exterior_source_region_evidence_refuses(self):
        rgb, alpha, ink, background = self.fixture()
        background[:] = False
        proposed, report = outline_proposals(rgb, alpha, ink, background)
        self.assertFalse(proposed.any())
        self.assertEqual(report['exterior_context_pixels'], 0)

    def test_source_line_support_is_required(self):
        rgb, alpha, ink, background = self.fixture()
        ink[:] = False
        proposed, _ = outline_proposals(rgb, alpha, ink, background)
        self.assertFalse(proposed.any())

    def test_colored_neighbor_not_on_foreground_background_color_line_is_rejected(self):
        rgb, alpha, ink, background = self.fixture()
        rgb[:, 12] = (130 * 257, 130 * 257, 220 * 257)
        proposed, _ = outline_proposals(rgb, alpha, ink, background)
        self.assertFalse(proposed[:, 12].any())

    def test_crossing_dark_background_stroke_breaks_monotone_outward_evidence(self):
        rgb, alpha, ink, background = self.fixture()
        rgb[:, 15] = 50 * 257
        proposed, _ = outline_proposals(rgb, alpha, ink, background)
        self.assertFalse(proposed.any())

    def test_small_outward_darkening_steps_cannot_accumulate_past_noise_allowance(self):
        rgb, alpha, ink, background = self.fixture()
        for x, level in enumerate((130, 117.4, 104.8, 92.2, 79.6), start=12):
            rgb[:, x] = round(level * 257)
        ink[:, 11:17] = True
        background[:] = False
        background[:, 17:] = True
        proposed, _ = outline_proposals(rgb, alpha, ink, background)
        self.assertFalse(proposed.any())

    def test_source_crop_edge_cannot_supply_missing_exterior_samples(self):
        rgb, alpha, ink, background = self.fixture()
        proposed, _ = outline_proposals(rgb[:, :17], alpha[:, :17], ink[:, :17], background[:, :17])
        self.assertFalse(proposed.any())

    def test_one_bad_source_pixel_rejects_entire_added_component(self):
        rgb = np.full((6, 8, 3), 100 * 257, np.uint16)
        proposal = np.zeros((6, 8), bool)
        proposal[2, 1:4] = True
        proposal[4, 6] = True
        second = rgb.copy()
        second[2, 2] = 140 * 257
        accepted, rows = validate_components(rgb, proposal,
            [dict(frame=0, x=0, y=0), dict(frame=1, x=0, y=0)], lambda i: rgb if i == 0 else second)
        self.assertFalse(accepted[2].any())
        self.assertTrue(accepted[4, 6])
        self.assertEqual(sum(row['pixels'] for row in rows if not row['accepted']), 3)

    def test_offscreen_added_component_is_refused(self):
        rgb = np.full((6, 8, 3), 100 * 257, np.uint16)
        proposal = np.zeros((6, 8), bool)
        proposal[2, 6:8] = True
        accepted, rows = validate_components(rgb, proposal, [dict(frame=0, x=1, y=0)], lambda _: rgb)
        self.assertFalse(accepted.any())
        self.assertEqual(rows[0]['offscreen_occurrences'], 1)

    def test_exterior_region_conflicting_with_eroded_foreground_cannot_anchor_background(self):
        regions = np.ones((60, 70), np.int32)
        regions[:, 35:] = 2
        alpha = np.zeros((30, 40), bool)
        alpha[8:20, 8:20] = True
        anchored = exterior_flat_regions(regions, alpha, (10, 10))
        self.assertFalse(anchored[:, :25].any())
        self.assertTrue(anchored[:, 25:].all())

    def test_interior_region_without_exterior_evidence_never_anchors_background(self):
        regions = np.ones((60, 70), np.int32)
        regions[20:25, 30:35] = 2
        alpha = np.zeros((30, 40), bool)
        alpha[5:25, 5:30] = True
        alpha[10:15, 20:25] = False
        anchored = exterior_flat_regions(regions, alpha, (10, 10))
        self.assertFalse(anchored[10:15, 20:25].any())


if __name__ == '__main__':
    unittest.main()
