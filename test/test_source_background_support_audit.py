import unittest

import numpy as np

from source_background_support_audit import bracketed_exterior_ink, remote_exterior_flat


class SourceBackgroundSupportAuditTests(unittest.TestCase):
    def fixture(self):
        regions = np.ones((40, 50), np.int32)
        regions[:, 24:26] = 0
        foreground = np.zeros(regions.shape, bool)
        clear = regions > 0
        return regions, clear, foreground

    def test_dark_source_ink_can_have_two_independent_background_sides(self):
        regions, clear, foreground = self.fixture()
        candidates, _ = bracketed_exterior_ink(regions, clear, foreground)
        self.assertTrue(candidates[:, 24:26].all())
        self.assertFalse(candidates[:, :24].any())

    def test_one_background_side_is_not_enough(self):
        regions, clear, foreground = self.fixture()
        clear[:, 26:] = False
        self.assertFalse(bracketed_exterior_ink(regions, clear, foreground)[0].any())

    def test_missing_character_fringe_near_existing_foreground_cannot_be_a_donor(self):
        regions, clear, foreground = self.fixture()
        foreground[:, 20] = True
        self.assertFalse(bracketed_exterior_ink(regions, clear, foreground)[0].any())

    def test_foreground_itself_never_becomes_clear_ink(self):
        regions, clear, foreground = self.fixture()
        foreground[:, 24:26] = True
        self.assertFalse(bracketed_exterior_ink(regions, clear, foreground)[0].any())

    def test_source_border_cannot_supply_a_missing_opposite_anchor(self):
        regions = np.ones((20, 20), np.int32)
        regions[:, 0] = 0
        self.assertFalse(bracketed_exterior_ink(regions, regions > 0, np.zeros_like(regions, bool))[0].any())

    def test_remote_flat_does_not_turn_nearby_foreground_or_whole_region_into_background(self):
        regions = np.ones((40, 50), np.int32)
        foreground = np.zeros((40, 50), bool)
        foreground[10:30, 10:20] = True
        envelope = np.zeros_like(foreground)
        _, distance = bracketed_exterior_ink(regions, regions > 0, foreground)
        candidate = remote_exterior_flat(regions, envelope, foreground, distance)
        self.assertFalse(candidate[foreground].any())
        self.assertFalse(candidate[10:30, 20:27].any())
        self.assertTrue(candidate[:, 30:].all())

    def test_enclosed_white_clothing_region_without_exterior_anchor_stays_unknown(self):
        regions = np.ones((40, 50), np.int32)
        regions[10:30, 10:30] = 2
        envelope = np.zeros((40, 50), bool)
        envelope[10:30, 10:30] = True
        candidate = remote_exterior_flat(regions, envelope, np.zeros_like(envelope), np.full(envelope.shape, 20.))
        self.assertFalse(candidate[10:30, 10:30].any())

    def test_missing_ink_wand_is_not_a_flat_region_donor(self):
        regions, _, foreground = self.fixture()
        candidate = remote_exterior_flat(regions, np.zeros_like(foreground), foreground, np.full(foreground.shape, 20.))
        self.assertFalse(candidate[regions == 0].any())


if __name__ == '__main__':
    unittest.main()
