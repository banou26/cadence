import unittest

import numpy as np

from source_border_context import border_proposals, distinct_donors, donor_background, masked_source_fit


class BorderContextTests(unittest.TestCase):
    def test_only_whole_new_border_regions_are_proposals(self):
        regions = np.zeros((12, 14), np.int32)
        regions[:3, :3] = 1
        regions[5:8, 5:8] = 2
        regions[-3:, :3] = 3
        regions[-3:, -3:] = 4
        prior = np.zeros(regions.shape, bool)
        prior[-1, 0] = True
        candidate = regions > 0
        candidate[-1, -1] = False
        self.assertEqual(border_proposals(regions, prior, candidate), [1])

    def test_ink_network_and_background_label_zero_are_not_region_candidates(self):
        regions = np.zeros((10, 10), np.int32)
        self.assertEqual(border_proposals(regions, np.zeros(regions.shape, bool),
                                         np.ones(regions.shape, bool)), [])

    def fixture(self):
        rng = np.random.default_rng(21)
        frame = rng.integers(20, 220, (40, 50, 3), dtype=np.uint16) * 257
        core = np.zeros(frame.shape[:2], bool)
        core[12:24, 16:30] = True
        donor = np.zeros_like(frame)
        donor[2:, :-3] = frame[:-2, 3:]
        return frame, donor, core

    def test_fit_uses_source_identity_and_corrects_camera_seed_by_two_pixels(self):
        source, donor, core = self.fixture()
        offset, report = masked_source_fit(source, donor, core, (-1, 0))
        self.assertEqual(offset, (-3, 2))
        self.assertTrue(report['accepted'])
        self.assertEqual(report['mean_error'], 0.)

    def test_flat_appearance_ambiguous_registration_refuses(self):
        frame = np.full((40, 50, 3), 30000, np.uint16)
        core = np.zeros(frame.shape[:2], bool)
        core[12:24, 16:30] = True
        offset, report = masked_source_fit(frame, frame, core, (0, 0))
        self.assertIsNone(offset)
        self.assertEqual(report['reason'], 'ambiguous_source_fit')

    def test_source_art_change_refuses(self):
        source, donor, core = self.fixture()
        donor[14, 15] = 65535 - donor[14, 15]
        offset, report = masked_source_fit(source, donor, core, (-3, 2))
        self.assertIsNone(offset)
        self.assertEqual(report['reason'], 'source_art_identity')

    def test_too_little_core_refuses(self):
        source, donor, core = self.fixture()
        core[:] = False
        core[20, 20:30] = True
        offset, report = masked_source_fit(source, donor, core, (0, 0))
        self.assertIsNone(offset)
        self.assertEqual(report['reason'], 'insufficient_source_core')

    def test_donor_requires_every_pixel_background_and_same_rgb(self):
        source, donor, _ = self.fixture()
        xs, ys = np.array([20, 21, 22]), np.array([20, 20, 20])
        alpha = np.zeros(source.shape[:2], bool)
        report = donor_background(source, donor, alpha, xs, ys, (-3, 2))
        self.assertTrue(report['accepted'])
        alpha[22, 18] = True
        self.assertEqual(donor_background(source, donor, alpha, xs, ys, (-3, 2))['reason'],
                         'donor_region_not_background')
        alpha[:] = False
        donor[22, 18, 0] += 11 * 257
        self.assertEqual(donor_background(source, donor, alpha, xs, ys, (-3, 2))['reason'],
                         'region_source_appearance')

    def test_border_context_margin_is_required(self):
        source, donor, _ = self.fixture()
        alpha = np.zeros(source.shape[:2], bool)
        report = donor_background(source, donor, alpha, np.array([10]), np.array([20]), (-3, 2))
        self.assertFalse(report['accepted'])
        self.assertEqual(report['reason'], 'insufficient_observation_margin')

    def test_reused_home_is_never_two_witnesses_and_window_is_bounded(self):
        rows = [dict(state=state, home=home) for state, home in enumerate((10, 11, 11, 12, 30, 0))]
        donors = distinct_donors(rows, 10)
        self.assertEqual([row['home'] for row in donors], [11, 12, 0])


if __name__ == '__main__':
    unittest.main()
