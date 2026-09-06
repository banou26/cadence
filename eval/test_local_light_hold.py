"""Controls for conservative local q0 decisions, not appearance-based masks."""
import unittest

import cv2
import numpy as np

from probes.probe_local_light_hold import local_hold_support, mixed_fixture, synthetic_controls


class LocalLightHoldTests(unittest.TestCase):
    def test_mixed_opaque_core_and_transmissive_halo_under_noise(self):
        for row in synthetic_controls()['trials']:
            with self.subTest(noise=row['noise_sigma']):
                self.assertGreater(row['core_held'], row['core_pixels'] * .2)
                self.assertEqual(row['halo_held'], 0)
                self.assertLess(row['independent_noise_hold_mae'], 1)
                self.assertGreater(row['independent_noise_screen_mae'], 2)

    def test_world_tie_vetoes_flat_opaque_looking_patch(self):
        images, backgrounds, validity, approved, transform, truth = mixed_fixture(flat_core=True)
        held, details = local_hold_support(images, backgrounds, validity, approved,
                                           np.ones(approved.shape, bool), transform)
        interior = cv2.erode(truth['core'].astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        self.assertTrue(interior.any())
        self.assertLess(details['world_mae'][interior].max(), .01)
        self.assertFalse(held[interior].any())

    def test_no_decision_without_strict_source_witness(self):
        images, backgrounds, validity, approved, transform, _ = mixed_fixture()
        held, _ = local_hold_support(images, backgrounds, validity, approved,
                                     np.zeros(approved.shape, bool), transform)
        self.assertFalse(held.any())

    def test_unknown_background_cannot_change_supported_decisions(self):
        images, backgrounds, validity, approved, transform, _ = mixed_fixture()
        validity[:, 70:90, 80:105] = False
        held, details = local_hold_support(images, backgrounds, validity, approved, approved, transform)
        changed = backgrounds.copy()
        changed[~validity] = 1e6
        after, measured = local_hold_support(images, changed, validity, approved, approved, transform)
        self.assertTrue(np.array_equal(held, after))
        self.assertTrue(np.array_equal(details['full'], measured['full']))
        for key in ('hold_mae', 'screen_mae', 'additive_mae', 'energy'):
            self.assertTrue(np.array_equal(details[key][details['full']], measured[key][measured['full']]))

    def test_unexcited_channel_abstains(self):
        images, backgrounds, validity, approved, transform, _ = mixed_fixture()
        backgrounds[..., 2] = 65
        held, _ = local_hold_support(images, backgrounds, validity, approved, approved, transform)
        self.assertFalse(held.any())


if __name__ == '__main__':
    unittest.main()
