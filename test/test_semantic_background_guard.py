import unittest

import numpy as np

from semantic_background_guard import component_guard


class SemanticBackgroundGuardTests(unittest.TestCase):
    def test_empty_prediction_does_not_certify_background(self):
        success, veto = component_guard(np.zeros((10, 10), np.float32), np.ones((10, 10), bool))
        self.assertFalse(success)
        self.assertFalse(veto.any())

    def test_foreground_outside_target_component_cannot_certify_it(self):
        probability = np.zeros((20, 20), np.float32)
        probability[:3, :3] = 1
        component = np.zeros((20, 20), bool)
        component[10:15, 10:15] = True
        success, _ = component_guard(probability, component)
        self.assertFalse(success)

    def test_holes_and_three_pixel_boundary_are_protected(self):
        probability = np.zeros((30, 30), np.float32)
        probability[8:22, 8:22] = 1
        probability[12:18, 12:18] = 0
        success, veto = component_guard(probability, np.ones((30, 30), bool))
        self.assertTrue(success)
        self.assertTrue(veto[5:25, 5:25].all())
        self.assertFalse(veto[4, 15])


if __name__ == '__main__':
    unittest.main()
