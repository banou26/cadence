import unittest
import numpy as np

from reselect_semantic_background import anchored_support


class SemanticContourTests(unittest.TestCase):
    def inputs(self):
        shape = (20, 100)
        here = np.zeros(shape, bool)
        here[:, 40:60] = True
        return [np.full(shape, 2, np.int16), np.zeros(shape, bool), np.zeros(shape, bool),
                here.copy(), here, np.ones(shape, bool)]

    def test_requires_positive_motion_support_and_successful_component(self):
        args = self.inputs()
        self.assertTrue(anchored_support(*args)[:, 40:60].all())
        args[0][:] = 1
        self.assertFalse(anchored_support(*args).any())
        args[0][:] = 2
        args[3][:] = False
        self.assertFalse(anchored_support(*args).any())

    def test_motion_or_foreground_or_missing_support_veto_wins(self):
        for index in (1, 2, 5):
            args = self.inputs()
            args[index][:, 45:55] = index != 5
            self.assertFalse(anchored_support(*args)[:, 45:55].any())

    def test_stationary_enclosed_patch_has_no_exterior_anchor(self):
        args = self.inputs()
        args[0][:, :40] = args[0][:, 60:] = 0
        self.assertFalse(anchored_support(*args).any())


if __name__ == '__main__':
    unittest.main()
