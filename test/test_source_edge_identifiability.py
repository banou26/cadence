import unittest

import numpy as np

from source_edge_identifiability import feasible_alpha_interval, local_core_ranges


class IdentifiabilityTests(unittest.TestCase):
    def test_known_background_alone_leaves_a_range(self):
        self.assertEqual(feasible_alpha_interval([100]*3,[200]*3,[0]*3,[255]*3),[.5,1.])

    def test_foreground_interval_is_only_conditional(self):
        np.testing.assert_allclose(feasible_alpha_interval([100]*3,[200]*3,[0]*3,[20]*3),[.5,100/180])

    def test_incompatible_channels_refuse(self):
        self.assertIsNone(feasible_alpha_interval([100,150,100],[200]*3,[0]*3,[0]*3))

    def test_equal_color_does_not_identify_alpha(self):
        self.assertEqual(feasible_alpha_interval([100]*3,[100]*3,[0]*3,[255]*3),[0.,1.])

    def test_empty_core_does_not_invent_foreground(self):
        sample=local_core_ranges(np.zeros((9,9,3),np.uint16),np.zeros((9,9),bool),(4,4),3)
        self.assertEqual(sample,dict(radius=3,pixels=0))


if __name__=='__main__':
    unittest.main()
