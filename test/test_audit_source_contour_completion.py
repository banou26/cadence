import unittest

import numpy as np

from audit_source_contour_completion import halo_summary, ownership_delta


class TestContourAudit(unittest.TestCase):
    def test_unknown_checker_is_not_stored_rgb(self):
        raw=np.zeros((1,1,3),np.float32)
        result=halo_summary(raw,raw,np.zeros((1,1),np.float32),np.ones((1,1),bool))
        self.assertEqual(result['bright_pixels'],1)
        self.assertEqual(result['unknown_bright'],1)
        self.assertEqual(result['missing_coverage_mass'],1.)

    def test_known_bright_pixel_is_separate(self):
        result=halo_summary(np.zeros((1,1,3),np.float32),np.full((1,1,3),200,np.float32),
                            np.ones((1,1),np.float32),np.ones((1,1),bool))
        self.assertEqual(result['bright_pixels'],1)
        self.assertEqual(result['unknown_bright'],0)
        self.assertEqual(result['missing_coverage_mass'],0.)

    def test_partial_background_attachment_counts_as_new(self):
        old=np.zeros((1,2),np.float32);new=np.array([[.01,1]],np.float32)
        result=ownership_delta(old,new,np.array([[True,False]]))
        self.assertEqual(result['newly_present_pixels'],1)
        self.assertEqual(result['after']['opaque_pixels'],0)


if __name__=='__main__':
    unittest.main()
