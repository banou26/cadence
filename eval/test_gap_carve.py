"""Controls for the experimental world-witness gap carve, without model weights."""
import unittest

import numpy as np

from cadence.camera import CameraPath
from probes.probe_gap_carve import _screen_witnesses_preserved, carve_proposal, transport_world_witnesses


class GapCarveTests(unittest.TestCase):
    def test_excluded_conflicts_are_not_reported_as_violated_screen_constraints(self):
        rows=[dict(removed_verified_screen_pixels=5,removed_screen_constraint_pixels=0)]
        self.assertTrue(_screen_witnesses_preserved(rows,protected=True))
        self.assertFalse(_screen_witnesses_preserved(rows,protected=False))
        rows[0]['removed_screen_constraint_pixels']=1
        self.assertFalse(_screen_witnesses_preserved(rows,protected=True))

    def test_no_world_witness_preserves_all_proposal_pixels(self):
        image=np.random.default_rng(13).uniform(0,255,(40,64,3)).astype(np.float32)
        proposal=np.zeros((40,64),bool)
        proposal[5:35,4:58]=True
        after,row=carve_proposal(image,proposal,np.zeros_like(proposal))
        np.testing.assert_array_equal(after,proposal)
        self.assertEqual(row['removed_pixels'],0)

    def test_known_gap_is_carved_without_removing_disconnected_dark_cel_detail(self):
        image=np.full((48,64,3),170,np.float32)
        proposal=np.zeros((48,64),bool)
        proposal[4:44,4:60]=True
        gap=np.zeros_like(proposal); gap[18:30,24:38]=True
        detail=np.zeros_like(proposal); detail[8:13,8:18]=True
        image[gap|detail]=30
        seeds=np.zeros_like(proposal); seeds[21:27,27:35]=True
        after,_=carve_proposal(image,proposal,seeds)
        self.assertFalse(after[gap].any())
        self.assertTrue(after[detail].all())
        self.assertTrue(after[proposal&~gap].all())
        self.assertFalse(after[~proposal].any())

    def test_redraw_transport_requires_two_independent_matching_observations(self):
        frames=np.full((4,24,32,3),90,np.float32)
        frames[2:]=140
        camera=CameraPath.from_positions([[0,0],[-1,0],[-2,0],[-3,0]])
        witnesses=np.ones((3,24,32),bool)
        seeds,_=transport_world_witnesses(frames,camera.matrices,[1,2,3],witnesses)
        self.assertFalse(seeds.any())
        frames[2]=90
        seeds,row=transport_world_witnesses(frames,camera.matrices,[1,2,3],witnesses)
        self.assertGreater(seeds.sum(),100)
        self.assertEqual(row['required_observations'],2)
        self.assertEqual(row['observations'][2]['matching_patch_pixels'],0)
        with self.assertRaisesRegex(ValueError,'unique'):
            transport_world_witnesses(frames,camera.matrices,[1,1,3],witnesses)

    def test_both_motion_labels_are_hard_constraints(self):
        image=np.full((40,64,3),30,np.float32)
        proposal=np.ones((40,64),bool)
        world=np.zeros_like(proposal); world[12:25,20:35]=True
        screen=np.zeros_like(proposal); screen[12:25,35:45]=True
        result,row=carve_proposal(image,proposal,world,screen_seeds=screen)
        self.assertFalse(result[world].any())
        self.assertTrue(result[screen].all())
        self.assertEqual(row['screen_seeds'],130)

    def test_conflicting_motion_seeds_become_unknown(self):
        image=np.full((32,40,3),80,np.float32)
        proposal=np.ones((32,40),bool)
        seeds=np.zeros_like(proposal); seeds[10:14,12:16]=True
        result,row=carve_proposal(image,proposal,seeds,screen_seeds=seeds)
        np.testing.assert_array_equal(result,proposal)
        self.assertEqual(row['conflicting_seeds'],16)
        self.assertEqual(row['seeds'],0)
        self.assertEqual(row['screen_seeds'],0)


if __name__=='__main__':
    unittest.main()
