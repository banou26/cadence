"""Independent geometry/footprint controls; patch scores are not material motion."""
import unittest

import numpy as np

from probes.probe_v9_multiscale_motion_witnesses import PatchConfig, compare_patch, image_pyramid


def candidate(matrix):
    return dict(matrix=np.asarray(matrix).tolist())


def translation(dx,dy=0):
    matrix=np.eye(3)
    matrix[:2,2]=[dx,dy]
    return matrix


def texture(x,y):
    return np.stack((60+.2*x+.1*y+5*np.sin(x/13),
                     100+.08*x-.12*y+4*np.cos(y/10),
                     80+.15*y+3*np.sin((x+y)/17)),axis=-1).astype(np.float32)


def measure(source,target,matrices,point=(100,90)):
    config=PatchConfig()
    return compare_patch(image_pyramid(source,config),image_pyramid(target,config),point,
                         [candidate(matrix) for matrix in matrices],config)


class MultiscaleWitnessOracleTests(unittest.TestCase):
    def test_general_affine_target_is_sampled_at_forward_mapped_source_coordinates(self):
        y,x=np.mgrid[:192,:208]
        source=texture(x,y)
        for linear in (np.array([[1.1,.18],[-.07,.94]]),
                       1.12*np.array([[np.cos(.3),-np.sin(.3)],[np.sin(.3),np.cos(.3)]])):
            matrix=np.eye(3)
            matrix[:2,:2]=linear
            center=np.array([100.,90.])
            matrix[:2,2]=center+[4.,-3.]-linear@center
            inverse=np.linalg.inv(matrix)
            source_positions=np.stack((x,y),axis=-1)@inverse[:2,:2].T+inverse[:2,2]
            target=texture(source_positions[...,0],source_positions[...,1])
            result=measure(source,target,[matrix,inverse])
            native=result['levels'][0]
            self.assertEqual(native['status'],'one_local_geometry_family')
            self.assertEqual(native['competitive_indices'],[0])
            self.assertLess(native['candidates'][0]['mae'],.03)
            self.assertGreater(native['candidates'][1]['mae'],.5)

    def test_exact_quarter_turn_preserves_patch_rgb_without_inverse_confusion(self):
        y,x=np.mgrid[:192,:192]
        source=texture(x,y)
        target=np.rot90(source,-1).copy()
        forward=np.array([[0.,-1.,191.],[1.,0.,0.],[0.,0.,1.]])
        result=measure(source,target,[forward,np.linalg.inv(forward)],point=(80,90))
        self.assertEqual(result['levels'][0]['candidates'][0]['mae'],0.)
        for level in result['levels']:
            self.assertEqual(level['competitive_indices'],[0])
            self.assertLess(level['candidates'][0]['mae'],.0001)

    def test_integer_competitors_use_identical_source_patch_and_no_local_search(self):
        y,x=np.mgrid[:192,:208]
        source=texture(x,y)
        target=np.roll(source,3,axis=1)
        matrices=[translation(0),translation(3),translation(7)]
        measured=measure(source,target,matrices)
        source_patch=source[78:103,88:113].astype(float)
        for index,dx in enumerate((0,3,7)):
            target_patch=target[78:103,88+dx:113+dx].astype(float)
            self.assertEqual(measured['levels'][0]['candidates'][index]['mae'],
                             float(np.abs(source_patch-target_patch).mean()))
        reversed_result=measure(source,target,matrices[::-1])
        for first,second in zip(measured['levels'],reversed_result['levels']):
            self.assertEqual(first['source_spatial_rms'],second['source_spatial_rms'])
            self.assertEqual([row['mae'] for row in first['candidates']],
                             [row['mae'] for row in second['candidates']][::-1])

    def test_gaussian_halo_is_not_counted_as_observed_padding(self):
        y,x=np.mgrid[:128,:128]
        image=texture(x,y)
        measured=measure(image,image,[np.eye(3)],point=(17,60))
        self.assertEqual(measured['levels'][0]['candidates'][0]['status'],'observed')
        self.assertEqual(measured['levels'][1]['candidates'][0]['status'],'observed')
        self.assertEqual(measured['levels'][2]['status'],'source_border')
        self.assertEqual(measured['levels'][2]['competitive_indices'],[])

    def test_target_filter_footprint_failure_does_not_make_remaining_candidate_a_winner(self):
        y,x=np.mgrid[:128,:128]
        image=texture(x,y)
        expansion=np.eye(3)
        expansion[:2,:2]*=2
        expansion[:2,2]=[-30,-30]
        measured=measure(image,image,[np.eye(3),expansion],point=(30,30))
        coarse=measured['levels'][-1]
        self.assertEqual(coarse['candidates'][0]['status'],'observed')
        self.assertEqual(coarse['candidates'][1]['status'],'target_border')
        self.assertEqual(coarse['status'],'incomplete_competitor_coverage')
        self.assertFalse(coarse['all_competitors_observed'])

    def test_rotation_valid_center_does_not_hide_outside_patch_corners(self):
        y,x=np.mgrid[:128,:128]
        image=texture(x,y)
        angle=np.pi/4
        linear=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        matrix=np.eye(3)
        matrix[:2,:2]=linear
        matrix[:2,2]=np.array([14.,14.])-linear@np.array([14.,14.])
        measured=measure(image,image,[np.eye(3),matrix],point=(14,14))
        native=measured['levels'][0]
        self.assertEqual(native['candidates'][1]['status'],'target_border')
        self.assertEqual(native['status'],'incomplete_competitor_coverage')

    def test_high_contrast_aperture_stays_ambiguous_along_unobserved_axis(self):
        y,x=np.mgrid[:128,:128]
        image=np.repeat((100+20*np.sin(y/8))[...,None],3,axis=2).astype(np.float32)
        measured=measure(image,image,[np.eye(3),translation(7)],point=(64,64))
        for level in measured['levels']:
            self.assertGreater(level['source_spatial_rms'],1.)
            self.assertEqual(level['competitive_indices'],[0,1])
            self.assertEqual(level['status'],'ambiguous_competing_geometry')

    def test_coarse_background_texture_cannot_certify_motion_after_thin_ink_is_lost(self):
        y,x=np.mgrid[:128,:128]
        source=np.repeat((110+.3*y)[...,None],3,axis=2).astype(np.float32)
        source[62:67,64]-=22
        target=np.roll(source,7,axis=1)
        measured=measure(source,target,[np.eye(3),translation(7)],point=(64,64))
        native,coarse=measured['levels'][0],measured['levels'][-1]
        self.assertEqual(native['competitive_indices'],[1])
        self.assertEqual(native['status'],'one_local_geometry_family')
        self.assertGreater(coarse['source_spatial_rms'],1.)
        self.assertEqual(coarse['competitive_indices'],[0,1])
        self.assertEqual(coarse['status'],'ambiguous_competing_geometry')
        self.assertNotIn('selected_motion',measured)
        self.assertNotIn('material_identity',measured)


if __name__=='__main__':
    unittest.main()
