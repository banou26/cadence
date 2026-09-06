"""Native artwork, integer sampling, supplied context and lazy partition checks."""
from dataclasses import fields, replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval.hd_drawing_fixture import _paste, make_hd_drawing_case
from eval.inverse_drawing_fixture import InverseObservation


class HDDrawingFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small=make_hd_drawing_case(screen_shape=(216,384))

    def test_default_is_native_hd_and_metadata_does_not_allocate_images(self):
        case=make_hd_drawing_case()
        self.assertEqual(case.screen_shape,(1080,1920))
        self.assertEqual(case.local_shape,(680,520))
        self.assertNotIn('truth',case.__dict__)
        for index in case.source_ids:
            matrix=case.source_local_to_screen(index)
            np.testing.assert_array_equal(matrix[:2,:2],np.eye(2))
            np.testing.assert_array_equal(matrix[:2,2],np.rint(matrix[:2,2]))
            self.assertIn(case.drawing_id_at_source(index),case.drawing_ids)
        self.assertNotIn('truth',case.__dict__)

    def test_actual_native_art_is_fresh_and_contains_one_pixel_and_antialiased_detail(self):
        case=make_hd_drawing_case()
        with patch('cv2.resize',side_effect=AssertionError('not an upscaled raster')):
            truth=case.truth
        for identity in case.drawing_ids:
            self.assertEqual(truth.alpha[identity].shape,(680,520))
            self.assertEqual(truth.premultiplied[identity].shape,(680,520,3))
            self.assertGreater((truth.alpha[identity]==1).sum(),60000)
            self.assertGreater(((truth.alpha[identity]>0)&(truth.alpha[identity]<1)).sum(),100)
            thin=truth.thin_appendage[identity]
            self.assertEqual(np.unique(np.nonzero(thin)[0]).size,1)
            self.assertGreater(thin.sum(),20)
            self.assertTrue((truth.alpha[identity][thin]==1).all())
        self.assertGreater(np.abs(truth.premultiplied['a']-truth.premultiplied['b']).sum(),100000)

    def test_query_geometry_matches_independent_anchor_interpolation_and_rounding(self):
        case=self.small
        for time in np.arange(121)/60:
            position=time*24
            low,high=int(np.floor(position)),min(48,int(np.floor(position))+1)
            fraction=position-low
            expected=np.eye(3)
            expected[:2,2]=np.rint((1-fraction)*case.source_local_to_screen(low)[:2,2]
                                      +fraction*case.source_local_to_screen(high)[:2,2])
            np.testing.assert_array_equal(case.truth.local_to_screen(time),expected)
            self.assertEqual(case.truth.drawing_id_at(time),case.drawing_id_at_source(int(np.floor(position+1e-9))))

    def test_source_and_query_render_never_resample_art(self):
        truth=self.small.truth
        with (patch('cv2.resize',side_effect=AssertionError('runtime resize')),
              patch('cv2.warpAffine',side_effect=AssertionError('runtime warp'))):
            for time in (0.,.137,.45,1.8166666667,2.):
                layers=truth.layers_at(time)
                matrix=layers.local_to_screen
                tx,ty=matrix[:2,2].astype(int)
                source=truth.premultiplied[layers.drawing_id]
                h,w=truth.screen_shape
                x0,y0,x1,y1=max(0,tx),max(0,ty),min(w,tx+source.shape[1]),min(h,ty+source.shape[0])
                np.testing.assert_array_equal(layers.target_premultiplied[y0:y1,x0:x1],
                                              source[y0-ty:y1-ty,x0-tx:x1-tx])

    def test_lazy_generators_have_disjoint_predeclared_source_ids(self):
        case=make_hd_drawing_case(screen_shape=(216,384))
        self.assertEqual(set(case.training_source_ids)|set(case.heldout_source_ids),set(range(49)))
        self.assertFalse(set(case.training_source_ids)&set(case.heldout_source_ids))
        self.assertEqual(case.heldout_source_ids,tuple(range(1,49,4)))
        stream=case.input_observations('a')
        self.assertNotIn('truth',case.__dict__)
        first=next(stream)
        self.assertEqual(first.source_id,0)
        self.assertNotIn('source_frames',case.truth.__dict__)
        training=[observation.source_id for observation in case.input_observations('a')]
        heldout=[observation.source_id for observation in case.heldout_observations('a')]
        self.assertEqual(len(training),17)
        self.assertEqual(len(heldout),8)
        self.assertFalse(set(training)&set(heldout))

    def test_supplied_context_and_observation_fields_do_not_expose_target_truth(self):
        observation=self.small.source_observation(3)
        self.assertEqual([field.name for field in fields(InverseObservation)],
                         ['source_id','drawing_id','time','image','background','local_to_screen',
                          'unoccluded','known_opaque','known_transparent'])
        self.assertIsNone(observation.known_opaque)
        self.assertIsNone(observation.known_transparent)
        self.assertFalse(observation.image.flags.writeable)
        self.assertFalse(hasattr(observation,'truth'))
        context=self.small.truth.layers_at(3/24)
        np.testing.assert_array_equal(observation.unoccluded,context.occluder_alpha==0)
        expected=context.target_premultiplied+(1-context.target_alpha[...,None])*observation.background
        np.testing.assert_array_equal(expected[observation.unoccluded],observation.image[observation.unoccluded])

    def test_never_visible_body_core_is_fully_covered_by_opaque_railing(self):
        case=self.small
        for time in np.arange(121)/60:
            context=case.truth.layers_at(time)
            self.assertTrue(np.isin(context.occluder_alpha,[0,1]).all())
            hidden=case.truth.never_observed_foreground[context.drawing_id]
            screen=_paste(hidden,context.local_to_screen,case.screen_shape)
            self.assertGreater(screen.sum(),0)
            self.assertTrue((context.occluder_alpha[screen]==1).all())

    def test_columns_give_complementary_visibility_without_changing_original_art(self):
        case=self.small
        masks=[]
        for index in (0,3,12,24):
            context=case.truth.layers_at(index/24)
            mask=(context.target_alpha>0)&(context.occluder_alpha==0)
            masks.append(int(mask.sum()))
        self.assertGreater(max(masks)-min(masks),100)

    def test_noise_is_lazy_deterministic_spatially_and_temporally_correlated(self):
        clean=make_hd_drawing_case(screen_shape=(216,384))
        noisy=make_hd_drawing_case(noise_sigma=1.7,screen_shape=(216,384))
        first=noisy.source_observation(12)
        second=noisy.source_observation(13)
        repeated=noisy.source_observation(12)
        np.testing.assert_array_equal(first.image,repeated.image)
        np.testing.assert_array_equal(first.background,clean.source_observation(12).background)
        one=first.image-clean.source_observation(12).image
        two=second.image-clean.source_observation(13).image
        self.assertGreater(one.std(),1.)
        self.assertGreater(np.corrcoef(one[:,:,0].ravel(),two[:,:,0].ravel())[0,1],.65)
        self.assertGreater(np.corrcoef(one[:,:-1,0].ravel(),one[:,1:,0].ravel())[0,1],.4)
        self.assertNotIn('source_frames',noisy.truth.__dict__)

    def test_invalid_geometry_time_and_identity_are_rejected(self):
        for value in (-1,49,True,.5):
            with self.assertRaises(ValueError):
                self.small.source_local_to_screen(value)
        for time in (-.1,2.1,np.nan):
            with self.assertRaises(ValueError):
                self.small.truth.render(time)
        with self.assertRaises(ValueError):
            next(self.small.input_observations('missing'))
        with self.assertRaises(ValueError):
            make_hd_drawing_case(noise_sigma=-1)
        with self.assertRaises(ValueError):
            make_hd_drawing_case(screen_shape=(1080,True))
        for changed in ({'source_fps': 30}, {'duration': 3}, {'drawing_ids': ('x', 'y')}):
            with self.assertRaises(ValueError):
                replace(self.small, **changed)
        matrix=np.eye(3);matrix[0,2]=.5
        with self.assertRaises(ValueError):
            _paste(np.ones((2,2),np.float32),matrix,(32,32))


if __name__=='__main__':
    unittest.main()
