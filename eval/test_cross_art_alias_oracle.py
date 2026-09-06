"""Independent cross-redraw alias controls, including an intentional failure.

These tiny controls supply analytic nuisance calibration. They do not claim
that covariance was estimated from a one-pixel image. The camouflaged-redraw
test documents that a deterministic source-cost allowance is not an artwork
identity certificate, even when every optimizer and support check succeeds.
"""
from dataclasses import replace
import unittest

import numpy as np

from cadence.cross_art_integer_drawing import fit_cross_art_integer_drawings, with_alias_budget
from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.inverse_drawing import CompositeObservation, _readonly
from cadence.noise_calibration import NoiseCalibration


def supplied_calibration(observations, sigma=1.7):
    covariance=np.full((3,3),sigma*sigma,np.float64)
    return NoiseCalibration(_readonly(covariance),_readonly(np.full(3,sigma)),sigma,True,
        'supplied analytic nuisance calibration for independent small controls',{}, {},
        dict(source_ids=[o.source_id for o in observations],
             provenance='fixed test input, not target truth or calibration from tiny authored pixels'))


def precision(calibration):
    result=np.linalg.inv(calibration.bgr_covariance+.25**2*np.eye(3))
    return result*(3/np.trace(result))


def replay_sse(observations,drawing,metric):
    total=0.
    for observation in observations:
        if observation.drawing_id!=drawing.drawing_id:
            continue
        residual=(drawing.premultiplied.astype(float)
                  +(1-drawing.alpha[...,None].astype(float))*observation.background-observation.image)
        residual=residual[observation.unoccluded]
        total+=float(np.einsum('ni,ij,nj->',residual,metric,residual))
    return total


def camouflage_observations():
    """One source stream with two plausible, different latent explanations."""
    observations=[]
    color=np.array([160.,180.,200.],np.float32)
    for index,t in enumerate(np.linspace(-1,1,8)):
        rich=np.array([35+20*index,210-19*index,70+11*index],np.float32)
        observations.append(CompositeObservation(2*index,'a',2*index/24,
            rich[None,None],rich[None,None],np.eye(3),np.ones((1,1),bool)))
        background=color+np.float32(t)
        observations.append(CompositeObservation(2*index+1,'b',(2*index+1)/24,
            color[None,None],background[None,None],np.eye(3),np.ones((1,1),bool)))
    return observations


def layer_observations(alpha_a,color_a,alpha_b,color_b,*,grain=True):
    alpha={'a':np.asarray(alpha_a,np.float32),'b':np.asarray(alpha_b,np.float32)}
    colors={'a':np.asarray(color_a,np.float32),'b':np.asarray(color_b,np.float32)}
    shape=alpha['a'].shape
    observations=[]
    for index in range(8):
        background=np.broadcast_to(np.array([30+25*index,230-21*index,40+17*index],np.float32),(*shape,3))
        shared=(-.2,-.2,.2,.2)[index%4] if grain else 0.
        for identity in ('a','b'):
            a=alpha[identity]
            image=a[...,None]*colors[identity]+(1-a[...,None])*background+shared
            source_id=2*index+(identity=='b')
            observations.append(CompositeObservation(source_id,identity,source_id/24,
                image,background,np.eye(3),np.ones(shape,bool)))
    return observations


def variants(observations,shape):
    calibration=supplied_calibration(observations)
    strict=fit_cross_art_integer_drawings(lambda:iter(observations),shape,
        noise_calibration=calibration,outside_known=True)
    return calibration,((.25,strict),(1.,with_alias_budget(strict,noise_energy_factor=1.)))


class CrossArtAliasOracleTests(unittest.TestCase):
    def test_useful_cross_context_sharing_reduces_a_transparent_sky_false_alpha(self):
        observations=camouflage_observations()
        calibration,results=variants(observations,(1,1))
        baseline=fit_covariance_integer_drawing([o for o in observations if o.drawing_id=='b'],(1,1),
            noise_calibration=calibration,outside_known=True)
        self.assertGreater(float(baseline.alpha[0,0]),.99)
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertTrue(result.alias_mask[0,0])
                self.assertLess(float(result.drawings['b'].alpha[0,0]),.01)
                for identity in ('a','b'):
                    self.assertTrue(result.drawings[identity].supported[0,0])
                    prediction=result.drawings[identity].premultiplied+(1-result.drawings[identity].alpha[...,None])*20
                    self.assertLess(float(np.abs(prediction-20).max()),1.)

    def test_camouflaged_actual_redraw_passes_same_data_rule_but_fails_new_context(self):
        observations=camouflage_observations()
        calibration,results=variants(observations,(1,1))
        metric=precision(calibration)
        # World A: both are transparent and b's shared-channel residual is -t.
        # World B: a is transparent, b is an opaque [160,180,200] redraw with
        # zero residual. Both produce exactly the same bounded original RGB.
        opaque_color=np.array([160.,180.,200.])
        for observation in observations:
            if observation.drawing_id=='b':
                np.testing.assert_array_equal(observation.image[0,0],opaque_color)
                residual=observation.image-observation.background
                self.assertLessEqual(float(np.abs(residual).max()),1.00001)
                np.testing.assert_array_equal(residual[...,0],residual[...,1])
                np.testing.assert_array_equal(residual[...,1],residual[...,2])
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertTrue(result.alias_mask[0,0], 'This is an expected model counterexample, not a passing safety claim.')
                for identity in ('a','b'):
                    budget=factor*8*np.trace(metric@calibration.bgr_covariance)
                    # Absolute cost is already below allowance, so its increase
                    # over the independently optimal cost is below it too.
                    self.assertLess(replay_sse(observations,result.drawings[identity],metric),budget)
                novel=result.drawings['b'].premultiplied+(1-result.drawings['b'].alpha[...,None])*20
                self.assertGreater(float(np.abs(novel[0,0]-opaque_color).max()),170.)

    def test_strong_opaque_palette_swap_is_not_an_unchanged_pixel(self):
        alpha=np.ones((1,2),np.float32)
        colors=np.array([[[40.,130.,200.],[200.,80.,40.]]],np.float32)
        observations=layer_observations(alpha,colors,alpha,colors[:,::-1])
        _,results=variants(observations,alpha.shape)
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertFalse(result.alias_mask.any())
                for identity in ('a','b'):
                    self.assertTrue(result.drawings[identity].supported.all())

    def test_strong_alpha_redraw_with_shared_foreground_color_is_rejected(self):
        color=np.array([[[50.,100.,150.]]],np.float32)
        observations=layer_observations(np.full((1,1),.25),color,np.full((1,1),.75),color)
        _,results=variants(observations,(1,1))
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertFalse(result.alias_mask[0,0])
                self.assertAlmostEqual(float(result.drawings['a'].alpha[0,0]),.25,delta=.003)
                self.assertAlmostEqual(float(result.drawings['b'].alpha[0,0]),.75,delta=.003)

    def test_isolated_one_pixel_staff_on_off_is_not_erased_by_neighbor_agreement(self):
        a,b=np.zeros((3,3),np.float32),np.zeros((3,3),np.float32)
        a[1,1]=1
        color=np.full((3,3,3),20,np.float32)
        observations=layer_observations(a,color,b,color)
        _,results=variants(observations,a.shape)
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertFalse(result.alias_mask[1,1])
                self.assertGreater(float(result.drawings['a'].alpha[1,1]),.99)
                self.assertLess(float(result.drawings['b'].alpha[1,1]),.01)
                self.assertTrue(result.alias_mask[0,0])

    def test_repeated_correlated_observations_do_not_create_new_budget_confidence(self):
        observations=camouflage_observations()
        replicated=[]
        for observation in observations:
            for _ in range(3):
                index=len(replicated)
                replicated.append(replace(observation,source_id=index,time=index/24))
        _,original=variants(observations,(1,1))
        _,repeated=variants(replicated,(1,1))
        for (_,first),(_,second) in zip(original,repeated):
            np.testing.assert_array_equal(first.alias_mask,second.alias_mask)
            for identity in ('a','b'):
                np.testing.assert_allclose(first.drawings[identity].alpha,second.drawings[identity].alpha,atol=2e-6,rtol=0)
                np.testing.assert_allclose(first.drawings[identity].premultiplied,
                                           second.drawings[identity].premultiplied,atol=2e-4,rtol=0)

    def test_missing_observation_in_one_art_is_not_promoted_by_the_other(self):
        a=np.zeros((2,2),np.float32)
        observations=layer_observations(a,np.zeros((2,2,3)),a,np.zeros((2,2,3)))
        changed=[]
        for observation in observations:
            visible=observation.unoccluded.copy()
            if observation.drawing_id=='b':
                visible[1,1]=False
            changed.append(replace(observation,unoccluded=visible))
        _,results=variants(changed,a.shape)
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertFalse(result.alias_mask[1,1])
                self.assertFalse(result.drawings['b'].supported[1,1])
                self.assertEqual(result.drawings['b'].observation_count[1,1],0)
                self.assertTrue(result.drawings['a'].supported[1,1])

    def test_small_redraw_group_cannot_spend_the_large_groups_allowance(self):
        observations=[]
        for index in range(63):
            identity='a' if index<60 else 'b'
            phase=index%8
            background=np.array([30+25*phase,230-21*phase,40+17*phase],np.float32)[None,None]
            color=np.array([120.,130.,140.],np.float32)+(0 if identity=='a' else 3)
            observations.append(CompositeObservation(index,identity,index/24,color[None,None],
                background,np.eye(3),np.ones((1,1),bool)))
        calibration,results=variants(observations,(1,1))
        pooled=[replace(o,drawing_id='joint') for o in observations]
        joint=fit_covariance_integer_drawing(pooled,(1,1),noise_calibration=calibration,outside_known=True)
        metric=precision(calibration)
        pooled_cost=replay_sse(pooled,joint,metric)
        pooled_budget=.25*len(observations)*np.trace(metric@calibration.bgr_covariance)
        self.assertLess(pooled_cost,pooled_budget,'A single pooled cost gate would incorrectly permit this control.')
        for factor,result in results:
            with self.subTest(factor=factor):
                self.assertFalse(result.alias_mask[0,0])

    def test_zero_covariance_preserves_original_per_art_gls_bytes(self):
        alpha=np.ones((1,2),np.float32)
        colors=np.array([[[40.,130.,200.],[200.,80.,40.]]],np.float32)
        observations=layer_observations(alpha,colors,alpha,colors[:,::-1],grain=False)
        calibration=supplied_calibration(observations,sigma=0.)
        result=fit_cross_art_integer_drawings(lambda:iter(observations),alpha.shape,
            noise_calibration=calibration,outside_known=True)
        self.assertFalse(result.alias_mask.any())
        for identity in ('a','b'):
            baseline=fit_covariance_integer_drawing([o for o in observations if o.drawing_id==identity],
                alpha.shape,noise_calibration=calibration,outside_known=True)
            for name in ('alpha','premultiplied','supported','observation_count','information_ratio'):
                self.assertEqual(getattr(baseline,name).tobytes(),getattr(result.drawings[identity],name).tobytes())
            self.assertEqual(baseline.report['solver'],result.drawings[identity].report['solver'])


if __name__=='__main__':
    unittest.main()
