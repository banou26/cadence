"""Renderer accounting controls, not native matte-recovery acceptance tests."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cadence.contextual_color_transfer import ContextEvidence
from probes.probe_hd_contextual_transfer import (canonical_background, compose_context_result,
    freeze_outputs, policy_noise, predict_query, slices)


class HDContextualProbeTests(unittest.TestCase):
    def test_background_registration_is_integer_and_cropped(self):
        background = np.arange(36,dtype=np.float32).reshape(3,4,3)
        matrix = np.eye(3)
        matrix[:2,2] = [-1,1]
        local = canonical_background(background,matrix,(3,4))
        np.testing.assert_array_equal(local[:2,1:],background[1:,:3])
        self.assertTrue(np.all(local[2] == 0))
        self.assertTrue(np.all(local[:,0] == 0))
        matrix[0,2] = .5
        with self.assertRaises(ValueError):
            slices(matrix,(3,4),(3,4))

    def test_unknown_canvas_is_not_filled_except_opaque_front(self):
        background = np.full((2,4,3),100.,np.float32)
        front_p,front_a = np.zeros_like(background),np.zeros((2,4),np.float32)
        front_p[0,1],front_a[0,1] = 80,1
        result = dict(image=np.full((2,2,3),50,np.float32),available=np.array([[False,True],[False,True]]),
                      alpha_only_bound=np.array([[np.inf,2],[np.inf,2]]))
        matrix=np.eye(3);matrix[0,2]=1
        with np.errstate(invalid='ignore'):
            image,known,bound=compose_context_result(result,matrix,background,front_p,front_a)
        self.assertTrue(known[0,1])
        self.assertFalse(known[1,1])
        self.assertEqual(bound[0,1],0)
        self.assertTrue(np.isinf(bound[1,1]))
        np.testing.assert_array_equal(image[:,0],background[:,0])
        np.testing.assert_array_equal(image[0,1],front_p[0,1])

    def test_context_prediction_requires_no_target_oracle(self):
        backgrounds=np.array([20.,100.],np.float32)[:,None,None,None]*np.ones((2,2,2,3),np.float32)
        images=.3*180+.7*backgrounds
        evidence=ContextEvidence('a',(0,2),images,backgrounds,np.ones((2,2,2),bool))
        background=np.full((3,4,3),60,np.float32)
        front_p,front_a=np.zeros_like(background),np.zeros((3,4),np.float32)
        matrix=np.eye(3);matrix[0,2]=1
        local,image,known,bound=predict_query(evidence,np.full((2,2),.95),matrix,background,front_p,front_a)
        np.testing.assert_allclose(image[:2,1:3],96,atol=1e-5)
        self.assertTrue(known.all())
        self.assertEqual(bound.max(),0)
        np.testing.assert_array_equal(local['first_source'],0)
        np.testing.assert_array_equal(local['second_source'],2)

    def test_policy_noise_is_actual_convex_residual_not_fixture_sigma(self):
        backgrounds=np.array([20.,100.],np.float32)[:,None,None,None]*np.ones((2,1,1,3),np.float32)
        p,a=np.full((1,1,3),40,np.float32),np.full((1,1),.5,np.float32)
        residual=np.array([[2.,-1.,3.],[-4.,2.,-2.]])[:,None,None]
        evidence=ContextEvidence('a',(3,8),p+.5*backgrounds+residual,backgrounds,np.ones((2,1,1),bool))
        local=dict(first_source=np.array([[3]]),second_source=np.array([[8]]),first_weight=np.array([[.25]]))
        np.testing.assert_allclose(policy_noise(evidence,local,p,a)[0,0],.25*residual[0,0,0]+.75*residual[1,0,0])

    def test_freeze_phase_can_run_without_any_target_oracle_api(self):
        class SuppliedContextOnly:
            _occluder=(np.zeros((2,3,3),np.float32),np.zeros((2,3),np.float32))

            def background_at(self,time):
                return np.full((2,3,3),60,np.float32)

            def __getattr__(self,name):
                raise AssertionError(f'target oracle access during freeze: {name}')

        case=SimpleNamespace(source_ids=(0,1),source_fps=24,truth=SuppliedContextOnly(),
            source_local_to_screen=lambda source_id: np.eye(3),
            drawing_id_at_source=lambda source_id: 'a')
        backgrounds=np.full((2,2,2,3),60,np.float32)
        evidence=ContextEvidence('a',(0,1),backgrounds,backgrounds,np.ones((2,2,2),bool))
        with tempfile.TemporaryDirectory() as temporary:
            rows,digest=freeze_outputs(case,Path(temporary),{'a':evidence},
                                       {'a':np.zeros((2,2),np.float32)},(0,1))
            self.assertEqual(len(digest),64)
            self.assertEqual([row['output_index'] for row in rows],[0,1])
            with np.load(Path(temporary)/rows[0]['path']) as stored:
                np.testing.assert_array_equal(stored['image'],60)
                self.assertTrue(stored['available'].all())

    def test_unavailable_noise_placeholder_never_becomes_observed(self):
        evidence=ContextEvidence('a',(3,),np.full((1,1,1,3),200,np.float32),
                                 np.full((1,1,1,3),100,np.float32),np.zeros((1,1,1),bool))
        local=dict(first_source=np.array([[-1]]),second_source=np.array([[-1]]),first_weight=np.zeros((1,1)))
        np.testing.assert_array_equal(policy_noise(evidence,local,np.zeros((1,1,3),np.float32),
                                                  np.zeros((1,1),np.float32)),0)


if __name__ == '__main__':
    unittest.main()
