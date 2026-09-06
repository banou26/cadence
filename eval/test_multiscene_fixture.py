"""Fixed scene splits, independent art, native geometry and source-only contracts."""
import json
import unittest

import numpy as np

from cadence.integer_drawing import _translation
from eval.multiscene_fixture import (DEVELOPMENT_SCENES, HOLDOUT_SCENES, SCENE_IDS,
    SCENE_SPECS, make_multiscene_case)


class MultiSceneFixtureTests(unittest.TestCase):
    def test_construction_and_specs_are_lazy_json_safe_and_have_fixed_scene_roles(self):
        self.assertEqual(DEVELOPMENT_SCENES, ('platform',))
        self.assertEqual(HOLDOUT_SCENES, ('desk', 'coast'))
        self.assertEqual(tuple(row['scene_id'] for row in SCENE_SPECS), SCENE_IDS)
        json.dumps(SCENE_SPECS, allow_nan=False)
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene)
            self.assertNotIn('truth',case.__dict__)
            self.assertEqual(case.screen_shape,(1080,1920))
            spec=json.loads(json.dumps(case.spec(),allow_nan=False))
            replay=make_multiscene_case(**spec['fixture_kwargs'])
            self.assertEqual(replay.spec(),case.spec())
            self.assertNotIn('truth',case.__dict__)
            self.assertEqual(case.scene_role,'development' if scene=='platform' else 'holdout')
            self.assertEqual(len(case.source_ids),49)
            self.assertEqual(len(case.training_source_ids),37)
            self.assertEqual(len(case.heldout_source_ids),12)
            self.assertFalse(set(case.training_source_ids)&set(case.heldout_source_ids))

    def test_native_art_is_distinct_physical_with_real_partial_and_one_pixel_detail(self):
        fingerprints=[]
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene,noise_sigma=0)
            truth=case.truth
            for identity in ('a','b'):
                p,a,thin=truth.premultiplied[identity],truth.alpha[identity],truth.thin_appendage[identity]
                self.assertEqual(a.shape,case.local_shape)
                self.assertEqual(p.shape,(*case.local_shape,3))
                self.assertTrue(np.isfinite(p).all())
                self.assertTrue(((a>=0)&(a<=1)).all())
                self.assertTrue((p>=0).all())
                self.assertTrue((p<=255*a[...,None]+1e-4).all())
                self.assertTrue((p[a==0]==0).all())
                self.assertGreater(int((a==1).sum()),100)
                self.assertGreater(int(((a>.05)&(a<.95)).sum()),100)
                self.assertGreater(int(thin.sum()),3)
                np.testing.assert_array_equal(a[thin],1)
                self.assertFalse(p.flags.writeable)
                self.assertFalse(a.flags.writeable)
            self.assertFalse(np.array_equal(truth.alpha['a'],truth.alpha['b']))
            fingerprints.append((case.local_shape,float(truth.alpha['a'].sum())))
        self.assertEqual(len(set(fingerprints)),3)

    def test_source_and_query_geometry_are_integer_and_anchor_exact(self):
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene,noise_sigma=0,screen_shape=(216,384))
            for source_id in case.source_ids:
                matrix=case.source_local_to_screen(source_id)
                _translation(matrix)
                np.testing.assert_array_equal(case.truth.local_to_screen(source_id/24),matrix)
            for output in range(121):
                _translation(case.truth.local_to_screen(output/60))
            step=case.spec()['exposure_frames']
            self.assertEqual(case.truth.drawing_id_at((step-.001)/24),'a')
            self.assertEqual(case.truth.drawing_id_at(step/24),'b')
            if scene=='desk':
                start,end=case.source_local_to_screen(0),case.source_local_to_screen(48)
                self.assertGreater(end[0,2],start[0,2])
                self.assertLess(end[1,2],start[1,2])
            if scene=='platform': self.assertLess(case.source_local_to_screen(0)[0,2],0)

    def test_clean_sources_match_composites_and_have_only_supplied_context(self):
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene,noise_sigma=0,screen_shape=(108,192))
            for sid in (0,7,24,48):
                obs=case.source_observation(sid)
                np.testing.assert_array_equal(obs.image,case.truth.render(sid/24))
                np.testing.assert_array_equal(obs.background,case.truth.background_at(sid/24))
                np.testing.assert_array_equal(obs.unoccluded,case.truth._occluder[1]==0)
                self.assertIsNone(obs.known_opaque)
                self.assertIsNone(obs.known_transparent)
                self.assertEqual(obs.drawing_id,case.drawing_id_at_source(sid))
                self.assertFalse(obs.image.flags.writeable)
            self.assertNotIn('_grain_basis',case.truth.__dict__)
            self.assertTrue(np.isin(case.truth._occluder[1],[0.,1.]).all())

    def test_actual_noise_is_deterministic_hwc_and_applied_after_full_compositing(self):
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene,screen_shape=(108,192))
            first,again=case.source_observation(5),case.source_observation(5)
            np.testing.assert_array_equal(first.image,again.image)
            grain=case.truth.grain_at_source(5)
            self.assertEqual(grain.shape,(108,192,3))
            self.assertTrue(np.isfinite(grain).all())
            np.testing.assert_array_equal(first.image,np.clip(case.truth.render(5/24)+case.noise_sigma*grain,0,255).astype(np.float32))
            np.testing.assert_array_equal(first.background,case.truth.background_at(5/24))
            if scene=='platform':
                np.testing.assert_array_equal(grain[...,0],grain[...,1])
                np.testing.assert_array_equal(grain[...,1],grain[...,2])
            else: self.assertFalse(np.array_equal(grain[...,0],grain[...,1]))
            self.assertFalse(any('source_frames' in key for key in case.truth.__dict__))

    def test_declared_noise_variants_have_distinct_source_covariance_controls(self):
        measures={}
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene,screen_shape=(216,384))
            g0,g1=case.truth.grain_at_source(0),case.truth.grain_at_source(1)
            temporal=float(np.corrcoef(g0.ravel(),g1.ravel())[0,1])
            channel=float(np.corrcoef(g0[...,0].ravel(),g0[...,1].ravel())[0,1])
            measures[scene]=(temporal,channel)
        self.assertGreater(measures['platform'][0],.60)
        self.assertAlmostEqual(measures['platform'][1],1.,places=10)
        self.assertLess(abs(measures['desk'][0]),.05)
        self.assertLess(abs(measures['desk'][1]),.05)
        self.assertGreater(measures['coast'][0],.60)
        self.assertGreater(measures['coast'][1],.25)
        self.assertLess(measures['coast'][1],.85)

    def test_never_observed_masks_are_derived_not_a_reused_wizard_patch(self):
        for scene in SCENE_IDS:
            case=make_multiscene_case(scene,noise_sigma=0,screen_shape=(108,192))
            for identity,mask in case.truth.never_observed_foreground.items():
                self.assertFalse(np.any(mask&(case.truth.alpha[identity]==0)))
                for sid in case.source_ids:
                    if case.drawing_id_at_source(sid)!=identity: continue
                    tx,ty=_translation(case.source_local_to_screen(sid))
                    y,x=np.nonzero(mask)
                    sx,sy=x+tx,y+ty
                    at=(sx>=0)&(sx<case.screen_shape[1])&(sy>=0)&(sy<case.screen_shape[0])
                    self.assertFalse((case.truth._occluder[1][sy[at],sx[at]]==0).any())

    def test_invalid_scene_grain_shapes_sources_and_times_rejected(self):
        for kwargs in (dict(scene_id='wizard'),dict(scene_id='desk',grain_variant='unknown'),
                dict(scene_id='coast',noise_sigma=-1),dict(scene_id='platform',screen_shape=(1,2))):
            with self.assertRaises(ValueError): make_multiscene_case(**kwargs)
        case=make_multiscene_case('desk',screen_shape=(108,192))
        for sid in (-1,49,1.2,True):
            with self.assertRaises(ValueError): case.source_observation(sid)
        for time in (-.01,2.1,float('nan')):
            with self.assertRaises(ValueError): case.truth.render(time)


if __name__=='__main__':
    unittest.main()
