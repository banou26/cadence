"""Fixed six-scene registry and exact preservation of established controls."""
import hashlib
import json
import unittest

import numpy as np

from cadence.integer_drawing import _translation
from eval.hd_entry_fixture import HDEntryCase, make_hd_entry_case
from eval.multiscene_fixture import make_multiscene_case
from eval.regression_fixture import (
    SCENE_IDS, SCENE_SPECS, make_regression_case, regression_case_spec,
)


def _bytes(value):
    return value.dtype.str, value.shape, value.tobytes()


class RegressionFixtureTests(unittest.TestCase):
    def test_fixed_six_distinct_scenes_and_twelve_condition_definitions(self):
        self.assertEqual(SCENE_IDS,('entry','platform','desk','coast','forest-scout','courtyard-lift'))
        self.assertEqual(tuple(row['scene_id'] for row in SCENE_SPECS),SCENE_IDS)
        self.assertEqual(len({row['description'] for row in SCENE_SPECS}),6)
        self.assertEqual(len({row['seed'] for row in SCENE_SPECS}),6)
        self.assertEqual([row['historical_scene'] for row in SCENE_SPECS],[True]*4+[False]*2)
        self.assertEqual([row['role'] for row in SCENE_SPECS],['regression']*6)
        self.assertEqual([row['historical_role'] for row in SCENE_SPECS],
            ['development','development','holdout','holdout','holdout','holdout'])
        json.dumps(SCENE_SPECS,allow_nan=False)
        for scene_id in SCENE_IDS:
            for sigma in (0.,1.7):
                case=make_regression_case(scene_id,noise_sigma=sigma)
                self.assertNotIn('truth',case.__dict__)
                self.assertEqual(case.screen_shape,(1080,1920))
                spec=regression_case_spec(scene_id,noise_sigma=sigma)
                self.assertEqual(json.loads(json.dumps(spec,allow_nan=False)),spec)
                replay=make_regression_case(**spec['fixture_kwargs'])
                self.assertEqual(case,replay)
                self.assertNotIn('truth',replay.__dict__)
                self.assertEqual(spec['source_count'],49)
                self.assertEqual(spec['output_count'],121)
                self.assertEqual(spec['role'],'regression')
                self.assertEqual(spec['historical_role'],
                    'development' if scene_id in ('entry','platform') else 'holdout')

    def test_original_four_factories_preserve_every_source_field_byte_exact(self):
        for scene_id in SCENE_IDS[:4]:
            for sigma in (0.,1.7):
                kwargs=dict(noise_sigma=sigma,screen_shape=(108,192))
                actual=make_regression_case(scene_id,**kwargs)
                original=make_hd_entry_case(**kwargs) if scene_id=='entry' else make_multiscene_case(scene_id,**kwargs)
                self.assertIs(type(actual),type(original))
                if scene_id=='entry': self.assertIs(type(actual),HDEntryCase)
                for source_id in range(49):
                    a,b=actual.source_observation(source_id),original.source_observation(source_id)
                    self.assertEqual((a.source_id,a.drawing_id,a.time),(b.source_id,b.drawing_id,b.time))
                    for field in ('image','background','unoccluded','local_to_screen'):
                        self.assertEqual(_bytes(getattr(a,field)),_bytes(getattr(b,field)))
                    self.assertIsNone(a.known_opaque)
                    self.assertIsNone(a.known_transparent)
                for identity in ('a','b'):
                    for field in ('premultiplied','alpha','thin_appendage'):
                        self.assertEqual(_bytes(getattr(actual.truth,field)[identity]),
                                         _bytes(getattr(original.truth,field)[identity]))

    def test_all_source_and_query_clocks_integer_and_right_continuous(self):
        for declaration in SCENE_SPECS:
            case=make_regression_case(declaration['scene_id'],noise_sigma=0,screen_shape=(108,192))
            self.assertEqual(tuple(case.source_ids),tuple(range(49)))
            self.assertEqual(case.source_fps,24.)
            self.assertEqual(case.duration,2.)
            for sid in case.source_ids:
                matrix=case.source_local_to_screen(sid)
                _translation(matrix)
                np.testing.assert_array_equal(case.truth.local_to_screen(sid/24),matrix)
                self.assertEqual(case.truth.drawing_id_at(sid/24),case.drawing_id_at_source(sid))
            for frame in range(121):
                sample=frame*24/60; low=int(np.floor(sample)); high=min(48,low+1)
                expected=np.rint((1-(sample-low))*case.source_local_to_screen(low)[:2,2]
                    +(sample-low)*case.source_local_to_screen(high)[:2,2])
                matrix=case.truth.local_to_screen(frame/60)
                _translation(matrix)
                np.testing.assert_array_equal(matrix[:2,2],expected)
            edge=declaration['exposure_frames']/24
            self.assertEqual(case.truth.drawing_id_at(edge-1e-5),'a')
            self.assertEqual(case.truth.drawing_id_at(edge),'b')

    def test_new_native_art_is_physical_immutable_partial_and_thin(self):
        for scene_id in SCENE_IDS[-2:]:
            case=make_regression_case(scene_id,noise_sigma=0)
            for identity in ('a','b'):
                p=case.truth.premultiplied[identity]; a=case.truth.alpha[identity]
                thin=case.truth.thin_appendage[identity]
                self.assertEqual(a.shape,case.local_shape)
                self.assertTrue(np.isfinite(p).all())
                self.assertTrue(((a>=0)&(a<=1)).all())
                self.assertTrue((p>=0).all())
                self.assertTrue((p<=255*a[...,None]+1e-4).all())
                self.assertTrue((p[a==0]==0).all())
                self.assertGreater(int((a==1).sum()),100)
                self.assertGreater(int(((a>.05)&(a<.95)).sum()),100)
                opacity=.38 if scene_id=='forest-scout' else .56
                self.assertGreater(int(np.isclose(a,opacity,atol=1e-6).sum()),100)
                self.assertGreater(int(thin.sum()),10)
                np.testing.assert_array_equal(a[thin],1)
                self.assertFalse(p.flags.writeable)
                self.assertFalse(a.flags.writeable)
                self.assertFalse(thin.flags.writeable)
            self.assertFalse(np.array_equal(case.truth.alpha['a'],case.truth.alpha['b']))

    def test_six_background_art_and_motion_definitions_differ(self):
        backgrounds=[]; artworks=[]; motions=[]
        for scene_id in SCENE_IDS:
            case=make_regression_case(scene_id,noise_sigma=0,screen_shape=(216,384),local_shape=(128,112))
            backgrounds.append(hashlib.sha256(case.truth.background_at(0).tobytes()).hexdigest())
            artworks.append(hashlib.sha256(case.truth.premultiplied['a'].tobytes()).hexdigest())
            motions.append(tuple(case.source_local_to_screen(48)[:2,2]-case.source_local_to_screen(0)[:2,2]))
        self.assertEqual(len(set(backgrounds)),6)
        self.assertEqual(len(set(artworks)),6)
        self.assertEqual(len(set(motions)),6)

    def test_reverse_horizontal_and_vertical_motion_and_front_occlusion(self):
        for scene_id in SCENE_IDS[-2:]:
            case=make_regression_case(scene_id,noise_sigma=0,screen_shape=(216,384))
            delta=case.source_local_to_screen(48)[:2,2]-case.source_local_to_screen(0)[:2,2]
            if scene_id=='forest-scout':
                self.assertLess(delta[0],0)
                self.assertGreater(abs(delta[0]),10*abs(delta[1]))
            else:
                self.assertLess(delta[1],0)
                self.assertGreater(abs(delta[1]),10*abs(delta[0]))
            context=case.truth.layers_at(1.)
            self.assertTrue(((context.occluder_alpha==0)|(context.occluder_alpha==1)).all())
            self.assertTrue(((context.target_alpha>0)&(context.occluder_alpha==1)).any())
            for sid in (0,17,24,48):
                source=case.source_observation(sid)
                np.testing.assert_array_equal(source.image,case.truth.render(sid/24))
                np.testing.assert_array_equal(source.unoccluded,case.truth._occluder[1]==0)
                self.assertFalse(source.image.flags.writeable)
                self.assertIsNone(source.known_opaque)
                self.assertIsNone(source.known_transparent)
            self.assertNotIn('_grain_basis',case.truth.__dict__)

    def test_new_grain_deterministic_hwc_after_compositing_and_not_reused(self):
        fingerprints=[]
        for scene_id in SCENE_IDS[-2:]:
            case=make_regression_case(scene_id,screen_shape=(108,192))
            source=case.source_observation(11)
            replay=make_regression_case(scene_id,screen_shape=(108,192)).source_observation(11)
            self.assertEqual(_bytes(source.image),_bytes(replay.image))
            grain=case.truth.grain_at_source(11)
            self.assertEqual(grain.shape,(108,192,3))
            self.assertTrue(np.isfinite(grain).all())
            np.testing.assert_array_equal(source.image,
                np.clip(case.truth.render(11/24)+case.noise_sigma*grain,0,255).astype(np.float32))
            self.assertFalse(np.array_equal(grain,case.truth.grain_at_source(12)))
            if scene_id=='forest-scout': np.testing.assert_array_equal(grain[...,0],grain[...,1])
            else: self.assertFalse(np.array_equal(grain[...,0],grain[...,1]))
            fingerprints.append(hashlib.sha256(grain.tobytes()).hexdigest())
        self.assertNotEqual(*fingerprints)

    def test_new_never_seen_masks_follow_actual_source_visibility(self):
        for scene_id in SCENE_IDS[-2:]:
            case=make_regression_case(scene_id,noise_sigma=0,screen_shape=(108,192))
            for identity,mask in case.truth.never_observed_foreground.items():
                self.assertFalse(np.any(mask&(case.truth.alpha[identity]==0)))
                for sid in case.source_ids:
                    if case.drawing_id_at_source(sid)!=identity: continue
                    dx,dy=_translation(case.source_local_to_screen(sid)); y,x=np.nonzero(mask)
                    x,y=x+dx,y+dy
                    inside=(x>=0)&(x<case.screen_shape[1])&(y>=0)&(y<case.screen_shape[0])
                    self.assertFalse((case.truth._occluder[1][y[inside],x[inside]]==0).any())

    def test_bad_scene_shape_noise_and_time_rejected(self):
        for kwargs in (dict(scene_id='unknown'),dict(scene_id='forest-scout',noise_sigma=-1),
            dict(scene_id='courtyard-lift',noise_sigma=float('nan')),
            dict(scene_id='forest-scout',screen_shape=(31,100)),
            dict(scene_id='courtyard-lift',local_shape=(True,40))):
            with self.assertRaises(ValueError): make_regression_case(**kwargs)
        case=make_regression_case('forest-scout',screen_shape=(108,192))
        for sid in (-1,49,1.1,True):
            with self.assertRaises(ValueError): case.source_observation(sid)
        for time in (-1,2.01,float('nan')):
            with self.assertRaises(ValueError): case.truth.render(time)


if __name__=='__main__':
    unittest.main()
