"""Partition isolation and honest coverage accounting for small color controls."""
from dataclasses import asdict,replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from eval.color_line_fixture import color_line_cases,make_color_line_case
from probes.probe_color_line_recovery import (aggregate_scores,baseline_adapter,canonical_scores,
    color_line_newton_adapter,fit_partition,foreground_cohort_adapter,foreground_prior_adapter,noise_ridge_adapter,noise_ridge_correlation_adapter,novel_backgrounds,
    region_score,run_case,run_suite,score_case)


class ColorLineRecoveryProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case=make_color_line_case()
        cls.drawing,cls.frozen=fit_partition(cls.case.training)

    def test_adapter_receives_training_only_without_truth_or_noise_parameters(self):
        seen=[]
        def adapter(observations,shape,*,config,calibration):
            observations=list(observations)
            seen.extend(o.source_id for o in observations)
            self.assertTrue(all(isinstance(o,CompositeObservation) for o in observations))
            self.assertTrue(all(not hasattr(o,'truth') for o in observations))
            self.assertTrue(all(not o.known_opaque.any() and not o.known_transparent.any() for o in observations))
            self.assertTrue(calibration.reliable)
            return baseline_adapter(iter(observations),shape,config=config,calibration=calibration)
        fit_partition(self.case.training,adapter=adapter)
        self.assertEqual(seen,list(self.case.training.source_ids))
        self.assertFalse(set(seen)&set(self.case.heldout.source_ids))

    def test_incomplete_adapter_consumption_is_rejected(self):
        def adapter(observations,shape,**kwargs):
            next(observations)
            return self.drawing
        with self.assertRaisesRegex(ValueError,'complete training'):
            fit_partition(self.case.training,adapter=adapter)

    def test_foreground_prior_receives_only_training_noise_and_original_observations(self):
        seen=[]
        def fit(observations,shape,**kwargs):
            seen.extend(o.source_id for o in observations)
            self.assertEqual(shape,self.case.training.local_shape)
            return self.drawing
        with patch('cadence.foreground_prior_integer_drawing.fit_foreground_prior_integer_drawing',
                   side_effect=fit) as model:
            _,frozen=fit_partition(self.case.training,adapter=foreground_prior_adapter)
        self.assertEqual(seen,list(self.case.training.source_ids))
        self.assertEqual(model.call_args.kwargs['noise_sigma'],frozen['calibration']['pooled_sigma'])
        self.assertEqual(set(model.call_args.kwargs),{'config','noise_sigma','outside_known'})
        self.assertTrue(model.call_args.kwargs['outside_known'])
        with self.assertRaisesRegex(ValueError,'reliable training-only'):
            foreground_prior_adapter(iter(()),self.case.training.local_shape,config=None,
                                      calibration=SimpleNamespace(reliable=False))

    def test_foreground_cohort_receives_original_training_stream_and_calibration(self):
        seen=[]
        def fit(observations,shape,**kwargs):
            seen.extend(o.source_id for o in observations)
            self.assertEqual(shape,self.case.training.local_shape)
            return self.drawing
        with patch('cadence.foreground_cohort.fit_foreground_cohort_integer_drawing',side_effect=fit) as model:
            _,frozen=fit_partition(self.case.training,adapter=foreground_cohort_adapter)
        self.assertEqual(seen,list(self.case.training.source_ids))
        self.assertEqual(model.call_args.kwargs['noise_calibration'].summary(),frozen['calibration'])
        self.assertEqual(set(model.call_args.kwargs),{'config','noise_calibration','outside_known'})
        self.assertTrue(model.call_args.kwargs['outside_known'])
        with self.assertRaisesRegex(ValueError,'reliable training-only'):
            foreground_cohort_adapter(iter(()),self.case.training.local_shape,config=None,
                                      calibration=SimpleNamespace(reliable=False))

    def test_newton_adapter_changes_optimizer_only_and_uses_training_calibration(self):
        from cadence.color_line_integer_drawing import ColorLineIntegerConfig
        seen=[]
        def fit(observations,shape,**kwargs):
            seen.extend(o.source_id for o in observations)
            return self.drawing
        with patch('cadence.color_line_integer_drawing.fit_color_line_integer_drawing',side_effect=fit) as mock:
            _,frozen=fit_partition(self.case.training,adapter=color_line_newton_adapter)
        settings=asdict(mock.call_args.kwargs['color_line_config'])
        expected=asdict(ColorLineIntegerConfig())
        expected['optimizer']='newton'
        self.assertEqual(settings,expected)
        self.assertEqual(mock.call_args.kwargs['noise_sigma'],frozen['calibration']['pooled_sigma'])
        self.assertEqual(seen,list(self.case.training.source_ids))
        self.assertFalse(set(seen)&set(self.case.heldout.source_ids))

    def test_noise_ridge_adapter_reuses_only_training_inputs_and_fixed_newton_settings(self):
        from cadence.color_line_integer_drawing import ColorLineIntegerConfig
        seen_scatter,seen_fit=[],[]
        estimate=object()
        def scatter(observations,*,calibration,radius):
            seen_scatter.extend(o.source_id for o in observations)
            self.assertTrue(all(isinstance(o,CompositeObservation) for o in observations))
            self.assertTrue(all(not o.known_opaque.any() and not o.known_transparent.any() for o in observations))
            self.assertEqual(radius,1)
            return estimate
        def fit(observations,shape,**kwargs):
            seen_fit.extend(o.source_id for o in observations)
            self.assertEqual(shape,self.case.training.local_shape)
            return self.drawing
        with (patch('cadence.local_noise_scatter.estimate_local_noise_scatter',side_effect=scatter) as noise,
              patch('cadence.noise_ridge_integer_drawing.fit_noise_ridge_integer_drawing',side_effect=fit) as model,
              patch('probes.probe_color_line_recovery.novel_backgrounds',side_effect=AssertionError('evaluation leak'))):
            _,frozen=fit_partition(self.case.training,adapter=noise_ridge_adapter)
        self.assertEqual(seen_scatter,list(self.case.training.source_ids))
        self.assertEqual(seen_fit,seen_scatter)
        self.assertFalse(set(seen_fit)&set(self.case.heldout.source_ids))
        self.assertIs(model.call_args.kwargs['noise_scatter'],estimate)
        self.assertIs(model.call_args.kwargs['noise_calibration'],noise.call_args.kwargs['calibration'])
        self.assertEqual(asdict(model.call_args.kwargs['color_line_config']),
                         asdict(ColorLineIntegerConfig(optimizer='newton')))
        self.assertEqual(model.call_args.kwargs['noise_calibration'].pooled_sigma,
                         frozen['calibration']['pooled_sigma'])
        self.assertTrue(model.call_args.kwargs['outside_known'])
        self.assertEqual(set(model.call_args.kwargs),
                         {'config','noise_calibration','noise_scatter','color_line_config','outside_known'})

    def test_noise_ridge_rejects_unreliable_calibration_before_replaying_training(self):
        with (patch('cadence.local_noise_scatter.estimate_local_noise_scatter') as scatter,
              patch('cadence.noise_ridge_integer_drawing.fit_noise_ridge_integer_drawing') as fit):
            with self.assertRaisesRegex(ValueError,'reliable training-only'):
                noise_ridge_adapter(iter(()),self.case.training.local_shape,
                                     config=None,calibration=SimpleNamespace(reliable=False))
        scatter.assert_not_called()
        fit.assert_not_called()

    def test_correlation_adapter_changes_only_the_scatter_aggregation_keyword(self):
        captures=[]
        estimate=object()
        def fit(observations,shape,**kwargs):
            captures.append((tuple(o.source_id for o in observations),shape,kwargs))
            return self.drawing
        with (patch('cadence.local_noise_scatter.estimate_local_noise_scatter',return_value=estimate) as scatter,
              patch('cadence.noise_ridge_integer_drawing.fit_noise_ridge_integer_drawing',side_effect=fit)):
            fit_partition(self.case.training,adapter=noise_ridge_adapter)
            fit_partition(self.case.training,adapter=noise_ridge_correlation_adapter)
        first,second=scatter.call_args_list
        self.assertNotIn('aggregation',first.kwargs)
        self.assertEqual(second.kwargs['aggregation'],'correlation')
        self.assertEqual(first.kwargs['radius'],second.kwargs['radius'])
        self.assertEqual(first.kwargs['calibration'].summary(),second.kwargs['calibration'].summary())
        self.assertEqual(captures[0][:2],captures[1][:2])
        self.assertEqual(captures[1][0],tuple(self.case.training.source_ids))
        for key in ('config','color_line_config','outside_known'):
            self.assertEqual(captures[0][2][key],captures[1][2][key])
        self.assertIs(captures[0][2]['noise_scatter'],estimate)
        self.assertIs(captures[1][2]['noise_scatter'],estimate)

    def test_all_six_cases_calibrate_from_small_training_images(self):
        for case in color_line_cases():
            _,frozen=fit_partition(case.training)
            self.assertTrue(frozen['calibration']['reliable'],case.name)
            self.assertEqual(frozen['training_source_ids'],list(case.training.source_ids))
            self.assertEqual(frozen['calibration']['diagnostics']['source_ids'],list(case.training.source_ids))
            json.dumps(frozen,allow_nan=False)

    def test_unknown_and_undefined_foreground_color_are_not_silent_zeros(self):
        region=np.ones((2,2),bool)
        score=region_score(np.ones((2,2)),np.zeros((2,2)),np.zeros((2,2),bool),region,.01)
        self.assertEqual(score['unknown'],4)
        self.assertIsNone(score['maximum_error'])
        self.assertFalse(score['within_tolerance'])
        collapsed=replace(self.drawing,alpha=np.zeros_like(self.drawing.alpha),
                           premultiplied=np.zeros_like(self.drawing.premultiplied))
        canonical=canonical_scores(self.case.truth,collapsed)
        color=canonical['foreground']['foreground_color']
        self.assertGreater(color['undefined_at_zero_estimated_alpha'],0)
        self.assertEqual(color['supported'],0)
        self.assertIsNone(color['maximum_error'])
        self.assertFalse(color['within_tolerance'])
        self.assertEqual(canonical['never_visible']['alpha']['unknown'],9)

    def test_regions_partition_visible_screen_and_hidden_remains_unknown_canonically(self):
        result=score_case(self.case,self.drawing)
        for partition in result['partitions'].values():
            for row in partition['frames']:
                scores=row['clean_reference']
                self.assertEqual(scores['screen_unoccluded']['pixels']+row['supplied_front_pixels_excluded'],row['viewport_pixels'])
                self.assertEqual(sum(scores[name]['pixels'] for name in
                    ('target_foreground','target_transparent','outside_canvas')),scores['screen_unoccluded']['pixels'])
        self.assertEqual(result['canonical']['never_visible']['alpha']['unknown'],9)
        np.testing.assert_array_equal(self.drawing.observation_count[self.case.truth.regions['never_visible']],0)

    def test_constant_background_cannot_pass_by_omitting_unsupported_foreground(self):
        case=make_color_line_case(background='constant')
        drawing,_=fit_partition(case.training)
        result=score_case(case,drawing)
        foreground=result['partitions']['heldout']['summary']['clean_reference']['target_foreground']
        self.assertGreater(foreground['unknown'],0)
        self.assertFalse(foreground['within_tolerance'])
        self.assertFalse(result['rendered_signal_accepted'])

    def test_novel_backgrounds_expose_latent_errors_without_pruning_unknown(self):
        case=make_color_line_case(background='weak',noise='shared_bgr')
        drawing,_=fit_partition(case.training)
        result=score_case(case,drawing)
        heldout=result['partitions']['heldout']['summary']['clean_reference']['screen_unoccluded']
        self.assertLess(heldout['maximum_error'],4.)
        novel=result['novel_backgrounds']['summary']['all']
        self.assertGreater(novel['maximum_error'],50.)
        self.assertEqual(novel['unknown'],36)
        self.assertFalse(novel['within_tolerance'])
        self.assertEqual(set(novel_backgrounds(drawing.alpha.shape)),{'dark','light','green','checker'})

    def test_aggregate_weights_pixels_and_retains_unknown(self):
        first=region_score(np.full((1,1),2.),np.zeros((1,1)),np.ones((1,1),bool),np.ones((1,1),bool),1.)
        second=region_score(np.full((1,3),4.),np.zeros((1,3)),np.array([[True,True,False]]),np.ones((1,3),bool),1.)
        score=aggregate_scores([first,second])
        self.assertAlmostEqual(score['mean_error'],10/3)
        self.assertEqual(score['unknown'],1)
        self.assertEqual(score['pixels_over_tolerance'],3)

    def test_run_archives_all_inputs_and_freezes_training_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'case'
            result=run_case(self.case,out,method='baseline')
            frozen=json.loads((out/'training-frozen.json').read_text())
            self.assertEqual(len(list((out/'observations').glob('*.npz'))),12)
            self.assertEqual(set(map(int,frozen['training_sha256'])),set(self.case.training.source_ids))
            self.assertTrue((out/'diagnostic.png').is_file())
            self.assertTrue((out/'worst-novel.npz').is_file())
            self.assertTrue(result['development_control'])
            json.dumps(result,allow_nan=False)

    def test_suite_does_not_label_source_context_success_as_overall_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('probes.probe_color_line_recovery.color_line_cases',return_value=[self.case]):
                report=run_suite(Path(directory)/'suite')
            row=report['cases'][self.case.name]
            self.assertNotIn('accepted',row)
            self.assertTrue(row['source_context_reconstruction_accepted'])
            self.assertFalse(row['novel_backgrounds']['within_tolerance'])
            self.assertEqual(row['novel_backgrounds']['unknown'],36)

    def test_noise_ridge_suite_archives_its_new_producers_and_keeps_novel_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'suite'
            with patch('probes.probe_color_line_recovery.color_line_cases',return_value=[self.case]):
                report=run_suite(out,method='noise_ridge')
            self.assertEqual(report['status'],'complete')
            self.assertEqual(report['method'],'noise_ridge')
            for name in ('cadence/local_noise_scatter.py','cadence/noise_ridge_integer_drawing.py',
                         'cadence/color_line_integer_drawing.py','cadence/profiled_box_newton.py'):
                self.assertIn(name,report['producer_sha256'])
                self.assertEqual((out/'producers'/name).read_bytes(),Path(name).read_bytes())
            row=report['cases'][self.case.name]
            self.assertNotIn('accepted',row)
            self.assertEqual(row['novel_backgrounds']['unknown'],36)
            self.assertFalse(row['novel_backgrounds']['within_tolerance'])
            with np.load(out/self.case.name/'drawing.npz') as drawing:
                for name in ('premultiplied','alpha','supported','observation_count','information_ratio'):
                    self.assertEqual(drawing[name].tobytes(),getattr(self.drawing,name).tobytes())


if __name__=='__main__':
    unittest.main()
