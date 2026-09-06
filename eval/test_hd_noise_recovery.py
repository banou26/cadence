"""Training isolation and explicit coverage for the separate noisy HD experiment."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation, InverseConfig, InverseDrawing, _readonly
from probes.probe_hd_noise_recovery import TrainingStream, accepted_recovery, apply_material_support, fit_treatment
from probes.probe_decomposition import reconstruction_score


class HDNoiseRecoveryTests(unittest.TestCase):
    def observation(self, index, value=70):
        return CompositeObservation(index, 'a', index / 24,
            np.full((3, 4, 3), value, np.float32), np.full((3, 4, 3), 40, np.float32),
            np.eye(3), np.ones((3, 4), bool))

    def case(self):
        observations = {index: self.observation(index) for index in (0, 2)}
        return SimpleNamespace(source_ids=(0, 1, 2), training_source_ids=(0, 2), heldout_source_ids=(1,),
            drawing_ids=('a',), local_shape=(3, 4), drawing_id_at_source=lambda index: 'a',
            source_observation=observations.__getitem__,
            input_observations=lambda identity: iter(observations.values()))

    def test_calibration_pass_and_per_drawing_pass_have_identical_training_bytes(self):
        stream = TrainingStream(self.case())
        first = list(stream.observations())
        hashes = stream.fingerprints.copy()
        second = list(stream.observations('a'))
        self.assertEqual([item.source_id for item in first], [0, 2])
        self.assertEqual([item.source_id for item in second], [0, 2])
        self.assertEqual(stream.fingerprints, hashes)
        for item in first + second:
            self.assertFalse(item.image.flags.writeable)

    def test_changed_training_pixels_fail_before_yield(self):
        case = self.case()
        stream = TrainingStream(case)
        list(stream.observations('a'))
        case.input_observations = lambda identity: iter([self.observation(0, 71), self.observation(2)])
        with self.assertRaisesRegex(ValueError, 'changed between passes'):
            next(stream.observations('a'))

    def test_holdout_and_duplicate_observations_fail_before_yield(self):
        case = self.case()
        case.input_observations = lambda identity: iter([self.observation(1)])
        with self.assertRaisesRegex(ValueError, 'nontraining'):
            next(TrainingStream(case).observations('a'))
        case.input_observations = lambda identity: iter([self.observation(0), self.observation(0)])
        values = TrainingStream(case).observations('a')
        self.assertEqual(next(values).source_id, 0)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            next(values)

    def test_missing_training_view_and_overlapping_partition_fail(self):
        case = self.case()
        case.input_observations = lambda identity: iter([self.observation(0)])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            list(TrainingStream(case).observations('a'))
        case.heldout_source_ids = (0, 1)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            TrainingStream(case)

    def test_undeclared_sources_are_not_silently_counted_as_holdout(self):
        case = self.case()
        case.source_ids = (0, 1, 2, 3)
        with self.assertRaisesRegex(ValueError, 'partition all sources'):
            TrainingStream(case)

    def test_successful_image_scores_cannot_hide_rank_deficiency(self):
        drawing = SimpleNamespace(report=dict(solver=dict(converged=True),
                                               global_observability=dict(status='rank_deficient')))
        pixels = np.zeros((2, 2, 3), np.float32)
        scores = [reconstruction_score(pixels, pixels, np.ones((2, 2), bool), tolerance=.01)]
        partitions = {name: dict(clean_summary=dict(all_frames_accepted=True),
                                  measurement_summary=dict(all_frames_accepted=True))
                      for name in ('training', 'heldout')}
        self.assertFalse(accepted_recovery({'a': drawing}, scores, partitions))
        drawing.report['global_observability']['status'] = 'full_rank'
        self.assertTrue(accepted_recovery({'a': drawing}, scores, partitions))

    def test_support_treatment_keeps_coverage_and_baseline_immutable(self):
        supported = np.ones((3, 4), bool)
        supported[0, 0] = False
        drawing = InverseDrawing('a', _readonly(np.full((3, 4, 3), 80., np.float32)),
            _readonly(np.full((3, 4), .5, np.float32)), _readonly(supported),
            _readonly(np.full((3, 4), 3)), _readonly(np.full((3, 4), .1)), True,
            dict(solver=dict(converged=True, equation_rms=1.)))
        mask = np.zeros((3, 4), bool)
        mask[1, 2] = True
        proposal = SimpleNamespace(inferred_transparent=mask, report=dict(guarantee=False))
        result = apply_material_support(drawing, proposal)
        self.assertIs(result.supported, drawing.supported)
        self.assertIs(result.observation_count, drawing.observation_count)
        self.assertIs(result.information_ratio, drawing.information_ratio)
        self.assertEqual(result.alpha[1, 2], 0)
        np.testing.assert_array_equal(result.premultiplied[1, 2], 0)
        np.testing.assert_array_equal(result.alpha[~mask], drawing.alpha[~mask])
        np.testing.assert_array_equal(drawing.alpha, .5)
        self.assertFalse(result.alpha.flags.writeable)
        self.assertNotIn('treatment', drawing.report)
        self.assertFalse(result.report['support_proposal']['guarantee'])
        self.assertIn('baseline', result.report['fit_statistic_scope'])

    def test_support_fit_uses_only_training_and_no_evaluation_truth(self):
        consumed = []

        def consume(values, shape, **kwargs):
            consumed.append([value.source_id for value in values])
            return 'proposal-or-drawing'

        with patch('probes.probe_hd_noise_recovery.fit_integer_drawing', side_effect=consume), \
                patch('probes.probe_hd_noise_recovery.infer_material_support', side_effect=consume), \
                patch('builtins.print'):
            # A mock result only needs the fitter report; there is deliberately
            # no truth attribute on the case presented to the training adapter.
            result = SimpleNamespace(report=dict(solver=dict(converged=True)))
            with patch('probes.probe_hd_noise_recovery.apply_material_support', return_value=result):
                drawings, hashes, calibration = fit_treatment(self.case(), 'support', InverseConfig())
        self.assertEqual(consumed, [[0, 2], [0, 2]])
        self.assertEqual(set(hashes), {0, 2})
        self.assertIsNone(calibration)
        self.assertIs(drawings['a'], result)

    def test_spatial_solvers_share_only_chronological_training_calibration(self):
        for method, module, function in (
                ('spatial', 'cadence.spatial_integer_drawing', 'fit_spatial_integer_drawing'),
                ('preconditioned', 'cadence.preconditioned_integer_drawing', 'fit_preconditioned_integer_drawing')):
            consumed = []
            calibration = SimpleNamespace(reliable=True, summary=lambda: dict(sigma=1.7))
            drawing = SimpleNamespace(report=dict(solver=dict(converged=True)))

            def calibrate(values):
                consumed.append(('calibration', [value.source_id for value in values]))
                return calibration

            def fit(values, shape, **kwargs):
                consumed.append(('fit', [value.source_id for value in values]))
                self.assertIs(kwargs['noise_calibration'], calibration)
                return drawing

            with self.subTest(method=method), \
                    patch.dict('sys.modules', {module: SimpleNamespace(**{function: fit})}), \
                    patch('probes.probe_hd_noise_recovery.calibrate_noise', side_effect=calibrate), \
                    patch('builtins.print'):
                drawings, hashes, measured = fit_treatment(self.case(), method, InverseConfig())
            self.assertEqual(consumed, [('calibration', [0, 2]), ('fit', [0, 2])])
            self.assertEqual(set(hashes), {0, 2})
            self.assertEqual(measured, dict(sigma=1.7))
            self.assertIs(drawings['a'], drawing)


if __name__ == '__main__':
    unittest.main()
