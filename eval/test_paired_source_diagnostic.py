"""Numerical/API controls for local paired-source diagnostics, not rendering."""
from copy import deepcopy
import json
import unittest

import numpy as np

from probes.paired_source_diagnostic import analyze_paired_sources, compute_held_exclusion


def packet():
    backgrounds = np.array([
        [[30, 50, 70], [80, 100, 120], [110, 140, 160], [150, 170, 180],
         [180, 190, 210], [210, 220, 230], [50, 70, 90]],
        [[40, 60, 80], [90, 110, 130], [120, 150, 170], [160, 180, 190],
         [190, 200, 220], [220, 230, 240], [60, 80, 100]]], np.float64)[None]
    alpha = np.array([.6, .75])
    p = np.array([[42., 60., 90.], [90., 120., 150.]])
    image = p[None, :, None]+(1-alpha)[None, :, None, None]*backgrounds
    return dict(background=backgrounds, corrected=image,
        visible=np.ones(backgrounds.shape[:-1], bool),
        precision=np.array([[1.4, .2, -.1], [.2, .9, .1], [-.1, .1, .7]]),
        source_ids=np.arange(7), drawing_ids=['a']*7,
        source_indices=np.array([0]), target_indices=np.array([1]))


class PairedSourceDiagnosticTests(unittest.TestCase):
    def test_immutable_deterministic_and_json_finite(self):
        values = packet()
        saved = deepcopy(values)
        first, second = analyze_paired_sources(**values), analyze_paired_sources(**values)
        self.assertEqual(first, second)
        json.dumps(first, allow_nan=False)
        for name in values:
            if isinstance(values[name], np.ndarray):
                self.assertEqual(values[name].tobytes(), saved[name].tobytes())
            else:
                self.assertEqual(values[name], saved[name])
        self.assertFalse(first['winner_selected'])
        self.assertFalse(first['output_modified'])
        self.assertEqual(first['summary']['available'], 1)

    def test_per_side_losses_and_all_four_pair_predictions_match_direct_equations(self):
        values = packet()
        point = analyze_paired_sources(**values)['points'][0]
        b, image, w = values['background'][0], values['corrected'][0], values['precision']
        train = np.array([True, False, True, True, True, True, True])
        observed = image[0, 1]-image[1, 0]
        for side, name, endpoint in ((0, 'query', 1), (1, 'donor', 0)):
            result = point['sides'][name]
            self.assertEqual(result['endpoint_in_training'], side == 1)
            for model, fit in result['fits'].items():
                p = np.asarray(fit['premultiplied_bgr'])
                prediction = p+(1-fit['alpha'])*b[side]
                residual = prediction-image[side]
                expected_train = sum(float(row@w@row) for row in residual[train])
                self.assertAlmostEqual(fit['training_sse'], expected_train, places=8)
                self.assertAlmostEqual(fit['held_sse'], float(residual[1]@w@residual[1]), places=8)
                self.assertAlmostEqual(fit['endpoint_sse'], float(residual[endpoint]@w@residual[endpoint]), places=8)
                np.testing.assert_allclose(fit['endpoint_prediction_bgr'], prediction[endpoint], atol=1e-12, rtol=0)
        for combination, result in point['combinations'].items():
            query = point['sides']['query']['fits']['profile' if combination[0] == 'F' else 'opaque']
            donor = point['sides']['donor']['fits']['profile' if combination[1] == 'F' else 'opaque']
            residual = observed-(np.asarray(query['endpoint_prediction_bgr'])-donor['endpoint_prediction_bgr'])
            self.assertAlmostEqual(result['paired_sse'], float(residual@w@residual), places=8)
            self.assertGreaterEqual(result['arithmetic_allowance'], 0.)
            self.assertEqual(result['difference_from_OO'],
                result['paired_sse']-point['combinations']['OO']['paired_sse'])
        self.assertLess(point['combinations']['FF']['paired_sse'], 1e-20)

    def test_signed_interaction_is_not_assumed_submodular(self):
        for positive in (False, True):
            values = packet()
            if positive:
                b = np.array([[80., 230., 40., 60., 100., 120., 140.],
                              [10., 80., 100., 120., 140., 160., 180.]])
                values['background'] = np.broadcast_to(b[None, ..., None], (1, 2, 7, 3)).copy()
                values['corrected'] = 50.+.4*values['background']
            point = analyze_paired_sources(**values)['points'][0]
            interaction = point['interaction']
            self.assertEqual(interaction['sign'], 'positive' if positive else 'negative')
            self.assertFalse(interaction['submodularity_assumed'])
            self.assertLessEqual(abs(interaction['value']-interaction['value_from_losses']),
                                 interaction['arithmetic_allowance'])
            if positive:
                self.assertGreater(interaction['value'], interaction['arithmetic_allowance'])
            else:
                self.assertLess(interaction['value'], -interaction['arithmetic_allowance'])

    def test_batch_preserves_individual_fits(self):
        values = packet()
        for name in ('background', 'corrected', 'visible'):
            values[name] = np.repeat(values[name], 2, axis=0)
        values['corrected'][1, 0, :, 1] += .125
        values['source_indices'] = np.array([0, 0])
        values['target_indices'] = np.array([1, 1])
        result = analyze_paired_sources(**values)
        for index in range(2):
            one = deepcopy(values)
            for name in ('background', 'corrected', 'visible', 'source_indices', 'target_indices'):
                one[name] = one[name][index:index+1]
            expected = analyze_paired_sources(**one)['points'][0]
            expected['pair_index'] = index
            self.assertEqual(result['points'][index], expected)

    def test_empty_witness_set_is_available_as_an_empty_diagnostic(self):
        values = packet()
        for name in ('background', 'corrected', 'visible', 'source_indices', 'target_indices'):
            values[name] = values[name][:0]
        result = analyze_paired_sources(**values)
        self.assertEqual(result['points'], [])
        self.assertEqual(result['summary']['available'], 0)
        self.assertEqual(result['summary']['fitted_local_profiles'], 0)

    def test_nearconstant_formally_distinct_backgrounds_abstain(self):
        values = packet()
        for side in range(2):
            values['background'][0, side] = 100.+np.arange(7)[:, None]*2**-28
        values['corrected'] = 50.+.4*values['background']
        point = analyze_paired_sources(**values)['points'][0]
        self.assertEqual(point['status'], 'unavailable')
        self.assertIn('query_training_numerically_unresolved', point['unavailable_reasons'])
        self.assertIn('donor_training_numerically_unresolved', point['unavailable_reasons'])
        self.assertIsNone(point['combinations'])

    def test_corrected_values_outside_code_range_are_not_clipped(self):
        values = packet()
        values['corrected'][0, 0, :, 0] = -2.
        values['corrected'][0, 0, :, 2] = 257.
        point = analyze_paired_sources(**values)['points'][0]
        self.assertEqual(point['status'], 'available')
        fit = point['sides']['query']['fits']['opaque']
        prediction = np.asarray(fit['premultiplied_bgr'])
        residual = prediction-values['corrected'][0, 0, 1]
        self.assertAlmostEqual(fit['endpoint_sse'], float(residual@values['precision']@residual), places=8)
        self.assertGreater(fit['endpoint_sse'], 0.)

    def test_explicit_nuisance_holdout_must_match_original_context_union(self):
        values = packet()
        held = compute_held_exclusion(values['background'], values['visible'],
            **{name: values[name] for name in ('source_ids', 'drawing_ids', 'source_indices', 'target_indices')})
        values['held_excluded'] = held['held_excluded']
        self.assertEqual(analyze_paired_sources(**values)['summary']['available'], 1)
        values['held_excluded'][0, 3] = True
        with self.assertRaisesRegex(ValueError, 'nuisance fold differs'):
            analyze_paired_sources(**values)

    def test_malformed_inputs_fail_closed(self):
        changes = [dict(visible=np.ones((1, 2, 7), np.uint8)),
            dict(corrected=np.zeros((1, 2, 6, 3))), dict(background=np.zeros((1, 3, 7, 3))),
            dict(source_ids=np.arange(7, dtype=float)), dict(source_ids=[0, 1, 1, 3, 4, 5, 6]),
            dict(source_ids=[0, 2, 3, 4, 5, 6, 7]), dict(source_indices=[-1]),
            dict(source_indices=[False]), dict(target_indices=[0]), dict(target_indices=[7]),
            dict(target_indices=[1.]), dict(drawing_ids=['a', 'b', 'a', 'a', 'a', 'a', 'a']),
            dict(drawing_ids=['a']*6), dict(drawing_ids=['']*7),
            dict(precision=np.ones((3, 3))), dict(precision=np.diag([1., 1., -1.])),
            dict(precision=np.array([[1., .2, 0], [0, 1., 0], [0, 0, 1.]])),
            dict(correction_available=np.ones((1, 2, 7), np.uint8)),
            dict(held_excluded=np.zeros((1, 7), np.uint8))]
        for change in changes:
            values = packet()
            values.update(change)
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                analyze_paired_sources(**values)
        for field in ('background', 'corrected', 'precision'):
            values = packet()
            values[field].flat[0] = np.nan
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze_paired_sources(**values)

    def test_other_art_equations_cannot_enter_same_art_pair(self):
        values = packet()
        values['drawing_ids'][4] = 'b'
        with self.assertRaisesRegex(ValueError, 'visible source equations'):
            analyze_paired_sources(**values)
        values['visible'][:, :, 4] = False
        result = analyze_paired_sources(**values)['points'][0]
        self.assertEqual(result['status'], 'available')
        self.assertNotIn(4, result['sides']['query']['training_source_ids'])

    def test_finite_but_overflowing_evaluation_is_not_reported_as_a_numeric_score(self):
        values = packet()
        values['corrected'][0, 0, 1] = 1e200
        with np.errstate(over='ignore', invalid='ignore'), self.assertRaisesRegex(ValueError, 'finite nonnegative'):
            analyze_paired_sources(**values)


if __name__ == '__main__':
    unittest.main()
