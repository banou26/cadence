import copy
import unittest

import numpy as np

from probes.source_context_diagnostic import analyze_source_contexts


class SourceContextDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.background = np.asarray([[[30., 70., 120.], [65., 110., 150.],
            [100., 150., 180.], [160., 190., 210.]]])
        self.corrected = .6*np.asarray([90., 120., 160.])+.4*self.background
        self.visible = np.ones((1, 4), bool)
        self.precision = np.asarray([[1.4, .2, -.1], [.2, .9, .1], [-.1, .1, .7]])

    def run_case(self, **changes):
        args = dict(background=self.background, corrected=self.corrected,
            visible=self.visible, precision=self.precision)
        args.update(changes)
        return analyze_source_contexts(**args)

    def test_inputs_are_preserved_and_result_is_deterministic(self):
        original = [value.copy() for value in (self.background, self.corrected, self.visible, self.precision)]
        first, second = self.run_case(), self.run_case()
        self.assertEqual(first, second)
        for old, current in zip(original, (self.background, self.corrected, self.visible, self.precision)):
            self.assertEqual(old.tobytes(), current.tobytes())
        self.assertTrue(first['points'][0]['all_contexts_strictly_predictive'])
        self.assertAlmostEqual(first['points'][0]['full_alpha'], .6, places=12)

    def test_batch_does_not_change_individual_diagnostics(self):
        backgrounds = np.concatenate((self.background, self.background[:, ::-1]), axis=0)
        corrected = np.concatenate((self.corrected, self.corrected[:, ::-1]), axis=0)
        batched = self.run_case(background=backgrounds, corrected=corrected, visible=np.ones((2, 4), bool))
        for index in range(2):
            single = self.run_case(background=backgrounds[index:index+1], corrected=corrected[index:index+1])
            self.assertEqual(single['points'][0], batched['points'][index])

    def test_exact_groups_do_not_round_nearby_values(self):
        background = np.repeat(self.background[:, :1], 4, axis=1)
        background[0, :, 0] += np.arange(4)*2**-28
        result = self.run_case(background=background, corrected=.6*100+.4*background)
        point = result['points'][0]
        self.assertEqual(point['exact_context_count'], 4)
        self.assertFalse(point['full_numerically_resolved'])
        self.assertFalse(point['all_contexts_informative'])
        self.assertIsNone(point['full_alpha'])
        self.assertTrue(all(not row['numerically_resolved'] for row in point['contexts']))

    def test_invalid_inputs_fail_closed(self):
        cases = [dict(visible=self.visible.astype(np.uint8)), dict(visible=np.zeros((1, 4), bool)),
            dict(background=self.background[..., :2]), dict(corrected=np.zeros((1, 3, 3))),
            dict(precision=np.ones((3, 3))), dict(precision=np.diag([1., 1., -1.])),
            dict(precision=np.asarray([[1., .5, 0], [0, 1., 0], [0, 0, 1.]])),
            dict(source_ids=[0, 1, 1, 3]), dict(source_ids=[0, 2, 1, 3]),
            dict(source_ids=[0, 1, 2, -1]), dict(source_ids=[0., 1., 2., 3.])]
        for changes in cases:
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                self.run_case(**changes)
        for key in ('background', 'corrected', 'precision'):
            bad = copy.deepcopy(getattr(self, key))
            bad.flat[0] = np.nan
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_case(**{key: bad})

    def test_source_ids_and_visibility_stay_explicit(self):
        result = self.run_case(source_ids=[10, 20, 30, 40], visible=np.asarray([[True, False, True, True]]))
        point = result['points'][0]
        self.assertEqual(point['source_ids'], [10, 30, 40])
        self.assertEqual(point['exact_context_count'], 3)
        self.assertEqual(sorted(sid for row in point['contexts'] for sid in row['source_ids']), [10, 30, 40])

    def test_conditioned_values_are_not_clipped(self):
        corrected = self.corrected.copy()
        corrected[0, :, 0] = -2.
        corrected[0, :, 2] = 257.
        result = self.run_case(corrected=corrected)
        self.assertTrue(np.isfinite(result['points'][0]['full_source_sse']))
        self.assertGreater(result['points'][0]['full_source_sse'], 0.)

    def test_empty_selected_set_has_no_claims(self):
        result = self.run_case(background=np.zeros((0, 4, 3)), corrected=np.zeros((0, 4, 3)),
            visible=np.zeros((0, 4), bool))
        self.assertEqual(result['points'], [])
        self.assertEqual(result['summary']['all_contexts_strictly_predictive'], 0)


if __name__ == '__main__':
    unittest.main()
