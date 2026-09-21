import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_admission import (EXACT, GATE, SCORED, calibration, stream_groups,
    summarize_group, sweep, totals, union_bound_sigma)


ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT/'work/regression/source-diagnostics/moving-context-mean-validation-v3'


def _scored(predicted, realized, *, samples=128, bad=0, maximum=1., training=256):
    return dict(status=SCORED, predicted_rmse=[predicted]*3, validation_rmse=[realized]*3,
        samples=samples, training_samples=training, maximum_absolute_error=maximum,
        bad_over_four=bad)


def _group(index, occurrences, paired, fixed=None, wrong=None):
    return dict(group=index, occurrences=occurrences, modes=dict(paired=paired,
        fixed_screen=fixed if fixed is not None else paired,
        wrong_held_offset=wrong if wrong is not None else paired))


def _write(path, groups, *, tail=True):
    body = json.dumps(dict(key='synthetic', scores=groups, status='complete'), sort_keys=True, indent=1)
    path.write_text(body if tail else body[:body.index('"status"')])
    return path


class StreamTests(unittest.TestCase):
    def test_streams_every_group_in_order(self):
        groups = [_group(index, index+1, _scored(.1*index+.1, .1*index)) for index in range(40)]
        with tempfile.TemporaryDirectory() as directory:
            path = _write(Path(directory)/'validation.json', groups)
            self.assertEqual(list(stream_groups(path)), groups)

    def test_matches_json_load_on_a_real_report(self):
        # The whole point of the streamer is to avoid loading these files, so
        # the control is that on one small enough to load it returns exactly
        # what the loader does, element for element.
        path = REAL/'courtyard-lift-grain/validation.json'
        if not path.exists():
            self.skipTest('validation run not present')
        with path.open() as stream:
            expected = json.load(stream)['scores']
        streamed = list(stream_groups(path))
        self.assertEqual(len(streamed), len(expected))
        self.assertEqual(streamed, expected)

    def test_refuses_a_truncated_or_absent_array(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(Path(directory)/'cut.json', [_group(0, 1, _scored(.2, .2))], tail=False)
            with self.assertRaises(ValueError):
                list(stream_groups(path))
            other = Path(directory)/'none.json'
            other.write_text(json.dumps(dict(status='complete')))
            with self.assertRaises(ValueError):
                list(stream_groups(other))

    def test_empty_array_yields_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write(Path(directory)/'empty.json', [])
            self.assertEqual(list(stream_groups(path)), [])


class SummaryTests(unittest.TestCase):
    def test_exact_and_scored_modes_are_kept_apart(self):
        group = _group(3, 7, _scored(.5, .6, samples=64, bad=2, maximum=4.5),
            fixed=dict(status=EXACT))
        record = summarize_group(group)
        self.assertEqual(record['occurrences'], 7)
        self.assertEqual(record['modes']['fixed_screen'], dict(status=EXACT))
        paired = record['modes']['paired']
        self.assertEqual((paired['predicted'], paired['realized'], paired['bad']), (.5, .6, 2))
        self.assertEqual(paired['samples'], 64)

    def test_channel_maximum_is_what_the_rule_reads(self):
        entry = dict(status=SCORED, predicted_rmse=[.1, .9, .3], validation_rmse=[1., .2, .4],
            samples=8, training_samples=16, maximum_absolute_error=2., bad_over_four=0)
        record = summarize_group(_group(0, 1, entry))
        self.assertEqual(record['modes']['paired']['predicted'], .9)
        self.assertEqual(record['modes']['paired']['realized'], 1.)

    def test_missing_mode_and_unknown_status_raise(self):
        with self.assertRaises(ValueError):
            summarize_group(dict(group=0, occurrences=1, modes=dict(paired=_scored(.1, .1))))
        with self.assertRaises(ValueError):
            summarize_group(_group(0, 1, dict(status='something_else')))


class BoundTests(unittest.TestCase):
    def test_sigma_shrinks_as_the_number_of_chances_grows(self):
        few, many = union_bound_sigma(1000, 1e-3), union_bound_sigma(10**8, 1e-3)
        self.assertLess(many, few)
        self.assertLess(few, GATE)
        self.assertGreater(many, 0)

    def test_the_returned_sigma_sits_on_the_budget(self):
        import math
        for tests, budget in ((10**8, 1e-3), (9*10**7, 1e-2), (10**4, .5)):
            sigma = union_bound_sigma(tests, budget)
            self.assertAlmostEqual(math.erfc(GATE/(sigma*math.sqrt(2.)))*tests, budget, delta=budget*1e-6)

    def test_refuses_a_budget_outside_the_range(self):
        for tests, budget in ((0, .1), (10, 0.), (10, 10.)):
            with self.assertRaises(ValueError):
                union_bound_sigma(tests, budget)


class SweepTests(unittest.TestCase):
    def setUp(self):
        # Two admissible groups and one wide one, with controls that
        # underpredict their own realized spread by a factor of five.
        self.records = [summarize_group(_group(0, 100, _scored(.2, .21, bad=0, maximum=1.5),
                fixed=_scored(.04, .2, bad=0, maximum=1.5), wrong=_scored(.04, .2, bad=0, maximum=1.5))),
            summarize_group(_group(1, 50, _scored(.4, .38, bad=0, maximum=2.),
                fixed=_scored(.08, .4, bad=0, maximum=2.), wrong=_scored(.08, .4, bad=0, maximum=2.))),
            summarize_group(_group(2, 7, _scored(1.2, 1.3, bad=3, maximum=5.1),
                fixed=_scored(.24, 1.3, bad=3, maximum=5.1), wrong=_scored(.24, 1.3, bad=3, maximum=5.1)))]

    def test_threshold_selects_groups_by_paired_prediction(self):
        rows = {row['threshold']: row for row in sweep(self.records, (.1, .3, .5, 2.))}
        self.assertEqual((rows[.1]['groups'], rows[.1]['occurrences']), (0, 0))
        self.assertEqual((rows[.3]['groups'], rows[.3]['occurrences']), (1, 100))
        self.assertEqual((rows[.5]['groups'], rows[.5]['occurrences']), (2, 150))
        self.assertEqual((rows[2.]['groups'], rows[2.]['occurrences']), (3, 157))

    def test_the_bad_group_only_enters_at_the_wide_threshold(self):
        rows = {row['threshold']: row for row in sweep(self.records, (.5, 2.))}
        self.assertEqual(rows[.5]['paired']['bad'], 0)
        self.assertEqual(rows[.5]['paired']['maximum'], 2.)
        self.assertEqual(rows[2.]['paired']['bad'], 3)
        self.assertEqual(rows[2.]['paired']['maximum'], 5.1)

    def test_controls_are_reported_over_the_same_admitted_groups(self):
        row = sweep(self.records, (.5,))[0]
        self.assertEqual(row['paired']['samples'], row['fixed_screen']['samples'])
        self.assertAlmostEqual(row['paired']['worst_ratio'], 1.05)
        self.assertAlmostEqual(row['fixed_screen']['worst_ratio'], 5.)
        self.assertAlmostEqual(row['wrong_held_offset']['worst_ratio'], 5.)

    def test_exact_groups_are_never_admitted_by_the_sweep(self):
        records = self.records+[summarize_group(_group(3, 999, dict(status=EXACT)))]
        row = sweep(records, (2.,))[0]
        self.assertEqual(row['occurrences'], 157)

    def test_calibration_separates_the_true_lag_set_from_the_controls(self):
        paired = calibration(self.records, 'paired')
        control = calibration(self.records, 'fixed_screen')
        self.assertEqual(paired['groups'], 3)
        self.assertLess(paired['worst'], 1.1)
        self.assertAlmostEqual(control['worst'], 5.4166666, places=5)
        self.assertGreater(control['mean'], 4.9)
        self.assertLess(paired['mean'], 1.1)

    def test_totals_split_exact_from_scored(self):
        records = self.records+[summarize_group(_group(3, 999, dict(status=EXACT)))]
        result = totals(records)
        self.assertEqual(result['occurrences'], 1156)
        self.assertEqual(result['paired']['exact_occurrences'], 999)
        self.assertEqual(result['paired']['scored_occurrences'], 157)
        self.assertEqual(result['paired']['bad'], 3)


if __name__ == '__main__':
    unittest.main()


class StoreTests(unittest.TestCase):
    def setUp(self):
        from cadence.fable_grain_admission import GroupStore
        self.records = [summarize_group(_group(0, 100, _scored(.2, .21, samples=64, maximum=1.5),
                fixed=_scored(.04, .2, samples=64, maximum=1.5),
                wrong=_scored(.05, .3, samples=64, maximum=1.6))),
            summarize_group(_group(1, 50, _scored(.4, .38, samples=32, maximum=2.),
                fixed=dict(status=EXACT), wrong=_scored(.08, .4, samples=32, maximum=2.))),
            summarize_group(_group(2, 7, _scored(1.2, 1.3, samples=16, bad=3, maximum=5.1),
                fixed=_scored(.24, 1.3, samples=16, bad=3, maximum=5.1),
                wrong=_scored(.24, 1.3, samples=16, bad=3, maximum=5.1))),
            summarize_group(_group(3, 999, dict(status=EXACT)))]
        self.store = GroupStore()
        for record in self.records:
            self.store.add(record)

    def test_store_reproduces_the_dict_totals_and_calibration(self):
        from cadence.fable_grain_admission import store_calibration, store_totals
        self.assertEqual(len(self.store), 4)
        self.assertEqual(store_totals(self.store), totals(self.records))
        for mode in ('paired', 'fixed_screen', 'wrong_held_offset'):
            self.assertEqual(store_calibration(self.store, mode), calibration(self.records, mode))

    def test_store_reproduces_the_dict_sweep(self):
        from cadence.fable_grain_admission import store_sweep
        expected = sweep(self.records, (.1, .3, .5, 2.))
        actual = store_sweep(self.store, (.1, .3, .5, 2.))
        for want, got in zip(expected, actual):
            self.assertEqual((want['threshold'], want['groups'], want['occurrences']),
                (got['threshold'], got['groups'], got['occurrences']))
            for mode in ('paired', 'fixed_screen', 'wrong_held_offset'):
                self.assertEqual(want[mode]['samples'], got[mode]['samples'])
                self.assertEqual(want[mode]['bad'], got[mode]['bad'])
                self.assertEqual(want[mode]['maximum'], got[mode]['maximum'])

    def test_admitting_by_a_control_reports_the_paired_tail(self):
        from cadence.fable_grain_admission import admitted_tail
        # fixed_screen predicts .24 for the group whose real error is 5.1, so
        # a rule reading it admits at .3 what the paired rule refuses.
        paired = admitted_tail(self.store, .3)
        control = admitted_tail(self.store, .3, by='fixed_screen', report='paired')
        self.assertEqual((paired['groups'], paired['bad'], paired['maximum']), (1, 0, 1.5))
        self.assertEqual((control['groups'], control['bad'], control['maximum']), (2, 3, 5.1))

    def test_extend_concatenates_two_cases(self):
        from cadence.fable_grain_admission import GroupStore, store_totals
        combined = GroupStore()
        combined.extend(self.store)
        combined.extend(self.store)
        self.assertEqual(len(combined), 8)
        self.assertEqual(store_totals(combined)['occurrences'], 2*store_totals(self.store)['occurrences'])


class MeasuredRuleTests(unittest.TestCase):
    def setUp(self):
        from cadence.fable_grain_admission import GroupStore
        # Clean groups up to a predicted .6, then one group at .7 whose
        # held-out anchors actually breach the gate.
        records = [summarize_group(_group(index, 1000, _scored(.1+.05*index, .1+.05*index,
            samples=5000, maximum=2.), fixed=_scored(.02, .1+.05*index, samples=5000, maximum=2.)))
            for index in range(10)]
        records.append(summarize_group(_group(10, 1000, _scored(.7, .8, samples=5000, bad=4, maximum=5.),
            fixed=_scored(.03, .8, samples=5000, bad=4, maximum=5.))))
        self.store = GroupStore()
        for record in records:
            self.store.add(record)

    def test_rule_of_three_is_the_log_bound(self):
        from cadence.fable_grain_admission import rule_of_three
        import math
        self.assertAlmostEqual(rule_of_three(1000), -math.log(.05)/1000)
        self.assertLess(rule_of_three(10**6), rule_of_three(10**3))
        for samples, confidence in ((0, .95), (10, 0.), (10, 1.)):
            with self.assertRaises(ValueError):
                rule_of_three(samples, confidence)

    def test_measured_rule_stops_before_the_breaching_group(self):
        from probes.fable_grain_admission import measured_rule
        grid = tuple(round(.3+.02*step, 2) for step in range(30))
        found = measured_rule(self.store, grid, expected=10.)
        self.assertIsNotNone(found)
        self.assertEqual(found['admitted']['bad'], 0)
        self.assertLessEqual(found['threshold'], .69)
        self.assertEqual(found['admitted']['maximum'], 2.)
        self.assertGreater(found['headroom'], 1.)

    def test_measured_rule_refuses_when_the_margin_is_breached(self):
        from probes.fable_grain_admission import measured_rule
        grid = tuple(round(.3+.02*step, 2) for step in range(30))
        self.assertIsNone(measured_rule(self.store, grid, margin=1.5, expected=10.))

    def test_measured_rule_refuses_when_too_few_samples_back_it(self):
        from cadence.fable_grain_admission import GroupStore
        from probes.fable_grain_admission import measured_rule
        store = GroupStore()
        store.add(summarize_group(_group(0, 10**7, _scored(.4, .4, samples=100, maximum=1.))))
        self.assertIsNone(measured_rule(store, (.5,), expected=1.))
        self.assertIsNotNone(measured_rule(store, (.5,), expected=10.**6))
