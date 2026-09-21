"""Controls for the corrected calibration module, all synthetic.

The first class ports the nine counterexamples from the independent review at
`work/regression/source-diagnostics/opus-admission-review-v1` that concern
behaviour this module is supposed to have fixed, and asserts the corrected
behaviour rather than the old one. No real case file is read.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_calibration import (EXACT, GATE, INSUFFICIENT, MODES, SCORED,
    chebyshev_sigma, coincident_prediction, headroom_threshold, ineligible,
    prediction_matches_training_moment, realized_tail, separation, split_selection, stream_groups,
    summarize_group, totals)


def _scored(predicted, realized, *, samples=128, bad=0, maximum=1., training=256, moment=None):
    predicted = [predicted]*3 if not isinstance(predicted, list) else predicted
    moment = [value**2 for value in predicted] if moment is None else moment
    return dict(status=SCORED, predicted_rmse=predicted,
        validation_rmse=[realized]*3 if not isinstance(realized, list) else realized,
        samples=samples, training_samples=training, maximum_absolute_error=maximum,
        bad_over_four=bad, training_model=dict(second_moment=moment, samples=training))


def _exact(*, samples=None, bad=0, maximum=0., realized=0.):
    entry = dict(status=EXACT, measured_samples=0, predicted_contrast=[0., 0., 0.])
    if samples is not None:
        entry['primary_target_validation'] = dict(samples=samples, bad_over_four=bad,
            maximum_absolute_error=maximum, validation_rmse=[realized]*3,
            predicted_rmse=[0., 0., 0.], validation_mean=[0., 0., 0.])
    return entry


def _group(index, occurrences, paired, fixed=None, wrong=None):
    return dict(group=index, occurrences=occurrences, modes=dict(paired=paired,
        fixed_screen=paired if fixed is None else fixed,
        wrong_held_offset=paired if wrong is None else wrong))


def _document(groups, *, extra=''):
    return '{"key":"synthetic"'+extra+',"scores":'+json.dumps(groups)+',"status":"complete"}'


class ReviewCounterexampleTests(unittest.TestCase):
    """The review's cases, asserting the corrected behaviour."""

    def test_nested_scores_array_is_not_mistaken_for_the_top_level_one(self):
        # Review P2-6: a text search matched a scores key inside metadata.
        text = '{"meta":{"scores":[{"wrong":true}]},"scores":[{"right":true}]}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'nested.json'
            path.write_text(text)
            self.assertEqual(list(stream_groups(path)), [{'right': True}])

    def test_malformed_separators_and_truncation_are_refused(self):
        # Review P2-6: these were all consumed silently as valid elements.
        for text in ('{"scores":[{}', '{"scores":[{},,{}]}', '{"scores":[{}{}]}',
                '{"scores":[{}]} trailing', '{"scores":[{}],"scores":[{}]}',
                '{"scores":[{}]', '{"key":1}'):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'bad.json'
                path.write_text(text)
                with self.assertRaises(ValueError, msg=text):
                    list(stream_groups(path))

    def test_empty_top_level_scores_array_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'empty.json'
            path.write_text(_document([]))
            self.assertEqual(list(stream_groups(path)), [])

    def test_insufficient_anchor_status_is_retained_with_its_mass(self):
        # Review P2-7: this legitimate v3 outcome aborted the whole read.
        entry = dict(status=INSUFFICIENT, training=0, validation=1)
        record = summarize_group(_group(0, 100, entry))
        self.assertEqual(record['modes']['paired']['status'], INSUFFICIENT)
        self.assertEqual(ineligible([record])['paired'],
            dict(groups=1, occurrences=100))
        # It is never counted as exact, and never admitted by a threshold.
        self.assertEqual(realized_tail([record], 99.)['groups'], 0)
        self.assertEqual(totals([record])['paired'][EXACT]['occurrences'], 0)
        self.assertEqual(totals([record])['paired'][INSUFFICIENT]['occurrences'], 100)

    def test_exact_control_primary_target_evidence_is_retained(self):
        # Review P1-5: 48 such modes in courtyard alone carried 416 over-gate
        # samples that the previous version discarded outright.
        record = summarize_group(_group(0, 10, _scored(.2, .2),
            fixed=_exact(samples=64, bad=7, maximum=5.5, realized=1.9)))
        entry = record['modes']['fixed_screen']
        self.assertTrue(entry['has_primary_target'])
        self.assertEqual((entry['samples'], entry['bad'], entry['maximum']), (64, 7, 5.5))
        self.assertEqual(totals([record])['fixed_screen']['exact_primary_target'],
            dict(groups=1, samples=64, bad=7))

    def test_a_control_is_measured_on_its_own_anchors(self):
        # Review P1-5: the previous version reported the paired mode's larger
        # anchor set for a control, crediting it with errors it never saw.
        record = summarize_group(_group(0, 10, _scored(.9, .9, samples=128, bad=5, maximum=6.),
            fixed=_scored(.1, .9, samples=32, bad=0, maximum=1.2)))
        control = realized_tail([record], .5, by='fixed_screen')
        self.assertEqual((control['samples'], control['bad'], control['maximum']), (32, 0, 1.2))
        borrowed = realized_tail([record], .5, by='fixed_screen', report='paired')
        self.assertEqual((borrowed['samples'], borrowed['bad']), (128, 5))
        self.assertNotEqual(control['bad'], borrowed['bad'])

    def test_no_inflation_factor_exists_to_make_a_check_circular(self):
        # Review P1-3: sigma was inflation*tau with inflation taken from the
        # same realized values the check then compared against, so the check
        # held identically. Nothing in this module derives a threshold from a
        # realized value at all.
        import cadence.fable_grain_calibration as module
        source = Path(module.__file__).read_text()
        for name in ('inflation', 'guarantee_holds', 'union_bound_sigma', 'rule_of_three'):
            self.assertNotIn(name, source)

    def test_no_gaussian_tail_is_offered_and_chebyshev_is_reported_instead(self):
        # Review P1-1: a bounded residual with RMS .1 can exceed 4 with
        # probability near 1/2500 where a Gaussian gives effectively zero.
        # The distribution-free requirement is reported, and it admits nothing.
        sigma = chebyshev_sigma(25071070, 1e-3)
        self.assertLess(sigma, 1e-4)
        self.assertLess(sigma*10000, .30)
        for occurrences, budget in ((0, 1e-3), (10, 0.), (10, -1.)):
            with self.assertRaises(ValueError):
                chebyshev_sigma(occurrences, budget)

    def test_training_moment_agreement_is_arithmetic_only(self):
        # Renamed after the review: agreement between two recorded fields is
        # consistency, not evidence that the held-out anchors were unseen.
        good = summarize_group(_group(0, 1, _scored(.5, .6)))
        self.assertTrue(prediction_matches_training_moment(good))
        bad = summarize_group(_group(0, 1, _scored(.5, .6, moment=[.09, .25, .25])))
        self.assertFalse(prediction_matches_training_moment(bad))


class CoincidentPredictionTests(unittest.TestCase):
    """Review follow-up: coincidence is a diagnostic, never an exclusion."""

    def test_equal_predicted_channels_are_only_labelled_not_proven_identical(self):
        same = summarize_group(_group(0, 5, _scored(.4, .5)))
        self.assertEqual(coincident_prediction(same, 'fixed_screen'), 'equal_predicted_channels')
        differing = summarize_group(_group(1, 5, _scored(.4, .5), fixed=_scored(.1, .5)))
        self.assertIsNone(coincident_prediction(differing, 'fixed_screen'))

    def test_both_exact_and_both_unavailable_are_distinct_classes(self):
        exact = summarize_group(_group(0, 5, _exact(), fixed=_exact()))
        self.assertEqual(coincident_prediction(exact, 'fixed_screen'), 'both_observed_exact')
        short = dict(status=INSUFFICIENT, training=0, validation=0)
        self.assertEqual(coincident_prediction(summarize_group(_group(1, 5, short)), 'fixed_screen'),
            'both_unavailable')
        mixed = summarize_group(_group(2, 5, _scored(.4, .5), fixed=_exact()))
        self.assertIsNone(coincident_prediction(mixed, 'fixed_screen'))

    def test_coincident_groups_stay_in_the_separation_denominator(self):
        # A control whose prediction coincides is a hard case, not an excused
        # one: distinct stencils can share a covariance, so removing it would
        # flatter the statistic on an unproven claim of structural identity.
        records = [summarize_group(_group(0, 100, _scored(.4, .5))),
            summarize_group(_group(1, 50, _scored(.4, .5), fixed=_scored(.1, .5)))]
        result = separation(records, 'fixed_screen')
        self.assertEqual(result['groups'], 2)
        self.assertEqual(result['ratio_groups'], 2)
        self.assertEqual(result['coincident_classes'], {'equal_predicted_channels': 1})
        self.assertAlmostEqual(result['best'], 1.25)
        self.assertAlmostEqual(result['worst'], 5.)

    def test_the_module_never_excludes_on_coincidence(self):
        import cadence.fable_grain_calibration as module
        source = Path(module.__file__).read_text()
        self.assertNotIn('indistinguishable', source)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        # Even indices are the selection half, odd the held-out half.
        self.records = []
        for index in range(20):
            predicted = .3+.05*(index//2)
            maximum = 1. if predicted <= .6 else 3.6
            self.records.append(summarize_group(_group(index, 10, _scored(predicted, predicted,
                samples=100, maximum=maximum, bad=0 if maximum < GATE else 1))))

    def test_split_is_by_parity_and_reads_no_measured_value(self):
        selection, held_out = split_selection(self.records)
        self.assertEqual([record['group'] for record in selection], list(range(0, 20, 2)))
        self.assertEqual([record['group'] for record in held_out], list(range(1, 20, 2)))

    def test_headroom_threshold_stops_where_the_margin_is_lost(self):
        selection, _ = split_selection(self.records)
        grid = tuple(round(.3+.02*step, 2) for step in range(40))
        conservative = headroom_threshold(selection, grid, 2.)
        self.assertIsNotNone(conservative)
        self.assertLessEqual(conservative['selection']['maximum'], GATE-2.)
        self.assertLess(conservative['threshold'], .65)
        permissive = headroom_threshold(selection, grid, 1.)
        self.assertGreaterEqual(permissive['threshold'], conservative['threshold'])

    def test_no_threshold_is_returned_when_nothing_keeps_the_margin(self):
        grid = (.35,)
        records = [summarize_group(_group(0, 10, _scored(.3, .3, maximum=3.9)))]
        self.assertIsNone(headroom_threshold(records, grid, 2.))
        self.assertIsNotNone(headroom_threshold(records, grid, .05))

    def test_a_threshold_chosen_on_selection_is_reported_on_held_out(self):
        selection, held_out = split_selection(self.records)
        grid = tuple(round(.3+.02*step, 2) for step in range(40))
        chosen = headroom_threshold(selection, grid, 2.)['threshold']
        reported = realized_tail(held_out, chosen)
        self.assertGreater(reported['groups'], 0)
        # The held-out figure is whatever it is; nothing re-selects on it.
        self.assertEqual(reported['bad'], 0)
        self.assertLessEqual(reported['maximum'], GATE)


class TotalsTests(unittest.TestCase):
    def test_every_status_carries_its_occurrence_mass(self):
        records = [summarize_group(_group(0, 10, _scored(.2, .2))),
            summarize_group(_group(1, 20, _exact(samples=8, bad=1, maximum=4.5))),
            summarize_group(_group(2, 30, dict(status=INSUFFICIENT, training=1, validation=0)))]
        result = totals(records)
        self.assertEqual(result['occurrences'], 60)
        self.assertEqual(result['paired'][SCORED]['occurrences'], 10)
        self.assertEqual(result['paired'][EXACT]['occurrences'], 20)
        self.assertEqual(result['paired'][INSUFFICIENT]['occurrences'], 30)
        self.assertEqual(sum(result['paired'][status]['groups'] for status in
            (SCORED, EXACT, INSUFFICIENT)), 3)

    def test_a_missing_mode_still_raises(self):
        with self.assertRaises(ValueError):
            summarize_group(dict(group=0, occurrences=1, modes=dict(paired=_scored(.1, .1))))

    def test_channels_must_number_three(self):
        entry = dict(status=SCORED, predicted_rmse=[.1, .2], validation_rmse=[.1, .2],
            samples=1, training_samples=1, maximum_absolute_error=0., bad_over_four=0)
        with self.assertRaises(ValueError):
            summarize_group(_group(0, 1, entry))


class StreamRoundTripTests(unittest.TestCase):
    def test_many_groups_stream_in_order(self):
        groups = [_group(index, index+1, _scored(.1, .1)) for index in range(200)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'many.json'
            path.write_text(_document(groups, extra=',"policy":{"a":[1,2,{"b":"scores"}]}'))
            self.assertEqual(list(stream_groups(path)), groups)

    def test_a_scores_string_inside_another_value_does_not_confuse_the_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'decoy.json'
            path.write_text('{"note":"the scores array follows","scores":[{"ok":1}]}')
            self.assertEqual(list(stream_groups(path)), [{'ok': 1}])


class RealDocumentTests(unittest.TestCase):
    """A stricter reader that refused real input would be worse than useless."""

    REAL = (Path(__file__).resolve().parents[1]
        /'work/regression/source-diagnostics/moving-context-mean-validation-v3'
        /'courtyard-lift-grain/validation.json')

    def test_the_strict_reader_still_matches_json_load_on_a_real_report(self):
        if not self.REAL.exists():
            self.skipTest('validation run not present')
        with self.REAL.open() as stream:
            expected = json.load(stream)['scores']
        self.assertEqual(list(stream_groups(self.REAL)), expected)

    def test_real_exact_control_evidence_is_no_longer_discarded(self):
        if not self.REAL.exists():
            self.skipTest('validation run not present')
        records = [summarize_group(group) for group in stream_groups(self.REAL)]
        evidence = totals(records)['fixed_screen']['exact_primary_target']
        self.assertGreater(evidence['groups'], 0)
        self.assertGreater(evidence['bad'], 0)
        self.assertGreater(evidence['samples'], evidence['bad'])


class SecondReviewTests(unittest.TestCase):
    """The 11:43 review's cases, kept as regressions on this side too."""

    def _parse(self, text, buffer=None):
        import cadence.fable_grain_calibration as module
        original = module.BUFFER
        try:
            if buffer:
                module.BUFFER = buffer
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'input.json'
                path.write_text(text)
                return list(stream_groups(path))
        finally:
            module.BUFFER = original

    def test_a_number_split_across_a_read_boundary_is_read_whole(self):
        # `raw_decode` returns 12345 from a buffer holding only "12345.", so a
        # value touching the buffer edge must never be accepted on sight.
        text = '{"elapsed":12345.125e-3,"scores":[{"n":0}],"count":100}'
        for buffer in range(1, len(text)+1):
            self.assertEqual(self._parse(text, buffer), [{'n': 0}], buffer)

    def test_the_same_split_at_the_real_buffer_size(self):
        import cadence.fable_grain_calibration as module
        before, after = '{"padding":"', '","elapsed":'
        padding = 'x'*(module.BUFFER-len(before)-len(after)-1)
        self.assertEqual(self._parse(before+padding+after+'12345.125e-3,"scores":[]}'), [])

    def test_python_only_json_constants_are_refused_anywhere(self):
        for token in ('NaN', 'Infinity', '-Infinity'):
            for text in ('{"scores":['+token+']}', '{"scores":[],"meta":{"n":'+token+'}}'):
                with self.assertRaises(ValueError, msg=text):
                    self._parse(text)

    def test_only_json_whitespace_is_whitespace(self):
        for character in ('\v', '\f', ' '):
            with self.assertRaises(ValueError, msg=repr(character)):
                self._parse(character+'{"scores":[]}')

    def test_non_finite_and_lossy_fields_are_refused(self):
        for value in (float('nan'), float('inf'), -float('inf'), -1.):
            with self.assertRaises(ValueError, msg=repr(value)):
                summarize_group(_group(0, 1, _scored(value, .1)))
        for value in (0.5, '7', True):
            with self.assertRaises(ValueError, msg=repr(value)):
                summarize_group(dict(group=0, occurrences=value,
                    modes={mode: _scored(.1, .1) for mode in MODES}))

    def test_more_bad_samples_than_samples_is_refused(self):
        with self.assertRaises(ValueError):
            summarize_group(_group(0, 1, _scored(.1, .1, samples=4, bad=5)))

    def test_a_nan_threshold_cannot_admit_everything(self):
        records = [summarize_group(_group(0, 10, _scored(.9, .9)))]
        with self.assertRaises(ValueError):
            realized_tail(records, float('nan'))
        with self.assertRaises(ValueError):
            headroom_threshold(records, (float('inf'),), 1.)

    def test_the_grid_gives_the_largest_threshold_not_the_last(self):
        records = [summarize_group(_group(index, 10, _scored(.3+.1*index, .3, maximum=1.)))
            for index in range(4)]
        shuffled = headroom_threshold(records, (.9, .35, .75, .45), 2.)
        self.assertEqual(shuffled['threshold'], .9)

    def test_a_zero_prediction_against_a_real_target_is_kept_and_flagged(self):
        record = summarize_group(_group(0, 10, _scored(.4, .4),
            fixed=_scored(0., 2., maximum=5., bad=1)))
        result = separation([record], 'fixed_screen')
        self.assertEqual((result['groups'], result['occurrences']), (1, 10))
        self.assertEqual(result['ratio_groups'], 0)
        self.assertEqual(result['zero_prediction_nonzero_target'],
            dict(groups=1, occurrences=10, bad=1, maximum=5.))


class ColumnStoreTests(unittest.TestCase):
    """One behaviour, two representations: they must agree exactly."""

    def setUp(self):
        from cadence.fable_grain_calibration import GroupColumns
        self.records = [
            summarize_group(_group(0, 100, _scored(.2, .21, samples=64, maximum=1.5),
                fixed=_scored(.04, .21, samples=64, maximum=1.5))),
            summarize_group(_group(1, 50, _scored(.4, .38, samples=32, maximum=2.),
                fixed=_exact(samples=8, bad=2, maximum=4.5, realized=1.1))),
            summarize_group(_group(2, 7, _scored(1.2, 1.3, samples=16, bad=3, maximum=5.1))),
            summarize_group(_group(3, 999, dict(status=INSUFFICIENT, training=0, validation=1))),
            summarize_group(_group(4, 12, _exact())),
        ]
        self.store = GroupColumns()
        for record in self.records:
            self.store.add(record)

    def test_tails_agree_with_the_dict_path_at_every_threshold(self):
        from cadence.fable_grain_calibration import column_tail
        for threshold in (.1, .3, .5, 1., 2., 5.):
            for mode in MODES:
                self.assertEqual(column_tail(self.store, threshold, by=mode),
                    realized_tail(self.records, threshold, by=mode), (threshold, mode))

    def test_threshold_selection_agrees_with_the_dict_path(self):
        from cadence.fable_grain_calibration import column_headroom_threshold
        grid = tuple(round(.1+.05*step, 2) for step in range(40))
        for headroom in (.5, 1., 2., 3.):
            expected = headroom_threshold(self.records, grid, headroom)
            actual = column_headroom_threshold(self.store, grid, headroom)
            self.assertEqual(actual, expected, headroom)

    def test_totals_agree_with_the_dict_path(self):
        from cadence.fable_grain_calibration import column_totals
        self.assertEqual(column_totals(self.store), totals(self.records))

    def test_the_parity_split_matches_the_dict_split(self):
        from cadence.fable_grain_calibration import GroupColumns
        selection, held_out = split_selection(self.records)
        self.assertEqual([self.store.group[index] for index in self.store.parity(0)],
            [record['group'] for record in selection])
        self.assertEqual([self.store.group[index] for index in self.store.parity(1)],
            [record['group'] for record in held_out])
        combined = GroupColumns()
        combined.extend(self.store)
        combined.extend(self.store)
        self.assertEqual(len(combined), 2*len(self.store))


class ColumnDomainTests(unittest.TestCase):
    """Review finding 7: the equivalence must not depend on the input being sane."""

    def test_a_count_beyond_double_precision_is_stored_exactly(self):
        from cadence.fable_grain_calibration import GroupColumns, column_tail
        big = 2**53+1
        record = summarize_group(_group(0, 10, _scored(.2, .2, samples=big, maximum=1.)))
        store = GroupColumns()
        store.add(record)
        self.assertEqual(store.columns['paired']['samples'][0], big)
        self.assertEqual(column_tail(store, 1.)['samples'], big)
        self.assertEqual(column_tail(store, 1.), realized_tail([record], 1.))

    def test_an_exact_primary_target_with_no_samples_keeps_its_flag(self):
        from cadence.fable_grain_calibration import GroupColumns, column_totals
        record = summarize_group(_group(0, 10, _exact(samples=0, bad=0, maximum=0., realized=0.)))
        self.assertTrue(record['modes']['paired']['has_primary_target'])
        store = GroupColumns()
        store.add(record)
        self.assertEqual(column_totals(store)['paired']['exact_primary_target'],
            totals([record])['paired']['exact_primary_target'])
        self.assertEqual(column_totals(store)['paired']['exact_primary_target']['groups'], 1)

    def test_a_non_integer_count_is_refused_at_storage(self):
        from cadence.fable_grain_calibration import GroupColumns
        store = GroupColumns()
        record = summarize_group(_group(0, 10, _scored(.2, .2)))
        record['modes']['paired']['samples'] = 4.5
        with self.assertRaises(ValueError):
            store.add(record)


if __name__ == '__main__':
    unittest.main()
