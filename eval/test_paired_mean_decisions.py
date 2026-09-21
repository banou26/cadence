from copy import deepcopy
import unittest

from cadence.fable_grain_calibration import EXACT, INSUFFICIENT, SCORED
from probes.paired_mean_decisions import freeze_decisions


def inputs():
    groups, records = [], []
    for index, (output, status, predicted) in enumerate(((0, SCORED, .2),
            (1, SCORED, .5), (1, SCORED, .75), (2, INSUFFICIENT, None),
            (3, EXACT, None), (4, SCORED, .5))):
        groups.append(dict(output_index=output, source_id=output*24//60,
            drawing_id='a', query=[output, 0], held=[0, 0], bits=[1 << index, 3],
            exterior=[False, False], occurrences=index+1))
        mode = dict(status=status)
        if status == SCORED:
            mode.update(predicted=predicted, predicted_channels=[predicted]*3,
                realized=100, maximum=100, bad=100)
        records.append(dict(group=index, occurrences=index+1, modes=dict(paired=mode)))
    return dict(status='all_patterns_and_anchor_geometry_frozen',
        frames=[dict(output_index=i) for i in range(121)], groups=groups,
        totals=dict(eligible=21)), records


class PairedMeanDecisionTests(unittest.TestCase):
    def test_every_group_retained_and_threshold_is_not_native_error_dependent(self):
        population, records = inputs()
        decisions, report = freeze_decisions(population, records, threshold=.5, clean_confirmed=False)
        self.assertEqual(set(decisions), set(range(121)))
        self.assertEqual(decisions[0], frozenset())
        self.assertEqual(decisions[1], frozenset({(2, 3, False, False)}))
        self.assertEqual(decisions[4], frozenset({(32, 3, False, False)}))
        self.assertEqual(sum(report['decision_occurrences'].values()), 21)
        self.assertEqual(report['decision_occurrences']['selected_empirical_group'], 8)
        self.assertEqual(report['decision_occurrences']['insufficient_source_anchors'], 4)
        self.assertEqual(report['decision_occurrences']['identity_handled_by_v26'], 5)
        changed = deepcopy(records)
        for record in changed:
            record['modes']['paired'].update(realized=0, maximum=0, bad=0)
        self.assertEqual(freeze_decisions(population, changed, threshold=.5, clean_confirmed=False),
            (decisions, report))

    def test_clean_all121_decisions_remain_empty_but_population_is_not_dropped(self):
        decisions, report = freeze_decisions(*inputs(), threshold=.5, clean_confirmed=True)
        self.assertTrue(all(not value for value in decisions.values()))
        self.assertEqual(report['decision_occurrences'], dict(clean_unchanged=21))

    def test_score_generator_cannot_reassign_keys_by_transient_population_mutation(self):
        population, records = inputs()
        original = deepcopy(population)
        expected = freeze_decisions(population, records, threshold=.5, clean_confirmed=False)

        def stream():
            groups = population['groups']
            groups[1]['bits'], groups[2]['bits'] = groups[2]['bits'], groups[1]['bits']
            yield from records
            groups[1]['bits'], groups[2]['bits'] = groups[2]['bits'], groups[1]['bits']

        self.assertEqual(freeze_decisions(population, stream(), threshold=.5, clean_confirmed=False), expected)
        self.assertEqual(population, original)

    def test_missing_extra_and_reordered_rows_refuse(self):
        population, records = inputs()
        for rows in (records[:-1], records+[records[-1]], list(reversed(records))):
            with self.assertRaises(ValueError):
                freeze_decisions(population, rows, threshold=.5, clean_confirmed=False)

    def test_duplicate_per_frame_keys_and_reassociated_mass_refuse(self):
        for fault in ('duplicate', 'mass', 'frame', 'source', 'boolean_bits', 'missing_side'):
            population, records = inputs()
            if fault == 'duplicate':
                population['groups'][2]['bits'] = population['groups'][1]['bits']
            elif fault == 'mass':
                records[1]['occurrences'] += 1
            elif fault == 'frame':
                population['frames'].pop()
            elif fault == 'source':
                population['groups'][1]['source_id'] = 48
            elif fault == 'boolean_bits':
                population['groups'][1]['bits'][0] = True
            else:
                population['groups'][1]['bits'][0] = 0
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                freeze_decisions(population, records, threshold=.5, clean_confirmed=False)

    def test_finite_threshold_and_predicted_channels_are_mandatory(self):
        for threshold in (0, -1, float('nan'), float('inf'), True, 4):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                freeze_decisions(*inputs(), threshold=threshold, clean_confirmed=False)
        population, records = inputs()
        records[1]['modes']['paired']['predicted_channels'] = [.5, float('nan'), .5]
        with self.assertRaises(ValueError):
            freeze_decisions(population, records, threshold=.5, clean_confirmed=False)


if __name__ == '__main__':
    unittest.main()
