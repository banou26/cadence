"""Small independent summaries: no renderer and no native fixture allocation."""
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from probes.compare_hd_entry_motion import compare_runs, summarize_evaluation


def score(n, error, witness_error, present):
    return dict(center_labeled_witnesses=n, prediction_error_p90=error,
        matched_witness_error_p90=witness_error, supported_candidate_present=present)


class MotionComparisonTest(unittest.TestCase):
    def test_keeps_bad_and_rejected_candidates_not_oracle_winners(self):
        candidates = [dict(hypothesis=0, validated=True, layer_scores={
            'background': score(30, .1, .2, True), 'target': score(10, 29., 29., False),
            'occluder': score(0, None, None, False)}),
            dict(hypothesis=1, validated=False, layer_scores={
            'background': score(0, None, None, False), 'target': score(9, .3, .4, True),
            'occluder': score(0, None, None, False)})]
        evaluation = dict(summary={}, geometry_tolerance_native_pixels=3.,
            minimum_center_labeled_witnesses=8, three_observation_continuity=[],
            pairs=[dict(source=0, target=1, original_status='selected_coherent_candidate',
                        selected_hypothesis=0, hypotheses=candidates)])
        result = summarize_evaluation(evaluation)
        self.assertEqual([r['hypothesis'] for r in result['target_model_error_rows']], [0, 1])
        self.assertEqual(result['source_selected_candidate_classification'][0]['geometric_center_labels'], 'background')
        self.assertEqual(result['mixed_support_rows'][0]['mismatched_center_layer'], 'target')
        self.assertFalse(result['target_model_error_rows'][1]['selected_by_source_extractor'])
        self.assertFalse(result['target_model_error_rows'][1]['validated'])

    def test_feature_gate_failure_does_not_change_model_classification(self):
        evaluation = dict(summary={}, geometry_tolerance_native_pixels=3.,
            minimum_center_labeled_witnesses=8, three_observation_continuity=[],
            pairs=[dict(source=0, target=1, original_status='ambiguous', selected_hypothesis=0,
                hypotheses=[dict(hypothesis=0, validated=False, layer_scores={
                    'background': score(20, .2, 3.2, False), 'target': score(0, None, None, False),
                    'occluder': score(0, None, None, False)})])])
        row = summarize_evaluation(evaluation)['source_selected_candidate_classification'][0]
        self.assertEqual(row, dict(status='ambiguous', geometric_center_labels='background', count=1))

    def test_bandwidth_option_does_not_allow_core_or_geometry_changes(self):
        report = dict(producers={'probes/probe_hd_entry_motion.py': 'old', 'cadence/registration_graph.py': 'fixed'})
        row = dict(manifest=[], frozen=dict(registration_config={'ransac_threshold': 1.5}, baselines=[1],
            analysis={'config': {'spatial_sigma': 1., 'coarse_max_dimension': 256}}, analysis_shape=[32, 48]),
            evaluation=dict(summary={}, pairs=[], three_observation_continuity=[],
                geometry_tolerance_native_pixels=3., minimum_center_labeled_witnesses=8))
        data = {case: deepcopy(row) for case in ('clean', 'grain')}
        changed_report = deepcopy(report)
        changed_report['producers']['probes/probe_hd_entry_motion.py'] = 'new'
        changed = deepcopy(data)
        for case in changed:
            changed[case]['frozen']['analysis']['config']['spatial_sigma'] = 3.8

        def run(allow, other_report=changed_report, other=changed):
            with patch('probes.compare_hd_entry_motion.verify_run', side_effect=[(report, data), (other_report, other)]):
                return compare_runs(Path('left'), Path('right'), allow_analysis_bandwidth_change=allow)

        with self.assertRaises(ValueError):
            run(False)
        result = run(True)
        self.assertFalse(result['input_producers_identical'])
        self.assertEqual(result['changed_producers'], ['probes/probe_hd_entry_motion.py'])
        changed_core = deepcopy(changed_report)
        changed_core['producers']['cadence/registration_graph.py'] = 'different'
        with self.assertRaises(ValueError):
            run(True, other_report=changed_core)
        changed_geometry = deepcopy(changed)
        changed_geometry['clean']['frozen']['registration_config']['ransac_threshold'] = 4.5
        with self.assertRaises(ValueError):
            run(True, other=changed_geometry)
        changed_other_analysis = deepcopy(changed)
        changed_other_analysis['grain']['frozen']['analysis']['config']['coarse_max_dimension'] = 512
        with self.assertRaises(ValueError):
            run(True, other=changed_other_analysis)


if __name__ == '__main__':
    unittest.main()
