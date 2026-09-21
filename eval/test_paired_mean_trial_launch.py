from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from probes import paired_mean_trial_launch as subject
from probes.run_regression import atomic_json


class PairedMeanTrialLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.leaf = self.root/'leaf.txt'; self.leaf.write_text('synthetic bound source')
        bound = {str(self.leaf): subject.sha(self.leaf)}
        self.report_paths, reviews = [], {}
        for name, (_, status, field) in subject.REVIEWS.items():
            path = self.root/name/'report.json'
            digest = self.write(path, dict(status=status, **{field: []}, bindings=bound))
            reviews[name] = (digest, status, field); self.report_paths.append(path)
        self.stage = self.root/'stage.json'
        stage_sha = self.write(self.stage, dict(status='complete', verdict='no_remaining_stage_blocker',
            findings_blocking_current_stage=[], producer_bindings=bound,
            independent_test=dict(path=str(self.leaf), sha256=subject.sha(self.leaf))))
        self.pins = {}
        for role in ('calibration', 'calibration_freeze'):
            path = self.root/(role+'.json'); digest = self.write(path, {})
            self.pins[role] = dict(path=str(path), sha256=digest); bound[str(path)] = digest
        proof = self.root/'case.json'; result = {'synthetic_case_total': 3}
        digest = self.write(proof, dict(key='entry-grain', result=result)); bound[str(proof)] = digest
        self.arithmetic = self.root/'arithmetic.json'
        self.arith = dict(schema='independent_retrospective_calibration_replay_v1', status='complete',
            all12_case_arithmetic_exact=True, all_bound_files_unchanged=True, full_even_grid_recomputed=True,
            threshold_retuning=False, fresh_original_or_context_replay=False, native_execution=False,
            independent_risk_guarantee=False, bindings=bound,
            cases={'entry-grain': dict(path=str(proof), sha256=digest)},
            thresholds={'conservative': {'threshold': .48}, 'permissive': {'threshold': 1.02}})
        arith_sha = self.write(self.arithmetic, self.arith)
        self.inputs = dict(bindings={str(self.leaf): subject.sha(self.leaf)}, producers={},
            cases={'entry-grain': None}, calibration=dict(thresholds=deepcopy(self.arith['thresholds']),
                cases={'entry-grain': result}))
        self.loader = Mock(return_value=self.inputs)
        self.addCleanup(patch.stopall)
        patch.multiple(subject, BASE=self.root, REVIEWS=reviews, STAGE=self.stage, STAGE_SHA=stage_sha,
            ARITHMETIC=self.arithmetic, ARITHMETIC_SHA=arith_sha, NEW_PRODUCERS=set()).start()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True); atomic_json(path, value)
        return subject.sha(path)

    def test_completed_evidence_is_transitively_added_with_one_base_load(self):
        result = subject.load(self.pins, base_loader=self.loader)
        self.loader.assert_called_once_with(self.pins)
        self.assertTrue(set(map(str, self.report_paths)) <= set(result['bindings']))
        self.assertEqual(result['bindings'][str(self.arithmetic)], subject.sha(self.arithmetic))
        self.assertIn(str(self.root/'case.json'), result['bindings'])
        subject.verify_files(result['bindings'])

    def test_changed_review_file_or_leaf_refuses_before_base_load(self):
        self.leaf.write_text('mutated')
        with self.assertRaises(ValueError): subject.load(self.pins, base_loader=self.loader)
        self.loader.assert_not_called()

    def test_other_calibration_freeze_refuses_before_base_load(self):
        self.pins['calibration_freeze']['sha256'] = '0'*64
        with self.assertRaises(ValueError): subject.load(self.pins, base_loader=self.loader)
        self.loader.assert_not_called()

    def test_same_threshold_numbers_with_different_metrics_refuse(self):
        self.inputs['calibration']['thresholds']['conservative']['new_metric'] = 1
        with self.assertRaises(ValueError): subject.load(self.pins, base_loader=self.loader)

    def test_late_input_mutation_prevents_return(self):
        def load(_pins):
            self.leaf.write_text('changed during accepted load')
            return self.inputs
        with self.assertRaises(ValueError): subject.load(self.pins, base_loader=load)

    def test_rebound_independent_case_must_match_actual_calibration_arithmetic(self):
        self.inputs['calibration']['cases']['entry-grain'] = {'synthetic_case_total': 4}
        with self.assertRaisesRegex(ValueError, 'case differs'):
            subject.load(self.pins, base_loader=self.loader)


if __name__ == '__main__':
    unittest.main()
