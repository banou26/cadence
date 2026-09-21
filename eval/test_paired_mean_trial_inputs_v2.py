"""The original input controls plus the real numerical/checkpoint role split."""
from copy import deepcopy
from unittest.mock import patch
import unittest

from eval import test_paired_mean_trial_inputs as old
from probes import paired_mean_trial_inputs as previous
from probes import paired_mean_trial_inputs_v2 as subject


class PairedMeanTrialInputV2Tests(old.PairedMeanTrialInputTests):
    def setUp(self):
        context = patch.object(old, 'subject', subject)
        context.start()
        self.addCleanup(context.stop)
        super().setUp()

    def separate_checkpoint(self):
        checkpoint = self.v3/'execution-only.json'
        old.write(checkpoint, dict(status='temporary_checkpoint'))
        root_path = self.v3/'report.json'
        root = subject.read(root_path)
        root['execution_checkpoint_files'] = {str(checkpoint): subject.sha(checkpoint)}
        old.write(root_path, root)
        independent = subject.read(self.independent)
        independent['bindings'][str(root_path)] = subject.sha(root_path)
        old.write(self.independent, independent)
        self.v3_pins.update(v3_report=subject.sha(root_path),
            independent_receipt=subject.sha(self.independent))
        graph = dict(self.calibration_value['dependency_graph'])
        graph[str(root_path)] = subject.sha(root_path)
        graph[str(self.independent)] = subject.sha(self.independent)
        receipt = dict(self.calibration_value['v3_independent_receipt'],
            sha256=subject.sha(self.independent), bindings=independent['bindings'])
        self.calibration_value.update(pinned=self.v3_pins, dependency_graph=graph,
            recheck=graph, v3_independent_receipt=receipt)
        self.frozen_value.update(pinned=self.v3_pins, dependency_graph=graph,
            v3_independent_receipt=receipt)
        self.ready_value['declared_input_pins_checked_in_code_not_actual_population'] = self.v3_pins
        self.repin('calibration', self.calibration_value)
        self.repin('calibration_freeze', self.frozen_value)
        self.repin('calibration_readiness', self.ready_value)
        return checkpoint

    def test_distinct_execution_checkpoint_not_claimed_as_numerical_input(self):
        checkpoint = self.separate_checkpoint()
        result = self.load()
        self.assertNotIn(str(checkpoint), result['bindings'])
        self.assertIn(str(self.v3/'report.json'), result['bindings'])
        self.loader.assert_called_once_with()
        original = subject.read
        def guard(path):
            self.assertNotEqual(str(path), str(checkpoint))
            return original(path)
        with patch.object(subject, 'read', side_effect=guard):
            self.load()

    def test_original_frozen_loader_reproduces_real_checkpoint_false_refusal(self):
        self.separate_checkpoint()
        with patch.object(previous, 'V3_PINS', self.v3_pins), \
                patch.object(previous, 'V3_INDEPENDENT', self.independent):
            with self.assertRaisesRegex(ValueError, 'V3 replay dropped execution_checkpoint_files'):
                previous.load_trial_inputs(self.pins, accepted_loader=self.loader)

    def test_checkpoint_registry_mutation_still_refuses(self):
        self.separate_checkpoint()
        path = self.v3/'report.json'
        report = subject.read(path)
        report['execution_checkpoint_files'] = {}
        old.write(path, report)
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.load()

    def test_final_numerical_output_cannot_be_treated_as_optional_checkpoint(self):
        self.separate_checkpoint()
        path = self.v3/'coast-grain/validation.json'
        path.write_text('changed final numerical output')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.load()


if __name__ == '__main__':
    unittest.main()
