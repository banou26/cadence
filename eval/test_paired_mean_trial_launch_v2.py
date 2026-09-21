"""Bounded corrected-loader injection and complete proof retention controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from probes import paired_mean_trial_launch_v2 as subject
from probes.run_regression import atomic_json


class CorrectedLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.leaf = self.root/'reviewed.txt'; self.leaf.write_text('synthetic review')
        self.path = self.root/'report.json'
        self.graph = {str(subject.ROOT/name): subject.sha(subject.ROOT/name)
            for name in subject.INPUT_PRODUCERS}
        self.graph[str(self.leaf)] = subject.sha(self.leaf)
        self.review = dict(status='complete_paired_mean_input_v2_readiness', findings=[],
            all_reviewed_files_unchanged=True, checkpoint_payloads_not_numerical_inputs=True,
            bindings=self.graph)
        self.write()
        self.pins = {'synthetic': 'passed unchanged'}
        self.inputs = dict(producers={}, bindings={}, policies={'conservative': {'threshold': .48}})
        context = patch.object(subject.previous, 'load', return_value=self.inputs)
        self.inherited = context.start(); self.addCleanup(context.stop)

    def write(self):
        atomic_json(self.path, self.review)
        self.digest = subject.sha(self.path)

    def load(self, **changes):
        return subject.load(self.pins, **dict(readiness_path=self.path,
            readiness_sha256=self.digest, **changes))

    def test_exact_corrected_loader_injected_once_and_full_graph_retained(self):
        result = self.load()
        self.inherited.assert_called_once_with(self.pins, base_loader=subject.corrected.load_trial_inputs)
        self.assertTrue(set(self.graph) <= set(result['bindings']))
        self.assertEqual(result['bindings'][str(self.path)], self.digest)
        self.assertEqual(result['policies'], self.inputs['policies'])
        self.assertTrue(subject.NEW_PRODUCERS <= set(result['producers']))

    def test_no_current_file_pin_fallback(self):
        with self.assertRaises(ValueError):
            subject.load(self.pins, readiness_path=self.path, readiness_sha256='0'*64)
        self.inherited.assert_not_called()

    def test_missing_current_loader_evidence_refuses_before_inherited(self):
        del self.graph[str(subject.ROOT/'probes/paired_mean_trial_inputs_v2.py')]
        self.write()
        with self.assertRaisesRegex(ValueError, 'exact corrected input'): self.load()
        self.inherited.assert_not_called()

    def test_missing_scope_flag_or_findings_refuse(self):
        for field, value in (('checkpoint_payloads_not_numerical_inputs', False),
                ('all_reviewed_files_unchanged', False), ('findings', ['blocking'])):
            original = self.review[field]; self.review[field] = value; self.write()
            with self.subTest(field=field), self.assertRaises(ValueError): self.load()
            self.review[field] = original
        self.inherited.assert_not_called()

    def test_changed_review_leaf_refuses_before_inherited(self):
        self.leaf.write_text('changed')
        with self.assertRaises(ValueError): self.load()
        self.inherited.assert_not_called()

    def test_late_review_mutation_refuses_after_inherited(self):
        def inherited(*args, **kwargs):
            self.leaf.write_text('changed during inherited load')
            return self.inputs
        self.inherited.side_effect = inherited
        with self.assertRaises(ValueError): self.load()

    def test_conflicting_inherited_digest_cannot_overwrite_review_graph(self):
        self.inputs['bindings'][str(self.leaf)] = '0'*64
        with self.assertRaises(ValueError): self.load()


if __name__ == '__main__':
    unittest.main()
