"""Explicit synthetic all12 orchestration, not a native decomposition result."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval.test_source_decomposition_baseline import tiny_specs, toy_factory
from probes import run_source_decomposition_baseline as baseline
from probes import score_source_decomposition_baseline as scorer


def tiny_worker(directory, producer_directory, input_sha256, *, mode='extracted'):
    module = SimpleNamespace(__file__='explicit-scoring-control', OUT=Path('/must-not-use'))

    def main():
        shot = Path(sys.argv[1])
        if mode == 'failed':
            raise ValueError('controlled extractor failure')
        if mode == 'refused':
            return
        output = module.OUT.parent/('layers-'+shot.name)
        output.mkdir()
        if mode == 'malformed':
            baseline.atomic_json(output/'layers.json', dict(shot=shot.name, frames=49))
            return
        source = cv2.imread(str(shot/'f00000.png'), cv2.IMREAD_UNCHANGED)
        height, width = source.shape[:2]
        cv2.imwrite(str(output/'layer-0-plate.png'), source)
        baseline.atomic_json(output/'layers.json', dict(shot=shot.name, frames=49,
            size=[width, height], plate=dict(file='layer-0-plate.png', at=[[0., 0.]]*49), layers=[]))
    module.main = main
    with patch.object(baseline, '_import_extractor', return_value=module):
        return baseline.worker_case(directory, producer_directory, input_sha256=input_sha256)


class TruthCase:
    source_ids = tuple(range(49))
    source_fps = 24

    def __init__(self, spec, *, wrong_index=None, on_truth=None):
        self.source = toy_factory(spec)
        self.shape = tuple(spec['fixture_kwargs']['screen_shape'])
        self.wrong_index, self.on_truth = wrong_index, on_truth
        self.seen = set()
        self.truth = SimpleNamespace(layers_at=self.layers_at)

    def source_observation(self, sid):
        self.seen.add(sid)
        original = self.source.source_observation(sid).image
        if sid == self.wrong_index:
            original = original.copy()
            original[0, 0, 0] += np.float32(.01)
        return SimpleNamespace(image=original)

    def layers_at(self, time):
        sid = round(time*24)
        if sid not in self.seen:
            raise AssertionError('truth accessed before this original source was checked')
        if self.on_truth:
            self.on_truth(sid)
        target, front = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        target[0, 0], front[0, 1] = 1., .5
        return SimpleNamespace(target_alpha=target, occluder_alpha=front)


class SourceDecompositionEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.output = self.root/'baseline', self.root/'scores'

    def make_baseline(self, modes=None, source_factory=toy_factory):
        modes = modes or {}
        def worker(directory, producers, pin):
            return tiny_worker(directory, producers, pin, mode=modes.get(directory.name, 'extracted'))
        with redirect_stdout(io.StringIO()):
            report = baseline.run(self.base, source_factory=source_factory, worker=worker, spec_factory=tiny_specs)
        self.report = report
        self.pin = baseline.sha(self.base/'report.json')
        return report

    def evaluate(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return scorer.run(self.base, self.output, expected_sha256=self.pin,
                fixture_factory=kwargs.pop('fixture_factory', TruthCase), allow_test_inputs=True, **kwargs)

    def repin_root(self):
        baseline.atomic_json(self.base/'report.json', self.report)
        self.pin = baseline.sha(self.base/'report.json')

    def test_actual_all12_graph_and_49frame_population_before_any_truth(self):
        self.make_baseline()
        created = []
        def factory(spec):
            design = scorer._read(self.output/'suite-design.json')
            self.assertEqual(len(design['cases']), 12)
            self.assertEqual(set(design['baseline_outcomes']), set(self.report['cases']))
            scorer.verify_files(design['input_bindings'])
            created.append(spec['key'])
            return TruthCase(spec)
        result = self.evaluate(fixture_factory=factory)
        self.assertEqual(set(created), set(self.report['cases']))
        self.assertEqual(result['counts']['evaluated'], 12)
        self.assertEqual(result['counts']['evaluated_original_frames'], 588)
        self.assertEqual(result['counts']['source_frames_checked'], 588)
        self.assertEqual(result['counts']['source_preservation_failures'], 0)
        self.assertTrue(result['all49_frames_evaluated_for_all12'])
        self.assertTrue(result['all_declared_outcomes_retained'])
        self.assertEqual(result['evaluated_frame_summary']['frames'], 588)
        self.assertFalse(result['artifact_free_claim'])
        self.assertFalse(result['output_retimed'])
        scorer.verify_files(result['input_bindings'])
        scorer.verify_files(result['output_bindings'])
        scorer.verify_producers(self.output, result['producers'])
        for item in result['cases'].values():
            case = scorer._read(item['path'])
            self.assertEqual([frame['index'] for frame in case['frames']], list(range(49)))
            self.assertTrue(all(frame['source_preserved'] for frame in case['frames']))
            self.assertEqual(case['summary']['missed_foreground_pixels'], 49*2)
            self.assertEqual(case['summary']['scenery_carried_pixels'], 0)
            self.assertEqual(case['summary']['screen_pixels'], 49*80)
            self.assertEqual(case['summary']['sampling_uncovered_pixels'], 0)
            self.assertLess(case['summary']['rgb_max_error'], .00002)
            self.assertFalse(case['summary']['object_identity_or_intermediate_motion_verified'])

    def test_refused_failed_and_malformed_are_kept_in_denominator(self):
        keys = [spec['key'] for spec in tiny_specs()]
        self.make_baseline({keys[0]: 'refused', keys[1]: 'failed', keys[2]: 'malformed'})
        result = self.evaluate()
        self.assertEqual(result['counts']['cases'], 12)
        self.assertEqual(result['counts']['evaluated'], 9)
        self.assertEqual(result['counts']['refused'], 1)
        self.assertEqual(result['counts']['failed'], 1)
        self.assertEqual(result['counts']['malformed'], 1)
        self.assertEqual(result['counts']['expected_original_frames'], 588)
        self.assertEqual(result['counts']['extracted_original_frames'], 490)
        self.assertEqual(result['counts']['source_frames_checked'], 490)
        self.assertEqual(result['counts']['evaluated_original_frames'], 441)
        self.assertFalse(result['all49_frames_evaluated_for_all12'])
        malformed = scorer._read(result['cases'][keys[2]]['path'])
        self.assertEqual(len(malformed['frames']), 49)
        self.assertTrue(all(frame['status'] == 'malformed' for frame in malformed['frames']))
        self.assertIsNone(malformed['summary'])

    def test_source_mismatch_is_explicit_and_does_not_select_truth_for_wrong_frame(self):
        self.make_baseline()
        key = tiny_specs()[0]['key']
        truth_seen = []
        def factory(spec):
            return TruthCase(spec, wrong_index=17 if spec['key'] == key else None,
                on_truth=truth_seen.append if spec['key'] == key else None)
        result = self.evaluate(fixture_factory=factory)
        self.assertEqual(result['counts']['source_preservation_failed'], 1)
        self.assertEqual(result['counts']['source_preservation_failures'], 1)
        self.assertEqual(result['counts']['source_frames_checked'], 588)
        self.assertEqual(result['counts']['evaluated_original_frames'], 587)
        self.assertNotIn(17, truth_seen)
        case = scorer._read(result['cases'][key]['path'])
        self.assertEqual(len(case['frames']), 49)
        self.assertFalse(case['frames'][17]['source_preserved'])
        self.assertIsNone(case['frames'][17]['metrics'])
        self.assertFalse(case['summary']['all49_original_frames_evaluated'])

    def test_test_injected_roots_rejected_by_default_without_truth(self):
        self.make_baseline()
        factory = unittest.mock.Mock(side_effect=AssertionError('truth reached'))
        with self.assertRaisesRegex(ValueError, 'test-injected'):
            scorer.run(self.base, self.output, expected_sha256=self.pin, fixture_factory=factory)
        factory.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_wrong_root_pin_or_missing_last_case_fails_before_truth(self):
        self.make_baseline()
        with self.assertRaises(ValueError):
            scorer.load_baseline(self.base, expected_sha256='0'*64, allow_test_inputs=True)
        del self.report['cases'][tiny_specs()[-1]['key']]
        self.repin_root()
        factory = unittest.mock.Mock(side_effect=AssertionError('truth reached'))
        with self.assertRaises(ValueError):
            self.evaluate(fixture_factory=factory)
        factory.assert_not_called()

    def test_missing_or_extra_output_binding_rejected_before_truth(self):
        self.make_baseline()
        original = deepcopy(self.report)
        source = next(name for name in self.report['output_bindings'] if name.endswith('f00048.png'))
        for extra in (False, True):
            with self.subTest(extra=extra):
                self.report = deepcopy(original)
                if extra:
                    unused = self.root/'extra'
                    unused.write_text('not in the baseline output graph')
                    self.report['output_bindings'][str(unused)] = baseline.sha(unused)
                else:
                    del self.report['output_bindings'][source]
                self.repin_root()
                with self.assertRaisesRegex(ValueError, 'closure'):
                    scorer.load_baseline(self.base, expected_sha256=self.pin, allow_test_inputs=True)

    def test_snapshot_mutation_rejected_before_truth(self):
        self.make_baseline()
        target = self.base/'producers/test/extract.py'
        target.write_bytes(target.read_bytes()+b'\n# synthetic corruption\n')
        factory = unittest.mock.Mock(side_effect=AssertionError('truth reached'))
        with self.assertRaises(ValueError):
            self.evaluate(fixture_factory=factory)
        factory.assert_not_called()

    def test_final_input_mutation_prevents_completion(self):
        self.make_baseline()
        key = tiny_specs()[0]['key']
        target = self.base/'cases'/key/'input'/key/'f00000.png'
        last = list(self.report['cases'])[-1]
        def factory(spec):
            if spec['key'] == last:
                target.write_bytes(target.read_bytes()+b'trailing mutation')
            return TruthCase(spec)
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.evaluate(fixture_factory=factory)
        self.assertFalse((self.output/'report.json').exists())
        self.assertTrue((self.output/'partial.json').is_file())

    def test_final_previously_written_output_mutation_prevents_completion(self):
        self.make_baseline()
        calls = []
        def factory(spec):
            if calls:
                path = self.output/'cases'/(calls[0]+'.json')
                if len(calls) == 11:
                    path.write_text('{}')
            calls.append(spec['key'])
            return TruthCase(spec)
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.evaluate(fixture_factory=factory)
        self.assertFalse((self.output/'report.json').exists())

    def test_one_frame_truth_failure_does_not_drop_other_frames_or_cases(self):
        self.make_baseline()
        key = tiny_specs()[0]['key']
        def on_truth(sid):
            if sid == 48:
                raise RuntimeError('controlled final truth failure')
        def factory(spec):
            return TruthCase(spec, on_truth=on_truth if spec['key'] == key else None)
        result = self.evaluate(fixture_factory=factory)
        self.assertEqual(result['counts']['evaluation_failed'], 1)
        self.assertEqual(result['counts']['evaluated'], 11)
        self.assertEqual(result['counts']['evaluated_original_frames'], 587)
        case = scorer._read(result['cases'][key]['path'])
        self.assertEqual(len(case['frames']), 49)
        self.assertEqual(case['frames'][48]['status'], 'evaluation_failed')

    def test_fixture_construction_failure_keeps_all49_explicit_unscored_rows(self):
        self.make_baseline()
        key = tiny_specs()[0]['key']
        def factory(spec):
            if spec['key'] == key:
                raise RuntimeError('controlled fixture construction failure')
            return TruthCase(spec)
        result = self.evaluate(fixture_factory=factory)
        self.assertEqual(result['counts']['evaluation_failed'], 1)
        self.assertEqual(result['counts']['evaluated_original_frames'], 539)
        case = scorer._read(result['cases'][key]['path'])
        self.assertEqual(len(case['frames']), 49)
        self.assertTrue(all(frame['status'] == 'not_evaluated' for frame in case['frames']))
        self.assertEqual(case['source_frames_checked'], 0)

    def test_one_original_read_failure_keeps_all49_rows_and_other_truth(self):
        self.make_baseline()
        key = tiny_specs()[0]['key']
        def factory(spec):
            case = TruthCase(spec)
            original = case.source_observation
            def source(sid):
                if spec['key'] == key and sid == 17:
                    raise RuntimeError('controlled source generation failure')
                return original(sid)
            case.source_observation = source
            return case
        result = self.evaluate(fixture_factory=factory)
        self.assertEqual(result['counts']['source_preservation_failed'], 1)
        self.assertEqual(result['counts']['source_frames_checked'], 588)
        self.assertEqual(result['counts']['source_preservation_failures'], 1)
        case = scorer._read(result['cases'][key]['path'])
        self.assertEqual(len(case['frames']), 49)
        self.assertEqual(case['frames'][17]['status'], 'source_preservation_failed')
        self.assertEqual(case['frames'][48]['status'], 'evaluated')

    def test_fresh_destination_required(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            scorer.run(self.base, self.output, expected_sha256='0'*64)


if __name__ == '__main__':
    unittest.main()
