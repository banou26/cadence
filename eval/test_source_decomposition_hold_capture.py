"""Tiny observed-call/replay controls, with explicit synthetic extractor hooks."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval.test_source_decomposition_baseline import tiny_specs, toy_factory
from probes import run_source_decomposition_baseline as baseline
from probes import capture_source_decomposition_holds as capture


def fake_extractor(*, mode='extracted', mismatch=False, on_main=None, bypass_stage=False):
    module = SimpleNamespace(__file__='explicit-observer-control', OUT=Path('/must-not-use'),
        returned_runs=[[0, 1], [2]], calls=0, returned_layers=None, layers_calls=0)

    def holds(entries, boxes, frames, spots):
        module.calls += 1
        return module.returned_runs

    module.holds_of = holds

    def layers(frames, spots, marks, boxes):
        module.layers_calls += 1
        masks = [marks[i][1:3, 1+i:3+i].copy() for i in range(3)]
        entries = [(i, 1+i, 1, 2, 2, masks[i]) for i in range(3)]
        runs = module.holds_of(entries, boxes, frames, spots)
        if runs is not module.returned_runs:
            raise AssertionError('observer replaced returned run object')
        # Stand in for later final pooling. The observer must retain false pixels.
        for mask in masks:
            mask[:] = True
        module.returned_layers = [(entries, runs)]
        return module.returned_layers

    module.layers_from = layers

    def main():
        shot = Path(sys.argv[1])
        if on_main is not None:
            on_main(shot)
        if mode == 'refused':
            return
        if mode == 'failed':
            raise RuntimeError('controlled baseline extraction failure')
        frames = np.stack([cv2.imread(str(shot/f'f{i:05d}.png'), cv2.IMREAD_UNCHANGED) for i in range(49)])
        before = frames.copy()
        shape = frames.shape[1:3]
        spots = np.column_stack((np.arange(49)*.25, np.arange(49)*-.5)).astype(np.float64)
        boxes = [(0, 0, shape[1], shape[0])]*49
        marks = [np.zeros(shape, bool) for _ in range(49)]
        for i in range(3):
            marks[i][1:3, 1+i:3+i] = [[True, False], [True, True]]
        # This tiny mark is dropped by the mock grouping, before any holds call.
        marks[48][-1, -1] = True
        result = (layers if bypass_stage else module.layers_from)(frames, spots, marks, boxes)
        if result is not module.returned_layers:
            raise AssertionError('observer replaced returned layer object')
        if not np.array_equal(before, frames):
            raise AssertionError('observer changed source pixels')
        out = module.OUT.parent/('layers-'+shot.name)
        out.mkdir()
        plate = frames[0].copy()
        if mismatch:
            plate[0, 0, 0] ^= np.uint16(1)
        cv2.imwrite(str(out/'layer-0-plate.png'), plate)
        baseline.atomic_json(out/'layers.json', dict(shot=shot.name, frames=49,
            size=[shape[1], shape[0]], plate=dict(file='layer-0-plate.png', at=spots.tolist()),
            layers=[dict(layer=1, states=0, placements=[])]))
    module.main = main
    return module


def baseline_worker(directory, producers, pin, *, mode='extracted'):
    with patch.object(baseline, '_import_extractor', return_value=fake_extractor(mode=mode)):
        return baseline.worker_case(directory, producers, input_sha256=pin)


class HoldCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.output = self.root/'baseline', self.root/'capture'

    def make_baseline(self, *, four=True):
        keys = [spec['key'] for spec in tiny_specs()]
        def worker(directory, producers, pin):
            index = keys.index(directory.name)
            mode = 'extracted' if not four or index < 4 else 'refused' if index < 10 else 'failed'
            return baseline_worker(directory, producers, pin, mode=mode)
        self.base_report = baseline.run(self.base, source_factory=toy_factory, worker=worker, spec_factory=tiny_specs)
        self.pin = baseline.sha(self.base/'report.json')
        return self.base_report

    def run_capture(self, loader=None):
        with redirect_stdout(io.StringIO()):
            return capture.run(self.base, self.output, expected_sha256=self.pin,
                allow_test_inputs=True, extractor_loader=(lambda directory: fake_extractor()) if loader is None else loader)

    def first_record(self):
        key = tiny_specs()[0]['key']
        return baseline._read(self.base_report['cases'][key]['path'])

    def test_all12_inferred_inputs_and_runs_are_saved_before_final_pool(self):
        self.make_baseline()
        def loader(directory):
            design = baseline._read(self.output/'suite-design.json')
            self.assertEqual(len(design['cases']), 12)
            capture.verify_files(design['input_bindings'])
            return fake_extractor()
        with (patch.object(baseline, '_default_factory', side_effect=AssertionError('fixture used')),
                patch.object(capture.scorer, '_default_factory', side_effect=AssertionError('truth used'))):
            result = self.run_capture(loader)
        self.assertEqual(result['counts'], dict(cases=12, faithful_capture=4, replay_mismatch=0,
            replay_failed=0, refused=6, failed=2, baseline_extracted=4, groups=4, runs=8, usable_cases=4))
        self.assertTrue(result['all_extracted_cases_faithfully_replayed'])
        self.assertTrue(result['complete_capture_graph_frozen'])
        self.assertFalse(result['new_pooling_applied'])
        self.assertFalse(result['truth_accessed'])
        self.assertTrue(result['testing_injections']['extractor_loader'])
        capture.verify_files(result['input_bindings'])
        capture.verify_files(result['output_bindings'])
        for item in result['cases'].values():
            record = baseline._read(item['path'])
            if item['baseline_status'] != 'extracted':
                self.assertEqual(item['status'], item['baseline_status'])
                self.assertEqual(record['groups'], [])
                self.assertFalse(record['usable_for_pooling'])
                continue
            self.assertTrue(record['faithful_capture'])
            self.assertTrue(record['pre_group_capture_valid'])
            self.assertEqual(record['expected_relative_outputs'], record['actual_relative_outputs'])
            self.assertEqual(record['replay_differences'], [])
            group = record['groups'][0]
            self.assertEqual(group['runs'], [[0, 1], [2]])
            self.assertEqual(group['source_shape'], [8, 10])
            self.assertEqual(group['entry_count'], 3)
            with np.load(group['path'], allow_pickle=False) as arrays:
                self.assertEqual(set(arrays.files), set(group['arrays']))
                np.testing.assert_array_equal(arrays['entry_frame_ids'], [0, 1, 2])
                np.testing.assert_array_equal(arrays['entry_boxes'], [[1, 1, 2, 2], [2, 1, 2, 2], [3, 1, 2, 2]])
                np.testing.assert_array_equal(arrays['run_frame_ids'], [0, 1, 2])
                np.testing.assert_array_equal(arrays['run_offsets'], [0, 2, 3])
                np.testing.assert_array_equal(arrays['camera_spots'][:, 0], np.arange(49)*.25)
                for name, metadata in group['arrays'].items():
                    self.assertEqual(str(arrays[name].dtype), metadata['dtype'])
                    self.assertEqual(list(arrays[name].shape), metadata['shape'])
                    self.assertEqual(capture._array_sha(arrays[name]), metadata['sha256'])
                for i in range(3):
                    self.assertFalse(arrays[f'mask_{i:05d}'][0, 1])
            stage = record['pre_group_stage']
            self.assertEqual(stage['source_count'], 49)
            self.assertEqual(stage['marked_pixel_occurrences'], 10)
            self.assertEqual(stage['layer_count'], 1)
            with np.load(stage['path'], allow_pickle=False) as arrays:
                marks = np.unpackbits(arrays['packed_final_marks'], axis=2,
                    count=stage['source_shape'][1], bitorder=stage['bitorder']).astype(bool)
                self.assertEqual(marks.shape, (49, 8, 10))
                self.assertTrue(marks[48, -1, -1])
                self.assertFalse(marks[0, 1, 2])
                self.assertEqual(int(marks.sum()), 10)
                np.testing.assert_array_equal(arrays['marked_pixels'], marks.sum(axis=(1, 2)))
                for name, metadata in stage['arrays'].items():
                    self.assertEqual(str(arrays[name].dtype), metadata['dtype'])
                    self.assertEqual(list(arrays[name].shape), metadata['shape'])
                    self.assertEqual(capture._array_sha(arrays[name]), metadata['sha256'])
            self.assertNotIn(48, [sid for run in group['runs'] for sid in run])

    def test_replay_mismatch_is_retained_and_never_usable(self):
        self.make_baseline()
        result = self.run_capture(lambda directory: fake_extractor(mismatch=True))
        self.assertEqual(result['counts']['replay_mismatch'], 4)
        self.assertEqual(result['counts']['usable_cases'], 0)
        self.assertEqual(result['counts']['groups'], 4)
        self.assertFalse(result['all_extracted_cases_faithfully_replayed'])
        for item in result['cases'].values():
            if item['baseline_status'] == 'extracted':
                report = baseline._read(item['path'])
                self.assertFalse(report['faithful_capture'])
                self.assertFalse(report['usable_for_pooling'])
                self.assertEqual([row['path'] for row in report['replay_differences']], ['layer-0-plate.png'])

    def test_replay_exception_and_new_refusal_remain_explicit(self):
        self.make_baseline()
        calls = []
        def loader(directory):
            calls.append(1)
            return fake_extractor(mode='failed' if len(calls) % 2 else 'refused')
        result = self.run_capture(loader)
        self.assertEqual(result['counts']['replay_failed'], 2)
        self.assertEqual(result['counts']['replay_mismatch'], 2)
        self.assertEqual(result['counts']['groups'], 0)
        self.assertEqual(result['counts']['cases'], 12)

    def test_wrapper_returns_exact_original_result_and_restores_module_state(self):
        self.make_baseline()
        module = fake_extractor()
        original, original_layers = module.holds_of, module.layers_from
        original_out, argv, threads = module.OUT, sys.argv, cv2.getNumThreads()
        report = capture.capture_case(self.first_record(), self.output, self.base/'producers',
            extractor_loader=lambda directory: module)
        self.assertEqual(report['status'], 'faithful_capture')
        self.assertEqual(module.calls, 1)
        self.assertEqual(module.layers_calls, 1)
        self.assertIs(module.holds_of, original)
        self.assertIs(module.layers_from, original_layers)
        self.assertEqual(module.OUT, original_out)
        self.assertIs(sys.argv, argv)
        self.assertEqual(cv2.getNumThreads(), threads)

    def test_bad_root_or_testing_root_refused_before_observer(self):
        self.make_baseline()
        loader = unittest.mock.Mock(side_effect=AssertionError('observer used'))
        with self.assertRaises(ValueError):
            capture.run(self.base, self.output, expected_sha256='0'*64, allow_test_inputs=True, extractor_loader=loader)
        with self.assertRaisesRegex(ValueError, 'test-injected'):
            capture.run(self.base, self.output, expected_sha256=self.pin, extractor_loader=loader)
        loader.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_source_mutation_blocks_final_publication(self):
        self.make_baseline()
        changed = []
        def mutate(shot):
            if not changed:
                path = shot/'f00000.png'
                path.write_bytes(path.read_bytes()+b'changed')
                changed.append(path)
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.run_capture(lambda directory: fake_extractor(on_main=mutate))
        self.assertFalse((self.output/'report.json').exists())
        self.assertTrue((self.output/'partial.json').exists())

    def test_late_prior_capture_mutation_blocks_final_publication(self):
        self.make_baseline()
        calls = []
        def loader(directory):
            calls.append(1)
            if len(calls) == 4:
                first = tiny_specs()[0]['key']
                path = self.output/'cases'/first/'groups/layer-00001.npz'
                path.write_bytes(path.read_bytes()+b'changed')
            return fake_extractor()
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.run_capture(loader)
        self.assertFalse((self.output/'report.json').exists())

    def test_fresh_outputs_and_producer_pins_protect_existing_data(self):
        self.make_baseline()
        self.output.mkdir()
        marker = self.output/'keep'
        marker.write_text('untouched')
        with self.assertRaises(ValueError):
            self.run_capture()
        self.assertEqual(marker.read_text(), 'untouched')
        snapshot = self.base/'producers/test/extract.py'
        snapshot.write_bytes(snapshot.read_bytes()+b'changed')
        with self.assertRaises(ValueError):
            capture.capture_case(self.first_record(), self.root/'case', self.base/'producers')
        self.assertFalse((self.root/'case').exists())

    def test_original_hold_failure_preserves_detached_inputs_but_no_success_claim(self):
        self.make_baseline()
        module = fake_extractor()
        def broken(*args):
            raise ValueError('original holds failed')
        module.holds_of = broken
        result = capture.capture_case(self.first_record(), self.output, self.base/'producers',
            extractor_loader=lambda directory: module)
        self.assertEqual(result['status'], 'replay_failed')
        self.assertFalse(result['faithful_capture'])
        self.assertEqual(result['groups'][0]['status'], 'holds_failed')
        self.assertEqual(result['groups'][0]['runs'], [])
        with np.load(result['groups'][0]['path'], allow_pickle=False) as arrays:
            self.assertFalse(arrays['mask_00000'][0, 1])
            self.assertEqual(arrays['run_frame_ids'].size, 0)

    def test_replaced_or_incomplete_original_runs_are_not_certified(self):
        self.make_baseline()
        module = fake_extractor()
        module.returned_runs = [[0, 2]]
        result = capture.capture_case(self.first_record(), self.output, self.base/'producers',
            extractor_loader=lambda directory: module)
        self.assertEqual(result['status'], 'replay_failed')
        self.assertFalse(result['faithful_capture'])
        self.assertIn('partition', result['failure']['message'])

    def test_mutating_original_hold_call_is_not_certified(self):
        self.make_baseline()
        module = fake_extractor()
        def mutating(entries, boxes, frames, spots):
            frames[0, 0, 0, 0] ^= np.uint16(1)
            return module.returned_runs
        module.holds_of = mutating
        result = capture.capture_case(self.first_record(), self.output, self.base/'producers',
            extractor_loader=lambda directory: module)
        self.assertEqual(result['status'], 'replay_failed')
        self.assertIn('mutated', result['failure']['message'])

    def test_missing_pre_group_stage_cannot_be_faithful_despite_identical_outputs(self):
        self.make_baseline()
        result = capture.capture_case(self.first_record(), self.output, self.base/'producers',
            extractor_loader=lambda directory: fake_extractor(bypass_stage=True))
        self.assertEqual(result['status'], 'replay_mismatch')
        self.assertTrue(result['exact_baseline_output_match'])
        self.assertEqual(result['group_count'], 1)
        self.assertIsNone(result['pre_group_stage'])
        self.assertFalse(result['pre_group_capture_valid'])
        self.assertFalse(result['faithful_capture'])
        self.assertFalse(result['usable_for_pooling'])

    def test_mutated_final_split_inputs_are_preserved_but_not_certified(self):
        self.make_baseline()
        module = fake_extractor()
        original = module.layers_from
        def mutating(frames, spots, marks, boxes):
            result = original(frames, spots, marks, boxes)
            marks[48][-1, -1] = False
            return result
        module.layers_from = mutating
        result = capture.capture_case(self.first_record(), self.output, self.base/'producers',
            extractor_loader=lambda directory: module)
        self.assertEqual(result['status'], 'replay_failed')
        self.assertFalse(result['pre_group_capture_valid'])
        stage = result['pre_group_stage']
        self.assertEqual(stage['status'], 'layer_grouping_failed')
        with np.load(stage['path'], allow_pickle=False) as arrays:
            self.assertEqual(int(arrays['marked_pixels'][48]), 1)

    def test_changed_pre_group_archive_prevents_case_publication(self):
        self.make_baseline()
        module = fake_extractor()
        original = module.main
        def mutate():
            original()
            path = self.output/'pre-group/final-split-marks.npz'
            path.write_bytes(path.read_bytes()+b'changed')
        module.main = mutate
        with self.assertRaisesRegex(ValueError, 'changed'):
            capture.capture_case(self.first_record(), self.output, self.base/'producers',
                extractor_loader=lambda directory: module)
        self.assertFalse((self.output/'capture-result.json').exists())


if __name__ == '__main__':
    unittest.main()
