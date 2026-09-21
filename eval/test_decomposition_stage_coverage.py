"""Tiny stage arithmetic and real all12 synthetic capture-graph controls."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from eval.test_source_decomposition_baseline import tiny_specs, toy_factory
from eval.test_source_decomposition_hold_capture import baseline_worker, fake_extractor
from probes import capture_source_decomposition_holds as capture
from probes import diagnose_decomposition_stage_coverage as diagnostic
from probes import run_source_decomposition_baseline as baseline


class StageMathTests(unittest.TestCase):
    def test_exact_visibility_and_non_nested_transitions(self):
        target = np.array([[1, 1, .5, np.nextafter(np.float32(0), np.float32(1))]], np.float32)
        front = np.array([[1, .5, 0, 0]], np.float32)
        masks = dict(final_split_marks=np.array([[True, False, True, True]]),
            unpooled_entries=np.array([[False, True, True, False]]),
            saved_positive_alpha=np.array([[False, True, False, True]]))
        before = {name: value.copy() for name, value in masks.items()}
        result = diagnostic.stage_counts(masks, target, front)
        self.assertEqual(result['truth_visible_pixels'], dict(target=3, front=2, union=4))
        self.assertEqual(result['target_front_overlap_pixels'], 1)
        self.assertEqual(result['stages']['final_split_marks']['foreground']['target'],
            dict(visible_pixels=3, covered_pixels=2, missing_pixels=1))
        first, second = result['transitions']
        self.assertEqual((first['removed_pixels'], first['added_pixels']), (2, 1))
        self.assertEqual((second['removed_pixels'], second['added_pixels']), (1, 1))
        self.assertEqual(second['foreground']['target'], dict(removed_pixels=1, added_pixels=1))
        self.assertFalse(first['causal_attribution'])
        for name, value in masks.items():
            np.testing.assert_array_equal(value, before[name])

    def test_background_extras_and_empty_foreground_are_not_dropped(self):
        alpha = np.zeros((2, 3), np.float32)
        masks = {name: np.ones((2, 3), bool) for name in diagnostic.STAGES}
        result = diagnostic.stage_counts(masks, alpha, alpha)
        self.assertEqual(result['truth_visible_pixels']['union'], 0)
        for item in result['stages'].values():
            self.assertEqual(item['present_outside_visible_foreground_pixels'], 6)
            self.assertEqual(item['foreground']['union']['missing_pixels'], 0)

    def test_bad_alpha_and_nonboolean_masks_rejected(self):
        alpha = np.zeros((2, 3), np.float32)
        masks = {name: np.ones((2, 3), bool) for name in diagnostic.STAGES}
        for value in (np.nan, -0.1, 1.1):
            changed = alpha.copy()
            changed[0, 0] = value
            with self.assertRaises(ValueError):
                diagnostic.stage_counts(masks, changed, alpha)
        masks['saved_positive_alpha'] = masks['saved_positive_alpha'].astype(np.uint8)
        with self.assertRaises(ValueError):
            diagnostic.stage_counts(masks, alpha, alpha)

    def test_saved_alpha_clips_partial_offscreen_and_retains_small_positive(self):
        state = np.zeros((3, 3, 4), np.uint16)
        state[..., 3] = 1
        placement = SimpleNamespace(state=0, x=-1, y=1)
        layer = SimpleNamespace(states=(state,), placements={48: placement})
        missing = SimpleNamespace(states=(state,), placements={})
        outside = SimpleNamespace(states=(state,), placements={48: SimpleNamespace(state=0, x=20, y=20)})
        manifest = SimpleNamespace(size=(5, 4), frames=49, layers=(layer, layer, missing, outside))
        actual = diagnostic.saved_positive_alpha(manifest, 48)
        expected = np.zeros((4, 5), bool)
        expected[1:4, :2] = True
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(int(state[..., 3].sum()), 9)
        self.assertFalse(diagnostic.saved_positive_alpha(manifest, 0).any())
        with self.assertRaises(ValueError):
            diagnostic.saved_positive_alpha(manifest, True)


class StageTruth:
    source_ids = tuple(range(49))
    source_fps = 24

    def __init__(self, spec, *, on_truth=None, wrong_source=False):
        self.source = toy_factory(spec)
        self.shape = tuple(spec['fixture_kwargs']['screen_shape'])
        self.seen = set()
        self.on_truth, self.wrong_source = on_truth, wrong_source
        self.truth = SimpleNamespace(layers_at=self.layers_at)

    def source_observation(self, sid):
        self.seen.add(sid)
        image = self.source.source_observation(sid).image
        if self.wrong_source:
            image = image.copy()
            image[0, 0, 0] += np.float32(.125)
        return SimpleNamespace(image=image)

    def layers_at(self, time):
        sid = round(time*24)
        if sid not in self.seen:
            raise AssertionError('fixture truth read before corresponding original verification')
        if self.on_truth is not None:
            self.on_truth(sid)
        target, front = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        if sid == 48:
            target[-1, -1], front[0, 0] = 1, .5
        else:
            target[1, 1], front[1, 2] = 1, .5
        return SimpleNamespace(target_alpha=target, occluder_alpha=front)


class StageGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base, self.captured, self.output = self.root/'baseline', self.root/'capture', self.root/'diagnostic'
        self.keys = [item['key'] for item in tiny_specs()]
        self.pin = '0'*64

    def prepare(self):
        def worker(directory, producers, pin):
            index = self.keys.index(directory.name)
            mode = 'extracted' if index < 4 else 'refused' if index < 10 else 'failed'
            return baseline_worker(directory, producers, pin, mode=mode)
        with redirect_stdout(io.StringIO()):
            self.base_report = baseline.run(self.base, source_factory=toy_factory, worker=worker,
                spec_factory=tiny_specs)
            self.capture_report = capture.run(self.base, self.captured,
                expected_sha256=baseline.sha(self.base/'report.json'), allow_test_inputs=True,
                extractor_loader=lambda directory: fake_extractor())
        self.pin = baseline.sha(self.captured/'report.json')

    def run_diagnostic(self, **kwargs):
        return diagnostic.run(self.captured, self.output, expected_sha256=self.pin,
            keys=kwargs.pop('keys', (self.keys[0],)), frames=kwargs.pop('frames', (0, 48)),
            fixture_factory=kwargs.pop('fixture_factory', StageTruth), allow_test_inputs=True, **kwargs)

    def first_capture(self):
        return baseline._read(self.capture_report['cases'][self.keys[0]]['path'])

    def test_complete_all12_graph_bound_before_any_decode_or_truth_and_denominators(self):
        self.prepare()
        factories = []
        original_decoder = diagnostic.captured_masks
        def check_design():
            design = baseline._read(self.output/'suite-design.json')
            self.assertEqual(len(design['capture_outcomes']), 12)
            diagnostic.verify_files(design['input_bindings'])
        def decoder(*args):
            check_design()
            return original_decoder(*args)
        def factory(spec):
            check_design()
            factories.append(spec['key'])
            return StageTruth(spec)
        with (patch.object(diagnostic, 'captured_masks', side_effect=decoder),
                patch.object(capture, 'capture_case', side_effect=AssertionError('inference rerun'))):
            result = self.run_diagnostic(keys=(self.keys[0], self.keys[6], self.keys[11]), fixture_factory=factory)
        self.assertEqual(factories, [self.keys[0]])
        self.assertEqual(result['counts'], dict(declared_cases=12, suite_original_frame_slots=588,
            requested_cases=3, requested_original_frame_slots=6, evaluated_cases=1,
            evaluated_original_frames=2, not_requested_extracted_cases=3,
            baseline_refused_cases=6, baseline_failed_cases=2, unavailable_requested_original_frames=4))
        self.assertTrue(result['all12_case_outcomes_retained'])
        self.assertFalse(result['all_requested_frames_evaluated'])
        self.assertFalse(result['full49_all12_truth_evaluation'])
        self.assertFalse(result['pooling_or_registration_causal_claim'])
        frame = result['cases'][self.keys[0]]['frames'][1]
        self.assertEqual(frame['index'], 48)
        metrics = frame['metrics']
        self.assertEqual(metrics['stages']['final_split_marks']['foreground']['target']['covered_pixels'], 1)
        self.assertEqual(metrics['stages']['unpooled_entries']['foreground']['target']['covered_pixels'], 0)
        self.assertEqual(metrics['stages']['saved_positive_alpha']['foreground']['target']['covered_pixels'], 0)
        self.assertEqual(metrics['transitions'][0]['foreground']['union']['removed_pixels'], 1)
        diagnostic.verify_files(result['input_bindings'])
        diagnostic.verify_files(result['output_bindings'])
        diagnostic.verify_producers(self.output, result['producers'])

    def test_packed_marks_unpooled_union_and_requested_frame_identity(self):
        self.prepare()
        masks = diagnostic.captured_masks(self.first_capture(), (8, 10), (0, 48))
        self.assertEqual(int(masks[0]['final_split_marks'].sum()), 3)
        self.assertEqual(int(masks[0]['unpooled_entries'].sum()), 3)
        self.assertFalse(masks[0]['unpooled_entries'][1, 2])
        self.assertTrue(masks[48]['final_split_marks'][-1, -1])
        self.assertFalse(masks[48]['unpooled_entries'].any())
        record = self.first_capture()
        record['pre_group_stage']['marked_pixels_by_source'][48] = 0
        with self.assertRaisesRegex(ValueError, 'pixel counts'):
            diagnostic.captured_masks(record, (8, 10), (48,))

    def test_changed_any_case_input_refuses_before_array_decode_or_factory(self):
        self.prepare()
        last = baseline._read(self.base_report['cases'][self.keys[-1]]['path'])
        path = Path(last['inputs'][0]['path'])
        path.write_bytes(path.read_bytes()+b'changed')
        with (patch.object(diagnostic.np, 'load', side_effect=AssertionError('decoded before binding')),
                patch.object(diagnostic, '_evaluate_case', side_effect=AssertionError('truth before binding')),
                self.assertRaises(ValueError)):
            self.run_diagnostic()
        self.assertFalse(self.output.exists())

    def test_incomplete_or_unfaithful_root_refuses_before_decode(self):
        self.prepare()
        report = deepcopy(self.capture_report)
        report['all_extracted_cases_faithfully_replayed'] = False
        baseline.atomic_json(self.captured/'report.json', report)
        self.pin = baseline.sha(self.captured/'report.json')
        with patch.object(diagnostic.np, 'load', side_effect=AssertionError('decode')), self.assertRaises(ValueError):
            self.run_diagnostic()
        self.assertFalse(self.output.exists())

    def test_source_mismatch_blocks_truth_and_complete_report(self):
        self.prepare()
        def factory(spec):
            return StageTruth(spec, wrong_source=True, on_truth=lambda sid: self.fail('truth after wrong source'))
        with self.assertRaisesRegex(ValueError, 'fresh original'):
            self.run_diagnostic(fixture_factory=factory)
        self.assertFalse((self.output/'report.json').exists())
        self.assertTrue((self.output/'partial.json').exists())

    def test_late_unrequested_case_mutation_prevents_completion(self):
        self.prepare()
        last = baseline._read(self.base_report['cases'][self.keys[-1]]['path'])
        path = Path(last['inputs'][0]['path'])
        def mutate(sid):
            path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError, 'bound file changed'):
            self.run_diagnostic(frames=(48,), fixture_factory=lambda spec: StageTruth(spec, on_truth=mutate))
        self.assertFalse((self.output/'report.json').exists())
        self.assertTrue((self.output/'partial.json').exists())

    def test_fresh_output_and_explicit_selection_validation(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.run_diagnostic()
        self.output.rmdir()
        for frames in ((48, 0), (48, 48), (49,), (True,), ()):
            with self.assertRaisesRegex(ValueError, 'original IDs'):
                self.run_diagnostic(frames=frames)
        with self.assertRaisesRegex(ValueError, 'case keys'):
            self.run_diagnostic(keys=(self.keys[0], self.keys[0]))


if __name__ == '__main__':
    unittest.main()
