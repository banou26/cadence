"""Tiny all12 graph integration with explicitly synthetic inferred captures."""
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

from eval.test_held_layer_pooling import artwork, observation
from probes import run_source_decomposition_baseline as baseline
from probes import capture_source_decomposition_holds as capture
from probes import trial_captured_hold_pooling as trial


POSITIONS = [(30, 28), (35, 25), (23, 33), (30, 28), (30, 28), (30, 28), (0, 28), (30, 28)]
RUNS = [[0, 1, 2], [3], [4, 5], [6, 7]]


def source_image(sid):
    image = observation(sid, POSITIONS[sid] if sid < 8 else (30, 28)).image
    if sid in (4, 5):
        image[:] = np.array([30, 120, 220], np.float32)[np.indices(image.shape[:2])[1] % 3][..., None]
    return image


def source_factory(spec):
    return SimpleNamespace(source_ids=tuple(range(49)),
        source_observation=lambda sid: SimpleNamespace(image=source_image(sid)))


def specs():
    return baseline.specs((80, 100))


def extractor(*, mode='extracted', mismatch=False):
    module = SimpleNamespace(__file__='explicit-pooling-control', OUT=Path('/must-not-use'))
    module.holds_of = lambda entries, boxes, frames, spots: [list(run) for run in RUNS]

    def layers_from(frames, spots, marks, boxes):
        entries = [(sid, *POSITIONS[sid], 16, 14, artwork()[1].copy()) for sid in range(8)]
        return [(entries, module.holds_of(entries, boxes, frames, spots))]
    module.layers_from = layers_from

    def main():
        if mode == 'refused':
            return
        if mode == 'failed':
            raise RuntimeError('explicit synthetic baseline failure')
        shot = Path(sys.argv[1])
        frames = np.stack([cv2.imread(str(shot/f'f{i:05d}.png'), cv2.IMREAD_UNCHANGED) for i in range(49)])
        spots = np.zeros((49, 2), np.float64)
        spots[1], spots[2] = (7, -4), (-10, 8)
        boxes = [(0, 0, 100, 80)]*49
        marks = [np.zeros((80, 100), bool) for _ in range(49)]
        for sid, (x, y) in enumerate(POSITIONS):
            marks[sid][y:y+14, x:x+16] = artwork()[1]
        module.layers_from(frames, spots, marks, boxes)
        out = module.OUT.parent/('layers-'+shot.name)
        out.mkdir()
        plate = frames[0].copy()
        if mismatch:
            plate[0, 0, 0] ^= np.uint16(1)
        cv2.imwrite(str(out/'layer-0-plate.png'), plate)
        baseline.atomic_json(out/'layers.json', dict(shot=shot.name, frames=49, size=[100, 80],
            plate=dict(file='layer-0-plate.png', at=spots.tolist()), layers=[dict(layer=1, states=0, placements=[])]))
    module.main = main
    return module


def make_tiny_capture(root, *, mismatch=False):
    root = Path(root)
    keys = [row['key'] for row in specs()]
    def worker(directory, producers, pin):
        mode = 'extracted' if directory.name == keys[0] else 'failed' if directory.name == keys[-1] else 'refused'
        with patch.object(baseline, '_import_extractor', return_value=extractor(mode=mode)):
            return baseline.worker_case(directory, producers, input_sha256=pin)
    with redirect_stdout(io.StringIO()):
        baseline.run(root/'baseline', source_factory=source_factory, worker=worker, spec_factory=specs)
        result = capture.run(root/'baseline', root/'capture',
            expected_sha256=baseline.sha(root/'baseline/report.json'), allow_test_inputs=True,
            extractor_loader=lambda directory: extractor(mismatch=mismatch))
    path = root/'capture/report.json'
    return path, baseline.sha(path), result


class CapturedHoldPoolingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root/'trial'

    def prepare(self, **kwargs):
        self.path, self.pin, self.capture = make_tiny_capture(self.root, **kwargs)

    def run_trial(self):
        with redirect_stdout(io.StringIO()):
            return trial.run(self.path, self.output, expected_sha256=self.pin, allow_test_inputs=True)

    def test_full_capture_auth_precedes_decodes_and_preserves_all_outcomes(self):
        self.prepare()
        with (patch.object(np, 'load', side_effect=AssertionError('decoded archive during authentication')),
                patch.object(cv2, 'imread', side_effect=AssertionError('decoded source during authentication'))):
            inputs = trial.load_inputs(self.path, expected_sha256=self.pin, allow_test_inputs=True)
        self.assertEqual(len(inputs['cases']), 12)
        result = self.run_trial()
        self.assertEqual(result['case_outcomes'], dict(trial_complete=1, refused=10, failed=1))
        self.assertEqual(result['counts']['runs'], 4)
        self.assertEqual(result['counts']['pooled_registration_proposal'], 1)
        self.assertEqual(result['counts']['singleton_unchanged'], 1)
        self.assertEqual(result['counts']['registration_refused'], 2)
        self.assertEqual(result['counts']['source_occurrences'], 8)
        self.assertTrue(result['all_inferred_runs_retained'])
        self.assertTrue(result['proposal_only'])
        self.assertFalse(result['truth_accessed'])
        self.assertFalse(result['rgb_rewritten'])
        self.assertFalse(result['new_rendering'])
        trial.verify_files(result['input_bindings'])
        trial.verify_files(result['output_bindings'])
        record = baseline._read(result['cases'][specs()[0]['key']]['path'])
        good, singleton, ambiguous, clipped = record['runs']
        self.assertEqual(good['reference_source_id'], 0)
        self.assertEqual(good['old_union_pixels'], 581)
        self.assertEqual(good['new_union_pixels'], 203)
        self.assertEqual(good['new_projected_pixel_occurrences'], 609)
        self.assertEqual([row['reference_origin'] for row in good['registrations']],
            [[30, 28], [35, 25], [23, 33]])
        self.assertGreater(good['changed_projection_pixels'], 0)
        with np.load(good['path'], allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['new_pooled_mask'], artwork()[1])
            self.assertEqual(set(arrays.files), set(good['arrays']))
            for name in arrays.files:
                self.assertEqual(trial.capture._array_sha(arrays[name]), good['arrays'][name]['sha256'])
        self.assertEqual(singleton['status'], 'singleton_unchanged')
        self.assertFalse(singleton['repaired'])
        self.assertEqual(singleton['changed_projection_pixels'], 0)
        self.assertEqual(singleton['registrations'], [])
        for refused, reason in ((ambiguous, 'ambiguous_match'), (clipped, 'reference_clipped')):
            self.assertEqual(refused['status'], 'registration_refused')
            self.assertTrue(any(row['status'] == reason for row in refused['registrations']))
            self.assertIsNone(refused['new_union_pixels'])
            with np.load(refused['path'], allow_pickle=False) as arrays:
                self.assertFalse(any(name.startswith('new_') for name in arrays.files))

    def test_largest_mask_reference_choice_is_fixed_and_ties_use_earliest(self):
        self.prepare()
        inputs = trial.load_inputs(self.path, expected_sha256=self.pin, allow_test_inputs=True)
        key = specs()[0]['key']
        group = inputs['cases'][key]['groups'][0]
        arrays = trial._load_group(group)
        # Explicit unit-only altered mask, not a rebound captured native archive.
        arrays['mask_00000'] = arrays['mask_00000'].copy()
        arrays['mask_00000'][:2] = False
        self.output.mkdir()
        item = trial._trial_run(group, arrays, 0, inputs['baseline']['cases'][key]['inputs'], self.output, 0)
        self.assertEqual(item['reference_source_id'], 1)

    def test_wrong_pin_missing_case_and_incomplete_status_refuse_before_arrays(self):
        self.prepare()
        with patch.object(np, 'load', side_effect=AssertionError('array decoded')):
            with self.assertRaises(ValueError):
                trial.load_inputs(self.path, expected_sha256='0'*64, allow_test_inputs=True)
            saved = baseline._read(self.path)
            del saved['cases'][specs()[-1]['key']]
            baseline.atomic_json(self.path, saved)
            with self.assertRaises(ValueError):
                trial.load_inputs(self.path, expected_sha256=baseline.sha(self.path), allow_test_inputs=True)
            saved['status'] = 'incomplete'
            baseline.atomic_json(self.path, saved)
            with self.assertRaises(ValueError):
                trial.load_inputs(self.path, expected_sha256=baseline.sha(self.path), allow_test_inputs=True)

    def test_replay_mismatch_is_not_a_pooling_population(self):
        self.prepare(mismatch=True)
        with patch.object(np, 'load', side_effect=AssertionError('array decoded')):
            with self.assertRaisesRegex(ValueError, 'faithful'):
                self.run_trial()
        self.assertFalse(self.output.exists())

    def test_group_or_snapshot_tamper_is_rejected_before_any_decode(self):
        self.prepare()
        path = self.root/'capture/cases'/specs()[0]['key']/'groups/layer-00001.npz'
        before = path.read_bytes()
        path.write_bytes(before+b'changed')
        with patch.object(np, 'load', side_effect=AssertionError('array decoded')):
            with self.assertRaises(ValueError):
                self.run_trial()
        path.write_bytes(before)
        source = self.root/'capture/producers/test/extract.py'
        source.write_bytes(source.read_bytes()+b'changed')
        with patch.object(np, 'load', side_effect=AssertionError('array decoded')):
            with self.assertRaises(ValueError):
                self.run_trial()

    def test_test_injections_require_explicit_permission(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'test-injected'):
            trial.load_inputs(self.path, expected_sha256=self.pin)

    def test_final_source_mutation_prevents_complete_trial(self):
        self.prepare()
        original = trial.pool_held_observations
        count = 0
        def mutate(*args, **kwargs):
            nonlocal count
            result = original(*args, **kwargs)
            count += 1
            if count == 3:
                path = self.root/'baseline/cases'/specs()[0]['key']/'input'/specs()[0]['key']/'f00000.png'
                path.write_bytes(path.read_bytes()+b'changed')
            return result
        with patch.object(trial, 'pool_held_observations', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.run_trial()
        self.assertFalse((self.output/'report.json').exists())
        self.assertTrue((self.output/'partial.json').exists())

    def test_late_earlier_output_mutation_cannot_be_rebound_as_success(self):
        self.prepare()
        original = trial._save_run
        saved = []
        def mutate(*args, **kwargs):
            result = original(*args, **kwargs)
            saved.append(result['path'])
            if len(saved) == 4:
                path = Path(saved[0])
                path.write_bytes(path.read_bytes()+b'changed')
            return result
        with patch.object(trial, '_save_run', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.run_trial()
        self.assertFalse((self.output/'report.json').exists())

    def test_fresh_destination_required(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            trial.run(self.root/'missing', self.output, expected_sha256='0'*64)


if __name__ == '__main__':
    unittest.main()
