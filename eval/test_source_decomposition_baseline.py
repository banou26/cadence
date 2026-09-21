"""Tiny image-only controls; synthetic injections are not native evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from probes import run_source_decomposition_baseline as baseline


def tiny_specs():
    return baseline.specs((8, 10))


class ImageOnlyObservation:
    def __init__(self, image):
        self.image = image

    def __getattr__(self, name):
        raise AssertionError('non-image observation field read: '+name)


class ImageOnlyCase:
    source_ids = tuple(range(49))

    def __init__(self, shape=(8, 10), *, fail=None):
        self.fail = fail
        self.image = np.random.default_rng(137).uniform(5, 250, (*shape, 3)).astype(np.float32)
        self.image.flags.writeable = False

    def source_observation(self, sid):
        if sid == self.fail:
            raise RuntimeError('synthetic original export failure')
        return ImageOnlyObservation(self.image)

    def __getattr__(self, name):
        raise AssertionError('non-image case field read: '+name)


def toy_factory(spec):
    return ImageOnlyCase(tuple(spec['fixture_kwargs']['screen_shape']))


def fake_extractor(mode='extracted'):
    module = SimpleNamespace(__file__='explicit-test-extractor', OUT=Path('/must-not-use'))

    def main():
        shot = Path(sys.argv[1])
        names = sorted(shot.iterdir())
        if [name.name for name in names] != [f'f{i:05d}.png' for i in range(49)]:
            raise AssertionError('non-original file reached inference')
        for name in names:
            if cv2.imread(str(name), cv2.IMREAD_UNCHANGED).dtype != np.uint16:
                raise AssertionError('original precision lost before inference')
        if mode == 'failed':
            raise IndexError('synthetic empty-envelope failure')
        if mode == 'refused':
            print('synthetic refusal')
            return
        out = module.OUT.parent/('layers-'+shot.name)
        out.mkdir()
        baseline.atomic_json(out/'layers.json', {'shot': shot.name, 'frames': 49})
        cv2.imwrite(str(out/'layer-0-plate.png'), np.zeros((8, 10, 3), np.uint8))
    module.main = main
    return module


def toy_worker(directory, producer_directory, input_sha256, *, mode='extracted'):
    with patch.object(baseline, '_import_extractor', return_value=fake_extractor(mode)):
        return baseline.worker_case(directory, producer_directory, input_sha256=input_sha256)


def prepare_worker(root, *, shape=(8, 10)):
    spec = tiny_specs()[0]
    spec['fixture_kwargs']['screen_shape'] = list(shape)
    directory = root/spec['key']
    directory.mkdir()
    rows = []
    baseline._export(spec, directory, toy_factory, rows)
    path = directory/'input-report.json'
    baseline.atomic_json(path, dict(status='complete_image_only_original_inputs', key=spec['key'],
        source_frames=49, source_fps=24, image_shape=rows[0]['shape'], inputs=rows,
        original_quantization=baseline.POLICY['original_quantization']))
    baseline.freeze_producers(root, baseline.CLAUDE_PINS)
    return directory, root/'producers', baseline.sha(path)


class BaselineTest(unittest.TestCase):
    def test_quantization_retains_fractional_originals_without_uint8_step(self):
        image = np.array([[[0, 255, 12.12345], [1/514, 35.499, 101.001]]], np.float32)
        original = image.copy()
        encoded, record = baseline.encode_original(image)
        self.assertEqual(encoded.dtype, np.uint16)
        np.testing.assert_array_equal(encoded, np.rint(image.astype(np.float64)*257).astype(np.uint16))
        self.assertLessEqual(record['maximum_quantization_error_codes'], 1/514+1e-13)
        self.assertGreater(record['maximum_quantization_error_codes'], 0)
        np.testing.assert_array_equal(image, original)
        encoded[:] = 0
        np.testing.assert_array_equal(image, original)

    def test_invalid_images_rejected(self):
        good = np.ones((2, 3, 3), np.float32)
        for image in (good.astype(np.uint8), good.astype(object), good[:, :, 0],
                      good*float('nan'), good*float('inf'), good*-1, good*256,
                      np.zeros((0, 3, 3), np.float32)):
            with self.subTest(dtype=image.dtype, shape=image.shape), self.assertRaises(ValueError):
                baseline.encode_original(image)

    def test_all12_tiny_images_only_and_all_statuses_retained(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            called = []
            def source(spec):
                design = baseline._read(out/'suite-design.json')
                self.assertEqual(len(design['cases']), 12)
                self.assertEqual(design['claude_producer_pins'], baseline.CLAUDE_PINS)
                baseline.verify_producers(out, design['producers'])
                called.append(spec['key'])
                return toy_factory(spec)
            def worker(directory, producers, pin):
                mode = 'failed' if len(called) == 1 else 'refused' if directory.name.endswith('-grain') else 'extracted'
                return toy_worker(directory, producers, pin, mode=mode)
            result = baseline.run(out, source_factory=source, worker=worker, spec_factory=tiny_specs)
            self.assertEqual(called, [spec['key'] for spec in tiny_specs()])
            self.assertEqual(result['counts'], dict(cases=12, extracted=5, refused=6, failed=1))
            self.assertTrue(result['all_declared_cases_attempted'])
            self.assertFalse(result['extraction_success_for_all'])
            self.assertEqual(result['design']['testing_injections'],
                dict(source_factory=True, worker=True, spec_factory=True))
            self.assertFalse(result['truth_evaluated'])
            self.assertFalse(result['output_retimed'])
            self.assertFalse(result['artifact_free_claim'])
            baseline.verify_files(result['output_bindings'])
            for key, item in result['cases'].items():
                report = baseline._read(item['path'])
                self.assertEqual(report['counts']['original_inputs'], 49)
                self.assertEqual([row['index'] for row in report['inputs']], list(range(49)))
                self.assertTrue(all(row['time_denominator'] == 24 for row in report['inputs']))
                extractor = report['extractor']
                self.assertEqual(extractor['claude_producer_bindings'],
                    {str(out/'producers'/name): digest for name, digest in baseline.CLAUDE_PINS.items()})
                self.assertFalse(extractor['truth_or_scorer_invoked'])
                self.assertEqual(extractor['runtime']['opencv_threads'], 1)
                self.assertTrue(Path(extractor['output_directory']).is_relative_to(out/'cases'/key))
                self.assertEqual(extractor['manifest'] is not None, item['status'] == 'extracted')

    def test_source_export_and_malformed_worker_failures_do_not_skip_other_cases(self):
        with TemporaryDirectory() as tmp:
            specs = tiny_specs()
            def source(spec):
                return ImageOnlyCase(fail=3 if spec['key'] == specs[0]['key'] else None)
            def worker(directory, producers, pin):
                if directory.name == specs[1]['key']:
                    return {'key': 'wrong'}
                return toy_worker(directory, producers, pin, mode='refused')
            result = baseline.run(Path(tmp)/'run', source_factory=source, worker=worker, spec_factory=tiny_specs)
            self.assertEqual(result['counts'], dict(cases=12, extracted=0, refused=10, failed=2))
            first = baseline._read(result['cases'][specs[0]['key']]['path'])
            self.assertEqual(len(first['inputs']), 3)
            self.assertIsNone(first['input_report'])
            self.assertIsNone(first['extractor'])
            second = baseline._read(result['cases'][specs[1]['key']]['path'])
            self.assertEqual(len(second['inputs']), 49)
            self.assertIsNone(second['extractor'])

    def test_existing_suite_refused_unchanged(self):
        with TemporaryDirectory() as tmp:
            marker = Path(tmp)/'keep'
            marker.write_text('existing output')
            with self.assertRaisesRegex(ValueError, 'fresh'):
                baseline.run(tmp, spec_factory=tiny_specs)
            self.assertEqual(marker.read_text(), 'existing output')

    def test_subset_refused_before_output_creation(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            with self.assertRaises(ValueError):
                baseline.run(out, spec_factory=lambda: tiny_specs()[:1])
            self.assertFalse(out.exists())

    def test_literal_claude_pin_refusal_before_sources(self):
        with TemporaryDirectory() as tmp, patch.dict(baseline.CLAUDE_PINS, {'test/extract.py': '0'*64}):
            out = Path(tmp)/'run'
            with self.assertRaises(ValueError):
                baseline.run(out, source_factory=lambda spec: self.fail('source accessed'), spec_factory=tiny_specs)
            self.assertFalse(out.exists())

    def test_worker_fresh_output_and_restore_global_state(self):
        with TemporaryDirectory() as tmp:
            case, producers, pin = prepare_worker(Path(tmp))
            old_argv, old_threads = sys.argv, cv2.getNumThreads()
            result = toy_worker(case, producers, pin)
            self.assertIs(sys.argv, old_argv)
            self.assertEqual(cv2.getNumThreads(), old_threads)
            before = baseline._tree(case)
            with self.assertRaisesRegex(ValueError, 'fresh'):
                toy_worker(case, producers, pin)
            self.assertEqual(baseline._tree(case), before)
            self.assertEqual(result['status'], 'extracted')

    def test_missing_changed_or_extra_png_rejected_before_extractor(self):
        for damage in ('missing', 'changed', 'extra'):
            with self.subTest(damage=damage), TemporaryDirectory() as tmp:
                case, producers, pin = prepare_worker(Path(tmp))
                shot = case/'input'/case.name
                if damage == 'missing':
                    (shot/'f00000.png').unlink()
                elif damage == 'changed':
                    (shot/'f00000.png').write_bytes(b'changed')
                else:
                    (shot/'truth.json').write_text('{}')
                with patch.object(baseline, '_import_extractor', side_effect=AssertionError('inference accessed')):
                    with self.assertRaises(ValueError):
                        baseline.worker_case(case, producers, input_sha256=pin)
                self.assertFalse((case/'worker-result.json').exists())

    def test_changed_snapshot_rejected_before_extractor(self):
        with TemporaryDirectory() as tmp:
            case, producers, pin = prepare_worker(Path(tmp))
            (producers/'test/extract.py').write_text('changed')
            with self.assertRaises(ValueError):
                baseline.worker_case(case, producers, input_sha256=pin)
            self.assertFalse((case/'worker-result.json').exists())

    def test_late_previous_output_or_source_mutation_refuses_complete_root(self):
        for role in ('source', 'output'):
            with self.subTest(role=role), TemporaryDirectory() as tmp:
                out = Path(tmp)/'run'
                count = 0
                first = None
                def worker(directory, producers, pin):
                    nonlocal count, first
                    result = toy_worker(directory, producers, pin)
                    count += 1
                    if count == 1:
                        first = directory
                    if count == 12:
                        target = first/'input'/first.name/'f00000.png' if role == 'source' else first/'extractor'/('layers-'+first.name)/'layers.json'
                        target.write_bytes(b'late corruption')
                    return result
                with self.assertRaises(ValueError):
                    baseline.run(out, source_factory=toy_factory, worker=worker, spec_factory=tiny_specs)
                self.assertFalse((out/'report.json').exists())
                self.assertEqual(len(baseline._read(out/'partial.json')['completed']), 12)

    def test_actual_pinned_extractor_runs_only_private_pngs_and_preserves_empty_envelope_failure(self):
        with TemporaryDirectory() as tmp:
            case, producers, pin = prepare_worker(Path(tmp), shape=(64, 64))
            result = baseline._default_worker(case, producers, pin)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['failure']['type'], 'IndexError')
            self.assertIn('columns[0]', Path(result['log']['path']).read_text())
            self.assertIsNone(result['manifest'])
            self.assertFalse(result['truth_or_scorer_invoked'])
            self.assertFalse((producers/'test/out').exists())
            baseline.verify_files(result['claude_producer_bindings'])
            baseline._input_report(case, pin)


if __name__ == '__main__':
    unittest.main()
