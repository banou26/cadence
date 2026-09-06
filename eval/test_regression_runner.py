import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes import run_regression as runner


class RegressionRunnerTests(unittest.TestCase):
    def test_six_distinct_scenes_twelve_cases_required(self):
        cases = runner.specs()
        self.assertEqual(len({row['scene_id'] for row in cases}), 6)
        runner.validate_pack([row['key'] for row in cases])
        for removed in cases:
            with self.assertRaises(ValueError):
                runner.validate_pack([row['key'] for row in cases if row is not removed])
        with self.assertRaises(ValueError):
            runner.validate_pack([cases[0]['key']]*12)
        self.assertTrue(all(row['role'] == 'regression' for row in cases))

    def test_upstream_key_changes_on_actual_fit_inputs(self):
        args = ({'0': 'original'}, (10, 12), (30, 40), {'kernel.py': 'old'})
        key = runner.upstream_identity(*args)
        self.assertEqual(key, runner.upstream_identity(*args))
        self.assertNotEqual(key, runner.upstream_identity({'0': 'changed'}, *args[1:]))
        self.assertNotEqual(key, runner.upstream_identity(*args[:3], {'kernel.py': 'new'}))
        self.assertNotEqual(key, runner.upstream_identity(args[0], (12, 10), *args[2:]))
        with patch.object(runner, 'PIPELINE_SETTINGS', {'different': True}):
            self.assertNotEqual(key, runner.upstream_identity(*args))

    def test_context_renderer_is_not_an_upstream_cache_dependency(self):
        self.assertNotIn('cadence/contextual_composite.py', runner.UPSTREAM_PRODUCERS)
        self.assertIn('cadence/endpoint_complexity_prior.py', runner.UPSTREAM_PRODUCERS)
        self.assertIn('cadence/null_domain_graph.py', runner.UPSTREAM_PRODUCERS)
        self.assertIn('probes/v15_null_stage.py', runner.UPSTREAM_PRODUCERS)

    def test_manifest_only_appears_after_complete_json(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'manifest.json'
            original_replace = runner.os.replace
            calls = []
            def inspect(source, target):
                self.assertFalse(path.exists())
                self.assertEqual(json.loads(Path(source).read_text()), {'payload': [1, 2, 3]})
                calls.append(target)
                original_replace(source, target)
            with patch.object(runner.os, 'replace', side_effect=inspect):
                runner.atomic_json(path, {'payload': [1, 2, 3]})
            self.assertEqual(calls, [path])
            self.assertEqual(list(Path(root).iterdir()), [path])

    def test_failed_manifest_does_not_publish_or_replace(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'manifest.json'
            runner.atomic_json(path, {'valid': True})
            with self.assertRaises(ValueError):
                runner.atomic_json(path, {'invalid': float('nan')})
            self.assertEqual(runner.read(path), {'valid': True})
            self.assertEqual(list(Path(root).iterdir()), [path])

    def test_clean_contract_requires_declaration_and_measured_zero(self):
        clean = next(row for row in runner.specs() if row['key'] == 'entry-clean')
        grain = next(row for row in runner.specs() if row['key'] == 'entry-grain')
        calibration = dict(reliable=True, status='measured_zero_centered_variance',
            pooled_sigma=0., bgr_covariance=np.zeros((3, 3)).tolist())
        self.assertTrue(runner.zero_noise_contract(clean, calibration))
        self.assertFalse(runner.zero_noise_contract(grain, calibration))
        for change in ({'reliable': False}, {'status': 'unknown'}, {'pooled_sigma': 1e-20},
                       {'bgr_covariance': np.eye(3).tolist()}, {'bgr_covariance': [0, 0, 0]}):
            self.assertFalse(runner.zero_noise_contract(clean, {**calibration, **change}))

    def test_cache_rejects_wrong_key_and_modified_artifact(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            arrays = runner.put_arrays(root, 'drawing', {'alpha': np.zeros((2, 2))})
            marker = root/'fit-frozen.json'
            runner.atomic_json(marker, dict(status='complete', fingerprint='fixed',
                files={'drawing': arrays}, imported_files={}))
            _, files = runner.checked_cache(marker, 'fixed')
            self.assertEqual(len(files), 2)
            with self.assertRaises(ValueError):
                runner.checked_cache(marker, 'wrong')
            (root/'drawing.npz').write_bytes(b'not the original drawing')
            with self.assertRaises(ValueError):
                runner.checked_cache(marker, 'fixed')


if __name__ == '__main__':
    unittest.main()
