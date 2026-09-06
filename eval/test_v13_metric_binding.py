import json
from pathlib import Path
import tempfile
import unittest

from probes.probe_v13_trajectory_metric import _hash, _write, verified_bundle


def fixture(directory):
    sources = {'0': 'a'*64, '1': 'b'*64}
    sample = directory/'paths.bin'
    sample.write_bytes(b'exact frozen paths')
    files = {'p': {'path': sample.name, 'sha256': _hash(sample)}}
    design = dict(original_source_hashes=sources, producers={}, imported_files={})
    _write(directory/'design-frozen.json', design)
    sequences = dict(design_sha256=_hash(directory/'design-frozen.json'), files=files, source_hashes=sources)
    _write(directory/'sequences-frozen.json', sequences)
    report = dict(status='complete', source_hashes=sources, producers={}, imported_files={}, files=files,
        design_file='design-frozen.json', design_sha256=_hash(directory/'design-frozen.json'),
        sequences_file='sequences-frozen.json', sequences_sha256=_hash(directory/'sequences-frozen.json'),
        covered_residuals_used_as_noise=False, source_fit_changed=False,
        fixed_screen_covariance_used_as_path_covariance=False,
        observed_query_residuals_used_for_null_covariance=False)
    _write(directory/'report.json', report)
    return report


class MetricBindingTests(unittest.TestCase):
    def test_complete_minimal_manifest_binds_every_array(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            expected = fixture(path)
            report, bound = verified_bundle(path)
            self.assertEqual(report, expected)
            self.assertIn(str(path/'paths.bin'), bound)
            self.assertIn(str(path/'report.json'), bound)

    def test_changed_frozen_sequence_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            fixture(path)
            (path/'paths.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verified_bundle(path)

    def test_inconsistent_source_binding_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            report = fixture(path)
            report['source_hashes']['1'] = 'c'*64
            _write(path/'report.json', report)
            with self.assertRaises(ValueError):
                verified_bundle(path)

    def test_contaminated_controls_or_unrecognized_schema_rejected(self):
        for missing in (False, True):
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary)
                report = fixture(path)
                if missing:
                    del report['observed_query_residuals_used_for_null_covariance']
                else:
                    report['observed_query_residuals_used_for_null_covariance'] = True
                _write(path/'report.json', report)
                with self.assertRaises((ValueError, KeyError)):
                    verified_bundle(path)

    def test_frozen_design_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            fixture(path)
            design = json.loads((path/'design-frozen.json').read_text())
            design['changed'] = True
            _write(path/'design-frozen.json', design)
            with self.assertRaises(ValueError):
                verified_bundle(path)


if __name__ == '__main__':
    unittest.main()
