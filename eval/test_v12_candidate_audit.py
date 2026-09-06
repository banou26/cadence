"""Independent audit bookkeeping controls; no candidate fitting or oracle tuning."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import audit_v12_candidate as audit


class CandidateAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_requires_both_cases_frozen_before_verification_or_output(self):
        run, baseline, out = self.root/'run', self.root/'baseline', self.root/'out'
        run.mkdir()
        baseline.mkdir()
        (run/'all-fits-frozen.json').write_text(json.dumps(dict(
            cases=dict(clean={}), all_candidates_fixed_before_any_oracle_scoring=True)))
        with patch.object(audit, 'verify_run', side_effect=AssertionError('verification called')), \
             patch.object(audit, 'fixture', side_effect=AssertionError('oracle called')):
            with self.assertRaisesRegex(ValueError, 'both clean and grain'):
                audit.pixels(SimpleNamespace(run=run, baseline=baseline, out=out))
        self.assertFalse(out.exists())

    def test_rejects_source_identity_mismatch_before_oracle(self):
        for name in ('run', 'baseline'):
            path = self.root/name
            path.mkdir()
            (path/'all-fits-frozen.json').write_text(json.dumps(dict(
                cases=dict(clean={}, grain={}), all_candidates_fixed_before_any_oracle_scoring=True)))
        def verify(path, kind, checked):
            return {}, {name: dict(source_hashes={'0': path.name}) for name in ('clean', 'grain')}
        with patch.object(audit, 'verify_run', side_effect=verify):
            with self.assertRaisesRegex(ValueError, 'fingerprints differ'):
                audit.verify_pair(self.root/'run', self.root/'baseline')

    def test_canonical_risks_exclude_unknown_and_keep_real_partial_edges(self):
        expected = np.array([[1., 1., .5, .5, 1.]], np.float32)
        baseline = dict(alpha=expected.copy())
        current = dict(alpha=np.array([[0., 1., 0., 1., 0.]], np.float32),
                       supported=np.array([[True, True, True, True, False]]))
        marked = np.array([[False, True, False, True, False]])
        result = audit.canonical_risks(current, baseline, expected, marked)
        self.assertEqual(result['newly_erased_opaque'], 1)
        self.assertEqual(result['true_opaque_erased'], 1)
        self.assertEqual(result['new_fractional_to_transparent'], 1)
        self.assertEqual(result['new_fractional_to_opaque'], 1)
        self.assertEqual(result['marked_thin_supported'], 2)
        self.assertEqual(result['marked_thin_erased'], 0)
        self.assertEqual(result['marked_thin_new_fractional_endpoint'], 1)

    def test_material_rows_preserve_state_three_and_separate_held_residual(self):
        shape = (1, 4)
        image = np.zeros((*shape, 3), np.float32)
        query = image.copy()
        query[0, :3] = 5
        source_fit = image.copy()
        source_fit[0, 3] = -5
        truth_alpha = np.array([[0., 1., .5, 1.]], np.float32)
        current = dict(alpha=np.array([[1., .2, 1., 1.]], np.float32))
        baseline = dict(alpha=truth_alpha.copy())
        rows = audit.error_rows(1, 0, 'a', np.ones(shape, bool), np.ones(shape, bool),
            dict(current=np.full(shape, 5., np.float32), baseline=np.zeros(shape)),
            query, source_fit, image, image, image, np.array([0, 0]), np.array([0, 0]),
            current, baseline, truth_alpha, np.zeros(shape, bool), np.array([[1, 3, 3, 3]], np.int8))
        self.assertEqual([row['query_material'] for row in rows], ['transparent', 'opaque', 'fractional', 'opaque'])
        self.assertEqual([row['query_state'] for row in rows], [1, 3, 3, 3])
        self.assertEqual(rows[-1]['mechanism'], 'held_residual_only')
        self.assertEqual(rows[-1]['query_fit_error_bgr'], [0., 0., 0.])
        self.assertEqual(rows[-1]['held_model_error_bgr'], [5., 5., 5.])
        self.assertTrue(all(row['newly_bad_vs_baseline'] for row in rows))
        json.dumps(rows, allow_nan=False)

    def test_pixels_never_overwrites_existing_audit(self):
        with patch.object(audit, 'verify_pair', side_effect=AssertionError('fit read')):
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                audit.pixels(SimpleNamespace(out=self.root))


if __name__ == '__main__':
    unittest.main()
