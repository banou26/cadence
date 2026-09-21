"""Independent context-added exactness, standing gates and preservation controls."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval import test_bucket_pack_review as bucket_controls
from probes.review_bucket_pack import Bindings, array_digest, digest, recount
from probes.review_singleton_context_pack import inspect_case, verify_pack_exactness


class SingletonContextPackReviewTests(unittest.TestCase):
    def _fixture(self, root):
        path, old_path = bucket_controls.BucketPackReviewTests()._fixture(root)
        report, old = (json.loads(p.read_text()) for p in (path, old_path))
        for row, previous in zip(report['frames'], old['frames']):
            row['context_added_pixels'] = row.pop('bucket_added_pixels')
            row['context_added_bad'] = row.pop('bucket_added_bad')
            row['context_added_nonzero'] = 0
            row['context_added_max_error'] = 0. if row['context_added_pixels'] else None
            row['accepted_sha256'] = previous['current_sha256']
            row['accepted_support_sha256'] = previous['support_sha256']
        report['context_added_pixel_occurrences'] = report.pop('bucket_added_pixel_occurrences')
        report['context_added_nonzero_error'], report['context_added_max_error'] = 0, 0.
        report['context_exactness_failed'] = False
        report['worst'] = dict(maximum=0., output_index=0, screen_xy=[0, 0])
        report['regression_detected'], report['regression_reasons'] = False, []
        path.write_text(json.dumps(report))
        return path, old_path

    def _added_error(self, path, old_path, value):
        report, old = (json.loads(p.read_text()) for p in (path, old_path))
        row = report['frames'][1]
        target = path.parent/row['error_map']['path']
        with np.load(target, allow_pickle=False) as data:
            error, known = data['error'], data['known']
        error[0, 1] = value
        np.savez_compressed(target, error=error, known=known)
        row['error_map']['sha256'] = digest(target)
        with np.load(old_path.parent/old['frames'][1]['error_map']['path'], allow_pickle=False) as data:
            counts, _ = recount(error, known, data['error'], data['known'])
        row.update(context_added_bad=int(value > 4), context_added_nonzero=1,
            context_added_max_error=value, current_max=value, reference_comparison=counts, baseline_comparison=counts)
        for name in ('baseline_comparison', 'reference_comparison'):
            totals = Counter()
            for frame in report['frames']:
                totals.update(frame[name])
            report[name] = dict(totals)
        report.update(context_added_nonzero_error=1, context_added_max_error=value,
            context_exactness_failed=True,
            worst=dict(maximum=value, output_index=1, screen_xy=[1, 0]),
            regression_detected=value > 4,
            regression_reasons=[name+':newly_supported_bad' for name in ('baseline', 'reference')] if value > 4 else [])
        path.write_text(json.dumps(report))

    def test_exact_additions_have_separate_zero_error_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old = self._fixture(Path(temporary))
            result = inspect_case(path, old, Bindings())
            self.assertEqual(result['reference_counts']['support_gained'], 96)
            self.assertEqual(result['context_added_source_anchor_occurrences'], 0)
            self.assertEqual(result['context_added_intermediate_occurrences'], 96)
            self.assertTrue(result['added_support_exact'])
            self.assertFalse(result['strict_added_exactness_failed'])
            self.assertFalse(result['regression_detected'])
            self.assertFalse(result['source_clean_artwork_contract_proved'])

    def test_subthreshold_and_exact_four_errors_still_fail_added_exactness(self):
        for value in (.25, 4.):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temporary:
                path, old = self._fixture(Path(temporary))
                self._added_error(path, old, value)
                result = inspect_case(path, old, Bindings())
                self.assertFalse(result['regression_detected'])
                self.assertTrue(result['strict_added_exactness_failed'])
                self.assertEqual(result['added_nonzero_error'], 1)
                self.assertEqual(result['added_max_error'], value)

    def test_original_anchor_support_gain_is_not_intermediate_gain(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old_path = self._fixture(Path(temporary))
            report, old = (json.loads(p.read_text()) for p in (path, old_path))
            row = report['frames'][0]
            target = path.parent/row['error_map']['path']
            with np.load(target, allow_pickle=False) as data:
                error, known = data['error'], data['known']
            known[0, 1] = True
            np.savez_compressed(target, error=error, known=known)
            row['error_map']['sha256'] = digest(target)
            row['support_sha256'] = array_digest(known)
            with np.load(old_path.parent/old['frames'][0]['error_map']['path'], allow_pickle=False) as data:
                counts, _ = recount(error, known, data['error'], data['known'])
            row.update(context_added_pixels=1, context_added_max_error=0.,
                reference_comparison=counts, baseline_comparison=counts)
            for name in ('baseline_comparison', 'reference_comparison'):
                totals = Counter()
                for frame in report['frames']:
                    totals.update(frame[name])
                report[name] = dict(totals)
            report['context_added_pixel_occurrences'] = 97
            path.write_text(json.dumps(report))
            result = inspect_case(path, old_path, Bindings())
            self.assertEqual(result['context_added_source_anchor_occurrences'], 1)
            self.assertEqual(result['context_added_intermediate_occurrences'], 96)
            self.assertEqual(result['reference_counts']['support_gained'], 97)
            self.assertEqual(result['coincident_source_rgb_hashes_matched'], 25)

    def test_above_four_fails_both_gate_and_exactness(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old = self._fixture(Path(temporary))
            self._added_error(path, old, 4.25)
            result = inspect_case(path, old, Bindings())
            self.assertTrue(result['regression_detected'])
            self.assertTrue(result['strict_added_exactness_failed'])
            self.assertEqual(result['reference_counts']['newly_supported_bad'], 1)

    def test_refreshed_frame_nonzero_claim_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old = self._fixture(Path(temporary))
            self._added_error(path, old, .25)
            report = json.loads(path.read_text()); report['frames'][1]['context_added_nonzero'] = 0
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'context-added frame metrics'):
                inspect_case(path, old, Bindings())

    def test_native_exactness_flag_cannot_hide_a_subthreshold_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old = self._fixture(Path(temporary))
            self._added_error(path, old, .25)
            report = json.loads(path.read_text()); report['context_exactness_failed'] = False
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'native context-exactness status'):
                inspect_case(path, old, Bindings())

    def test_pack_case_and_complete_nonexact_list_match_recount(self):
        results = {'a-clean': {'strict_added_exactness_failed': True},
                   'a-grain': {'strict_added_exactness_failed': False}}
        summary = {'cases': {'a-clean': {'context_exactness_failed': True},
                             'a-grain': {'context_exactness_failed': False}},
                   'cases_with_nonexact_context_additions': ['a-clean']}
        self.assertEqual(verify_pack_exactness(summary, results), ['a-clean'])
        summary['cases']['a-clean']['context_exactness_failed'] = False
        with self.assertRaisesRegex(ValueError, 'pack case context-exactness status'):
            verify_pack_exactness(summary, results)
        summary['cases']['a-clean']['context_exactness_failed'] = True
        summary['cases_with_nonexact_context_additions'] = []
        with self.assertRaisesRegex(ValueError, 'pack context-exactness failures'):
            verify_pack_exactness(summary, results)

    def test_grain_support_addition_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old = self._fixture(Path(temporary))
            for location in (path, old):
                report = json.loads(location.read_text()); report['condition'] = 'grain'
                location.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'grain RGB/error/support'):
                inspect_case(path, old, Bindings())

    def test_refreshed_historical_state_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, old = self._fixture(Path(temporary))
            report = json.loads(path.read_text()); item = report['canonical_files']['a']
            target = path.parent/item['path']
            with np.load(target, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
            arrays['state'][0, 0] += 1
            np.savez_compressed(target, **arrays); item['sha256'] = digest(target)
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'canonical field changed'):
                inspect_case(path, old, Bindings())


if __name__ == '__main__':
    unittest.main()
