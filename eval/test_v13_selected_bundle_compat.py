"""No silent false defaults or source-metadata mutation in selected schema adapter."""
from copy import deepcopy
import unittest

from probes.v13_selected_bundle_compat import FIELD, REVIEWED_PRODUCERS, _normalized_report


def report():
    return dict(status='complete', producers=REVIEWED_PRODUCERS.copy(),
        selection_role='error-driven source RGB inspection, not independent success evaluation',
        observed_query_images_archived_separately=True,
        original_fixed_screen_operator_reapplied_at_translated_null_locations=True,
        alpha_truth_accessed=False, covered_residuals_used_as_noise=False,
        fixed_screen_covariance_used_as_path_covariance=False, source_fit_changed=False)


class SelectedBundleCompatibilityTests(unittest.TestCase):
    def test_only_reviewed_schema_gets_explicit_copied_justification(self):
        original = report()
        before = deepcopy(original)
        normalized = _normalized_report(original, '/original/report.json', 'a'*64)
        self.assertEqual(original, before)
        self.assertNotIn(FIELD, original)
        self.assertIs(normalized[FIELD], False)
        self.assertFalse(normalized['schema_compatibility']['default_for_unknown_schema'])
        self.assertFalse(normalized['schema_compatibility']['original_report_modified'])
        self.assertEqual(normalized['schema_compatibility']['original_report_sha256'], 'a'*64)
        normalized['producers'].clear()
        self.assertEqual(original, before)

    def test_unknown_producer_revision_and_missing_or_true_assertions_are_rejected(self):
        for mutation in ('revision', 'unknown', 'query_separate', 'noise', 'truth', 'already_present'):
            value = report()
            if mutation == 'revision': value['producers']['probes/probe_v13_selected_null_transport.py'] = 'b'*64
            elif mutation == 'unknown': value.pop('covered_residuals_used_as_noise')
            elif mutation == 'query_separate': value['observed_query_images_archived_separately'] = False
            elif mutation == 'noise': value['covered_residuals_used_as_noise'] = True
            elif mutation == 'truth': value['alpha_truth_accessed'] = True
            else: value[FIELD] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                _normalized_report(value, '/original/report.json', 'a'*64)


if __name__ == '__main__':
    unittest.main()
