import unittest

import numpy as np

from probes.probe_v13_selected_evidence import evaluate


class SelectedEvidenceTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(291)
        b = np.full((12, 3), 120.)
        residuals = np.repeat(rng.normal(size=(40, 12, 1)), 3, axis=2)
        original = b + residuals[0]
        bundle = dict(source_ids=np.arange(12), groups=np.arange(40)%2, corrected=residuals,
            target_backgrounds=b, query_original_images=original, query_nuisance_predictions=np.zeros_like(b),
            query_corrected_images=original.copy())
        source = dict(source_ids=list(range(12)), group_counts=[20, 20], identity='b',
                      canonical_xy=[30, 42], original_conditional_marginal_energy=[3.]*12)
        return bundle, source

    def test_small_samples_remain_descriptive_not_promoted_to_metric_fit(self):
        bundle, source = self.fixture()
        report, arrays = evaluate(bundle, source, np.eye(3))
        self.assertEqual(report['full_path_metric']['status'], 'insufficient_complete_group_paths')
        self.assertIn('original_metric_alpha', arrays)
        self.assertIsNone(report['original_metric_null_profile']['opacity_decision'])
        self.assertFalse(report['original_metric_null_profile']['groups']['0']['at_least_256_paths'])

    def test_query_rgb_and_count_bindings_are_enforced(self):
        bundle, source = self.fixture()
        bundle['query_corrected_images'][0] += 1.
        with self.assertRaises(ValueError):
            evaluate(bundle, source, np.eye(3))
        bundle, source = self.fixture()
        source['group_counts'] = [21, 19]
        with self.assertRaises(ValueError):
            evaluate(bundle, source, np.eye(3))


if __name__ == '__main__':
    unittest.main()
