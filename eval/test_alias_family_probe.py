"""Post-freeze scoring must not promote every unresolved family member."""
import unittest

from probes.probe_alias_family_validation import score_overlay


class AliasFamilyProbeTests(unittest.TestCase):
    def test_only_tested_representative_receives_overlay_support(self):
        layers = ('background', 'target', 'occluder')
        def scores(label):
            return {name: dict(supported_candidate_present=name == label,
                center_labeled_witnesses=20 if name == label else 0,
                prediction_error_p90=0. if name == label else None) for name in layers}
        evaluation = dict(geometry_tolerance_native_pixels=3., minimum_center_labeled_witnesses=8,
            pairs=[dict(source=0, target=1, candidate_counts={name: {'validated': 0} for name in layers},
                hypotheses=[dict(hypothesis=0, layer_scores=scores('background')),
                            dict(hypothesis=1, layer_scores=scores('target'))])])
        overlay = dict(pairs=[dict(source=0, target=1, overlay=dict(complete_original_candidate_pool=True,
            families=[dict(members=[0, 1], representative=0, representative_geometry_supported=True,
                original_representative_validated=False, status='heldout_supported_unresolved_parameter_family')]))])
        result = score_overlay(overlay, evaluation)
        self.assertEqual(result['candidate_counts']['background']['overlay_supported_pairs'], 1)
        self.assertEqual(result['candidate_counts']['target']['overlay_supported_pairs'], 0)
        self.assertEqual(result['newly_supported_count'], 1)
        self.assertEqual(result['newly_supported_formerly_rejected_representatives'][0]['supported_center_layers'], ['background'])


if __name__ == '__main__':
    unittest.main()
