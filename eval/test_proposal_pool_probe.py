"""Independent post-freeze grader control: regenerated flags remain unknown."""
from types import SimpleNamespace
import unittest

import numpy as np

from probes.probe_proposal_pool_replay import grade_expanded_pairs


class ProposalPoolProbeTests(unittest.TestCase):
    def test_new_representative_is_scored_without_inventing_historical_validation(self):
        p = np.column_stack((30. + np.arange(8) * 10, np.full(8, 30.)))
        q = p + [-7., 0.]
        matrix = np.eye(3)
        matrix[0, 2] = -7.
        missing = np.eye(3)
        missing[0, 2] = -6.
        discovery = dict(source_points=p.tolist(), target_points=q.tolist(),
            hypotheses=[dict(matrix=matrix.tolist(), validated=False)])
        registration = dict(frame_indices=[0, 1],
            diagnostics=dict(analysis_shape=[1080, 1920], config={'ransac_threshold': 1.5}),
            pairs=[dict(source=0, target=1, discovery=discovery)])
        expanded = dict(discovery, hypotheses=discovery['hypotheses'] + [dict(matrix=missing.tolist(), validated=None)])
        result = dict(status='exact_original_reproduction', pair_index=0,
            replay={'expanded_discovery': expanded},
            overlay={'families': [dict(representative=1, representative_geometry_supported=True)]})
        placement = np.eye(3)
        placement[0, 2] = -1000
        truth = SimpleNamespace(alpha={'a': np.zeros((12, 12))},
            layers_at=lambda _: SimpleNamespace(occluder_alpha=np.zeros((1080, 1920), np.uint8)))
        case = SimpleNamespace(screen_shape=(1080, 1920), local_shape=(12, 12), truth=truth,
            source_local_to_screen=lambda _: placement, drawing_id_at_source=lambda _: 'a')
        scores = {}
        for name in ('background', 'target', 'occluder'):
            background = name == 'background'
            scores[name] = dict(center_labeled_witnesses=8 if background else 0,
                prediction_error_p90=0. if background else None,
                matched_witness_error_p90=0. if background else None,
                supported_candidate_present=background,
                expected_source_to_target_native=(matrix if background else np.eye(3)).tolist())
        old = dict(geometry_tolerance_native_pixels=3., minimum_center_labeled_witnesses=8,
            pairs=[dict(source=0, target=1, hypotheses=[dict(layer_scores=scores)])])
        grade = grade_expanded_pairs(case, registration, [result], old)
        self.assertEqual(grade['retained_truth_diagnostics_exact_checks'], 1)
        self.assertEqual(grade['candidate_counts']['background']['original_validated_pairs'], 0)
        self.assertEqual(grade['candidate_counts']['background']['replay_overlay_supported_pairs'], 1)
        row = grade['newly_supported_representatives'][0]
        self.assertIsNone(row['historical_validated'])
        self.assertFalse(row['historical_exported'])
        self.assertEqual(row['supported_center_layers'], ['background'])


if __name__ == '__main__':
    unittest.main()
