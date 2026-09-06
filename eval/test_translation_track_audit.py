"""Independent graph-level adversaries for the observed translation prototype."""
from copy import deepcopy
import unittest

import numpy as np

from cadence.material_identity_graph import build_material_identity_graph, registration_digest
from cadence.proposal_pool_replay import canonical_digest
from cadence.translation_track_consensus import TranslationTrackConfig, build_translation_tracks
from eval.test_translation_track_consensus import CONFIG, POINTS, bundle


class TranslationTrackAuditTests(unittest.TestCase):
    def test_conflicted_identity_cycle_cannot_supply_a_motion_anchor(self):
        registration, graph, replays = bundle(
            [(POINTS, lambda t: np.array([2.*t, 0.]), 'translation')],
            [(0, 1), (1, 2), (0, 2)], length=3)
        discovery = registration['pairs'][2]['discovery']
        discovery['target_points'][0], discovery['target_points'][1] = (
            discovery['target_points'][1], discovery['target_points'][0])
        discovery['diagnostics']['ransac_threshold'] = 25.
        provenance = deepcopy(graph.to_dict()['provenance'])
        provenance['registration_canonical_sha256'] = registration_digest(registration)
        graph = build_material_identity_graph(registration, provenance=provenance)
        replays[2]['replay']['expanded_discovery'] = deepcopy(discovery)
        replays[2]['replay']['original_discovery_sha256'] = canonical_digest(discovery)
        result = build_translation_tracks(registration, graph, replays, config=CONFIG)
        conflicts = [track for track in result['tracklets']
                     if track['status'] == 'conflicting_cached_identities']
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(len(conflicts[0]['conflicting_observations']), 3)
        self.assertEqual(result['summary']['supported_anchor_count'], 0)
        self.assertTrue(all(conflicts[0]['tracklet_id'] not in cohort['tracklet_ids']
                            for cohort in result['cohorts']))

    def test_compatible_chain_does_not_merge_incompatible_endpoints(self):
        groups = [(POINTS[:1]+60*i, lambda t, i=i: np.array([(.2*i)*t, 0.]), 'translation')
                  for i in range(3)]
        registration, graph, replays = bundle(groups, [(0, 1), (1, 2)], length=3)
        # All three hypotheses retain all three features as weak pairwise
        # witnesses. The complete temporal records still distinguish endpoints.
        for index, pair in enumerate(registration['pairs']):
            pair['discovery']['diagnostics']['ransac_threshold'] = 1.
            replays[index]['replay']['expanded_discovery'] = deepcopy(pair['discovery'])
            replays[index]['replay']['original_discovery_sha256'] = canonical_digest(pair['discovery'])
        provenance = deepcopy(graph.to_dict()['provenance'])
        provenance['registration_canonical_sha256'] = registration_digest(registration)
        graph = build_material_identity_graph(registration, provenance=provenance)
        settings = TranslationTrackConfig(relative_displacement_tolerance=.5)
        result = build_translation_tracks(registration, graph, replays, config=settings)
        self.assertEqual(sorted(len(c['tracklet_ids']) for c in result['cohorts']), [1, 2])
        relation = next(r for r in result['relations']
                        if (r['first_tracklet'], r['second_tracklet']) == (0, 2))
        self.assertFalse(relation['compatible'])
        self.assertGreater(relation['maximum_relative_displacement_change'], .5)


if __name__ == '__main__':
    unittest.main()
