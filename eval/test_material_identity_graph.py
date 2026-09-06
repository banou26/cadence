"""Independent identity switches, witness handoffs and alias negative controls."""
from copy import deepcopy
import json
import unittest

import numpy as np

from cadence.material_identity_graph import (IDENTITY_CONTRACT, MaterialIdentityConfig,
    audit_identity_cycles, build_material_identity_graph, registration_digest, trace_witnesses)


SQUARE = np.array([[0., 0.], [0., 2.], [2., 0.], [2., 2.]])
CONFIG = MaterialIdentityConfig(minimum_shared_features=2, minimum_occupied_cells=2,
                               cell_size=1., minimum_span=.5)


def _hypothesis(rows, matrix=None, validated=True):
    rows = list(rows)
    return dict(model='similarity', matrix=(np.eye(3) if matrix is None else matrix).tolist(),
        validated=validated, support_indices=rows, training_indices=rows[::2],
        validation_indices=rows[1::2], validation={'reason': 'fixed independent fixture flag'},
        source_coverage={'fixture': True}, target_coverage={'fixture': True},
        median_residual=0., p90_residual=0.)


def _pair(source, target, p, q, *, hypotheses=None, selected=0):
    hypotheses = [_hypothesis(range(len(p)))] if hypotheses is None else hypotheses
    return dict(source=source, target=target, selected=selected, accepted=True,
        status='selected_coherent_candidate', score=1., matrix=hypotheses[selected]['matrix'],
        discovery=dict(source_points=np.asarray(p).tolist(), target_points=np.asarray(q).tolist(),
            match_distances=[.1] * len(p), hypotheses=hypotheses, unassigned_indices=[],
            status='fixture', diagnostics={'features_cached_per_observation': True}))


def _registration(pairs, observations=3, cycles=None):
    return dict(frame_indices=[10 + 2 * i for i in range(observations)], pairs=pairs,
                cycles=[] if cycles is None else cycles)


def _provenance(registration):
    return dict(identity_contract=IDENTITY_CONTRACT,
        registration_canonical_sha256=registration_digest(registration),
        registration_file_sha256='1' * 64, extractor_sha256='2' * 64,
        source_manifest_sha256='3' * 64,
        audit_note='Independent fixture explicitly reuses one unique coordinate cache per observation.')


def _build(registration, **kwargs):
    return build_material_identity_graph(registration, provenance=_provenance(registration), config=CONFIG, **kwargs)


def _moving_pair(source, target, selected):
    characters = SQUARE + [50, 50]
    before, after = SQUARE + [source * 3, 0], SQUARE + [target * 3, 0]
    matrix = np.eye(3)
    matrix[0, 2] = 3 * (target - source)
    return _pair(source, target, np.vstack((characters, before)), np.vstack((characters, after)),
        hypotheses=[_hypothesis(range(4)), _hypothesis(range(4, 8), matrix)], selected=selected)


class MaterialIdentityGraphTests(unittest.TestCase):
    def test_alternating_dominant_scores_do_not_join_character_and_background(self):
        pairs = [_moving_pair(0, 1, 0), _moving_pair(1, 2, 1), _moving_pair(0, 2, 1)]
        registration = _registration(pairs, cycles=[dict(edge_index=2, path_edge_indices=[0, 1],
                                                        status='inconsistent_cycle', p90_error=3.)])
        graph = _build(registration)
        report = graph.to_dict()
        self.assertEqual(len(report['nodes']), 6)
        selected_nodes = [n['node_id'] for n in report['nodes'] if n['originally_selected']]
        joins = [j for j in report['joins'] if j['observation_index'] == 1 and
                 set(j['nodes']) == set(selected_nodes[:2])]
        self.assertEqual(joins[0]['shared_features'], 0)
        original = audit_identity_cycles(graph)[0]
        self.assertEqual(original['zero_identity_joins'], 2)
        self.assertEqual(original['carried_cycle_witnesses'], 0)
        painting = trace_witnesses(graph, [(0, 1, 0), (1, 1, 1)])
        self.assertEqual(painting['surviving_witnesses'], 4)
        self.assertFalse(painting['establishes_layer_identity'])

    def test_identical_matrices_on_disjoint_features_have_no_identity_join(self):
        graph = _build(_registration([_pair(0, 1, SQUARE, SQUARE),
                                      _pair(1, 2, SQUARE + 20, SQUARE + 20)]))
        join = graph.to_dict()['joins'][0]
        self.assertEqual(join['status'], 'no_shared_identity')
        self.assertFalse(join['transform_similarity_used_for_identity'])
        self.assertEqual(trace_witnesses(graph, [(0, 0, 0), (1, 0, 1)])['surviving_witnesses'], 0)

    def test_pairwise_overlap_does_not_replenish_disjoint_witnesses_inside_broad_node(self):
        a, b = SQUARE, SQUARE + [20, 20]
        graph = _build(_registration([_pair(0, 1, a, a), _pair(1, 2, np.vstack((a, b)), np.vstack((a, b))),
                                      _pair(2, 3, b, b)], observations=4))
        joins = graph.to_dict()['joins']
        self.assertTrue(all(j['status'] == 'supported_identity_join' for j in joins))
        self.assertEqual([j['shared_features'] for j in joins], [4, 4])
        trace = trace_witnesses(graph, [(0, 0, 0), (1, 0, 1), (2, 0, 2)])
        self.assertEqual([s['surviving_witnesses'] for s in trace['steps']], [4, 4, 0])
        self.assertEqual(trace['status'], 'no_carried_identity')
        self.assertFalse(trace['witnesses_replenished'])

    def test_passing_geometric_cycle_can_have_zero_identity_joins(self):
        a, b = SQUARE, SQUARE + 20
        pairs = [_pair(0, 1, a, a), _pair(1, 2, b, b), _pair(0, 2, a, a)]
        graph = _build(_registration(pairs, cycles=[dict(edge_index=2, path_edge_indices=[0, 1],
            status='consistent_cycle', p90_error=0.)]))
        cycle = audit_identity_cycles(graph)[0]
        self.assertEqual(cycle['original_geometry_p90'], 0.)
        self.assertGreater(cycle['zero_identity_joins'], 0)
        self.assertFalse(cycle['geometric_cycle_used_for_identity_selection'])

    def test_reverse_traversal_uses_inverse_correspondence_mapping(self):
        graph = _build(_registration([_pair(0, 1, SQUARE, SQUARE + [5, 0]),
            _pair(1, 2, SQUARE + [5, 0], SQUARE + [10, 3])]))
        forward = trace_witnesses(graph, [(0, 0, 0), (1, 0, 1)])
        reverse = trace_witnesses(graph, [(1, 0, 2), (0, 0, 1)])
        self.assertEqual(forward['surviving_witnesses'], 4)
        self.assertEqual(reverse['surviving_witnesses'], 4)
        for a, b in zip(forward['witnesses'], reverse['witnesses']):
            self.assertEqual(a['history'], list(reversed(b['history'])))

    def test_rotation_permuted_cache_ids_roundtrip_without_row_index_assumption(self):
        rotation = np.array([[0., -1.], [1., 0.]])
        middle = SQUARE @ rotation.T + 10
        last = middle @ rotation.T + 20
        graph = _build(_registration([_pair(0, 1, SQUARE, middle), _pair(1, 2, middle, last)]))
        forward = trace_witnesses(graph, [(0, 0, 0), (1, 0, 1)])
        self.assertTrue(any(w['history'][0][1] != w['history'][-1][1] for w in forward['witnesses']))
        roundtrip = trace_witnesses(graph, [(0, 0, 0), (1, 0, 1), (1, 0, 2), (0, 0, 1)])
        self.assertEqual(roundtrip['surviving_witnesses'], 4)
        self.assertTrue(all(w['history'][0] == w['history'][-1] for w in roundtrip['witnesses']))

    def test_numpy_integer_path_and_witness_ids_serialize_normally(self):
        graph = _build(_registration([_pair(0, 1, SQUARE, SQUARE)], observations=2))
        trace = trace_witnesses(graph, [(np.int64(0), np.int64(0), np.int64(0))],
                                starting_feature_ids=np.array([0, 1], dtype=np.int64))
        json.dumps(trace, allow_nan=False)
        self.assertEqual(trace['surviving_witnesses'], 2)

    def test_alias_relation_retains_both_original_validation_states(self):
        first = _pair(0, 1, SQUARE, SQUARE, hypotheses=[_hypothesis(range(4)),
                      _hypothesis(range(4), validated=False)])
        graph = _build(_registration([first, _pair(1, 2, SQUARE, SQUARE)]))
        report = graph.to_dict()
        self.assertEqual(len(report['aliases']), 1)
        self.assertEqual(report['aliases'][0]['validated_flags'], [True, False])
        self.assertFalse(report['aliases'][0]['merged'])
        self.assertEqual(report['nodes'][1]['original_hypothesis']['validation'],
                         first['discovery']['hypotheses'][1]['validation'])
        self.assertTrue(any(j['status'] == 'identity_join_with_unvalidated_candidate' for j in report['joins']))
        trace = trace_witnesses(graph, [(0, 1, 0), (1, 0, 1)])
        self.assertEqual(trace['surviving_witnesses'], 4)
        self.assertFalse(trace['all_candidates_validated'])

    def test_equal_transforms_do_not_create_alias_without_shared_correspondences(self):
        points = np.vstack((SQUARE, SQUARE + 20))
        graph = _build(_registration([_pair(0, 1, points, points,
            hypotheses=[_hypothesis(range(4)), _hypothesis(range(4, 8))])], observations=2))
        self.assertFalse(graph.to_dict()['aliases'])

    def test_long_baseline_bridges_only_when_correspondences_actually_exist(self):
        a, b = SQUARE, SQUARE + 20
        graph = _build(_registration([_pair(0, 1, a, a), _pair(1, 2, b, b), _pair(0, 2, a, a)]))
        self.assertEqual(trace_witnesses(graph, [(0, 0, 0), (1, 0, 1)])['surviving_witnesses'], 0)
        self.assertEqual(trace_witnesses(graph, [(2, 0, 0)])['surviving_witnesses'], 4)
        self.assertFalse(graph.summary()['trajectories_produced'])

    def test_revisit_with_another_identity_is_reported_not_merged(self):
        graph = _build(_registration([_pair(0, 1, SQUARE, SQUARE + 10),
            _pair(1, 2, SQUARE + 10, SQUARE + 20),
            _pair(2, 0, SQUARE + 20, SQUARE + .1)]))
        conflicts = graph.to_dict()['conflicts']
        self.assertTrue(any(c['type'] == 'contradictory_descriptor_tracklet' for c in conflicts))
        trace = trace_witnesses(graph, [(0, 0, 0), (1, 0, 1), (2, 0, 2)])
        self.assertEqual(trace['surviving_witnesses'], 0)
        self.assertEqual(trace['status'], 'identity_conflict')
        self.assertTrue(all(c['reason'] == 'contradictory_identity_on_observation_revisit' for c in trace['conflicts']))

    def test_nonbijective_rows_do_not_choose_an_arbitrary_target(self):
        p = np.vstack((SQUARE, SQUARE[0]))
        q = np.vstack((SQUARE, SQUARE[0] + .1))
        graph = _build(_registration([_pair(0, 1, p, q)], observations=2))
        self.assertTrue(any(c['type'] == 'non_bijective_hypothesis_correspondences'
                            for c in graph.to_dict()['conflicts']))
        trace = trace_witnesses(graph, [(0, 0, 0)])
        self.assertEqual(trace['surviving_witnesses'], 3)
        self.assertEqual(trace['conflicts'][0]['reason'], 'non_bijective_correspondence')
        self.assertEqual(len(trace['conflicts'][0]['candidate_target_feature_ids']), 2)

    def test_near_coordinates_are_not_rounded_or_proximity_joined(self):
        graph = _build(_registration([_pair(0, 1, SQUARE, SQUARE),
            _pair(1, 2, SQUARE + 1e-8, SQUARE)]))
        self.assertEqual(graph.to_dict()['joins'][0]['shared_features'], 0)
        self.assertEqual(len(graph.to_dict()['endpoint_feature_coordinates'][1]), 8)

    def test_all_failed_and_empty_observations_remain_in_denominators(self):
        pair = _pair(0, 1, SQUARE, SQUARE, hypotheses=[_hypothesis(range(4), validated=False)])
        pair['status'], pair['accepted'] = 'no_spatially_supported_candidate', False
        graph = _build(_registration([pair], observations=3))
        self.assertEqual(graph.summary()['observations'], 3)
        self.assertEqual(graph.summary()['validated_hypothesis_nodes'], 0)
        self.assertEqual(graph.summary()['observations_without_matched_features'], [2])
        self.assertEqual(graph.to_dict()['pairs'][0]['original_selection']['status'], pair['status'])
        empty = _build(_registration([], observations=3))
        self.assertEqual(empty.summary()['observations_without_hypothesis_support'], [0, 1, 2])

    def test_input_and_serialized_reports_are_independent_and_indices_explicit(self):
        registration = _registration([_pair(0, 1, SQUARE, SQUARE)], observations=2)
        before = json.dumps(registration, sort_keys=True)
        graph = _build(registration)
        report = graph.to_dict()
        self.assertEqual(report['nodes'][0]['source'], 0)
        self.assertEqual(report['nodes'][0]['source_frame_index'], 10)
        report['nodes'][0]['source_feature_ids'].clear()
        report['endpoint_feature_coordinates'][0].clear()
        self.assertEqual(len(graph.to_dict()['nodes'][0]['source_feature_ids']), 4)
        self.assertEqual(len(graph.to_dict()['endpoint_feature_coordinates'][0]), 4)
        self.assertEqual(before, json.dumps(registration, sort_keys=True))
        json.dumps(graph.to_dict(), allow_nan=False)

    def test_unattested_or_changed_coordinates_are_rejected(self):
        registration = _registration([_pair(0, 1, SQUARE, SQUARE)], observations=2)
        provenance = _provenance(registration)
        for invalid in ({}, dict(provenance, identity_contract='nearby points'),
                        dict(provenance, extractor_sha256='unchecked')):
            with self.assertRaises(ValueError):
                build_material_identity_graph(registration, provenance=invalid)
        changed = deepcopy(registration)
        changed['pairs'][0]['discovery']['source_points'][0][0] += .01
        with self.assertRaises(ValueError):
            build_material_identity_graph(changed, provenance=provenance)

    def test_invalid_configuration_evidence_and_paths_are_rejected(self):
        for kwargs in ({'minimum_shared_features': True}, {'minimum_occupied_cells': 0},
                       {'minimum_span': np.nan}, {'alias_overlap_smaller': 2}, {'cell_size': 0}):
            with self.assertRaises(ValueError):
                MaterialIdentityConfig(**kwargs)
        registration = _registration([_pair(0, 1, SQUARE, SQUARE), _pair(1, 2, SQUARE, SQUARE)])
        graph = _build(registration)
        for path in ([], [(4, 0, 0)], [(0, 0, 2)], [(0, 0, 0), (1, 0, 2)], [(True, 0, 1)]):
            with self.assertRaises(ValueError):
                trace_witnesses(graph, path)
        for witnesses in ([100], [True], [0, 0]):
            with self.assertRaises(ValueError):
                trace_witnesses(graph, [(0, 0, 0)], starting_feature_ids=witnesses)
        invalid = deepcopy(registration)
        invalid['pairs'][0]['discovery']['hypotheses'][0]['support_indices'] = [100]
        with self.assertRaises(ValueError):
            _build(invalid)


if __name__ == '__main__':
    unittest.main()
