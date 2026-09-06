"""Independent observed geometry, identity conflict and no-gap-fill controls."""
from copy import deepcopy
import json
import unittest

import numpy as np

from cadence.material_identity_graph import IDENTITY_CONTRACT, build_material_identity_graph, registration_digest
from cadence.proposal_pool_replay import canonical_digest
from cadence.translation_track_consensus import (TranslationTrackConfig, build_translation_tracks,
                                                 compare_tracklets, fit_translation_cohort)


CONFIG = TranslationTrackConfig(minimum_anchor_witnesses=3, minimum_occupied_cells=2,
    cell_size=10., minimum_span=5., relative_displacement_tolerance=.3, fit_residual_tolerance=.3)
POINTS = np.array([[30., 30.], [50., 30.], [30., 50.], [50., 50.]])


def track(index, times, shift, origin=None):
    origin = POINTS[index % len(POINTS)] if origin is None else np.asarray(origin)
    return dict(tracklet_id=index, observations=[dict(observation=t, source_frame_index=t,
        feature_id=index, xy=(origin + shift(t)).tolist()) for t in times])


def bundle(groups, edges, length=5):
    pairs = []
    for source, target in edges:
        p, q, hypotheses, offset = [], [], [], 0
        for base, shift, model in groups:
            before, after = base + shift(source), base + shift(target)
            matrix = np.eye(3)
            matrix[:2, 2] = shift(target) - shift(source)
            rows = list(range(offset, offset + len(base)))
            hypotheses.append(dict(model=model, matrix=matrix.tolist(), validated=True,
                support_indices=rows, training_indices=rows[::2], validation_indices=rows[1::2],
                validation={'reason': 'independent supplied fixture'}, source_coverage={}, target_coverage={},
                median_residual=0., p90_residual=0.))
            p.extend(before.tolist())
            q.extend(after.tolist())
            offset += len(base)
        pairs.append(dict(source=source, target=target, selected=0, status='fixture', discovery=dict(
            source_points=p, target_points=q, match_distances=[0.] * len(p), hypotheses=hypotheses,
            unassigned_indices=[], status='fixture', diagnostics={'ransac_threshold': .1})))
    registration = dict(frame_indices=list(range(length)), pairs=pairs)
    provenance = dict(identity_contract=IDENTITY_CONTRACT, registration_canonical_sha256=registration_digest(registration),
        registration_file_sha256='a' * 64, extractor_sha256='b' * 64, source_manifest_sha256='c' * 64,
        audit_note='Independent test explicitly reuses fixed coordinate caches.')
    graph = build_material_identity_graph(registration, provenance=provenance)
    replays = []
    for index, pair in enumerate(pairs):
        d = pair['discovery']
        replays.append(dict(pair_index=index, status='exact_original_reproduction', replay=dict(
            original_discovery_exact=True, original_discovery_sha256=canonical_digest(d), expanded_discovery=deepcopy(d)),
            overlay=dict(original_matrices=[h['matrix'] for h in d['hypotheses']],
                families=[dict(representative=i, members=[i], status='heldout_supported_singleton',
                               representative_geometry_supported=True) for i in range(len(d['hypotheses']))])))
    return registration, graph, replays


class TranslationTrackConsensusTests(unittest.TestCase):
    def test_joint_positions_follow_acceleration_not_constant_velocity(self):
        shift = lambda t: np.array([float(t * t), 2. * (t % 2)])
        tracks = [track(i, [0, 1, 2, 3, 4], shift) for i in range(4)]
        result = fit_translation_cohort(tracks, list(range(5)), config=CONFIG)
        for row in result['frame_anchors']:
            self.assertEqual(row['status'], 'observed_translation_anchor')
            np.testing.assert_allclose(row['translation'], shift(row['observation']), atol=1e-8)
        self.assertEqual(result['unique_cached_observations'], 20)
        self.assertFalse(result['velocity_regularization'])

    def test_missing_times_remain_null_and_nonzero_start_gets_its_own_gauge(self):
        tracks = [track(i, [1, 3, 4], lambda t: np.array([3. * t, 0.])) for i in range(4)]
        result = fit_translation_cohort(tracks, [10, 11, 12, 13, 14], config=CONFIG)
        self.assertEqual(result['gauge_observation'], 1)
        self.assertEqual(result['gauge_source_frame_index'], 11)
        for t in (0, 2):
            self.assertIsNone(result['frame_anchors'][t]['translation'])
            self.assertEqual(result['frame_anchors'][t]['status'], 'unobserved_no_interpolation')
        np.testing.assert_allclose(result['frame_anchors'][4]['translation'], [9., 0.], atol=1e-8)

    def test_one_shared_time_cannot_join_sequential_unrelated_motion(self):
        a = track(0, [0, 1, 2], lambda t: np.array([t, 0.]))
        b = track(1, [2, 3, 4], lambda t: np.array([t, 0.]))
        result = compare_tracklets(a, b, config=CONFIG)
        self.assertFalse(result['compatible'])
        self.assertEqual(result['status'], 'insufficient_shared_observations')

    def test_later_turn_is_checked_not_just_first_two_observations(self):
        a = track(0, [0, 1, 2, 3], lambda t: np.array([t, 0.]))
        b = track(1, [0, 1, 2, 3], lambda t: np.array([t + (4 if t == 3 else 0), 0.]))
        result = compare_tracklets(a, b, config=CONFIG)
        self.assertFalse(result['compatible'])
        self.assertEqual(result['maximum_relative_displacement_change'], 4.)

    def test_stationary_grain_and_stationary_art_are_both_unlabeled_geometry(self):
        result = fit_translation_cohort([track(i, range(5), lambda t: np.zeros(2)) for i in range(4)], range(5), config=CONFIG)
        self.assertEqual(result['authored_material_status'], 'unknown')
        self.assertFalse(result['stationary_grain_rejected'])
        np.testing.assert_allclose(result['supported_translation_span_xy'], [0., 0.], atol=1e-8)

    def test_two_motions_do_not_follow_alternating_selected_winner(self):
        groups = [(POINTS, lambda t: np.array([3. * t, 0.]), 'translation'),
                  (POINTS + 120, lambda t: np.array([0., 0.]), 'identity')]
        registration, graph, replays = bundle(groups, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (0, 4)])
        before = deepcopy(registration)
        result = build_translation_tracks(registration, graph, replays, config=CONFIG)
        fitted = [c for c in result['cohorts'] if 'fit' in c]
        self.assertEqual(len(fitted), 2)
        spans = sorted(round(c['fit']['supported_translation_span_xy'][0], 6) for c in fitted)
        self.assertEqual(spans, [0., 12.])
        self.assertEqual(result['summary']['feature_tracklets'], 8)
        self.assertEqual(registration, before)
        json.dumps(result, allow_nan=False)

    def test_nontranslation_models_are_not_silently_approximated(self):
        registration, graph, replays = bundle([(POINTS, lambda t: np.array([t, 0.]), 'similarity')], [(0, 1), (1, 2)])
        result = build_translation_tracks(registration, graph, replays, config=CONFIG)
        self.assertEqual(result['summary']['feature_tracklets'], 0)
        self.assertTrue(all(c['status'] == 'nontranslation_not_approximated' for c in result['candidates']))

    def test_disconnected_redraws_do_not_get_shared_coordinate_gauge(self):
        registration, graph, replays = bundle([(POINTS, lambda t: np.array([t, 0.]), 'translation')],
                                              [(0, 1), (1, 2), (4, 5), (5, 6)], length=7)
        result = build_translation_tracks(registration, graph, replays, config=CONFIG)
        fitted = [c['fit'] for c in result['cohorts'] if 'fit' in c]
        self.assertEqual(len(fitted), 2)
        self.assertEqual(sorted(f['gauge_observation'] for f in fitted), [0, 4])
        self.assertTrue(all(f['frame_anchors'][3]['translation'] is None for f in fitted))

    def test_weak_frame_support_is_not_reported_as_an_anchor(self):
        tracks = [track(i, [0, 1, 2] if i < 2 else [0, 2], lambda t: np.array([2. * t, 0.])) for i in range(4)]
        result = fit_translation_cohort(tracks, [0, 1, 2], config=CONFIG)
        self.assertIsNone(result['frame_anchors'][1]['translation'])
        self.assertEqual(result['frame_anchors'][1]['status'], 'unsupported_observed_fit')

    def test_provenance_and_pair_coverage_must_match(self):
        registration, graph, replays = bundle([(POINTS, lambda t: np.array([t, 0.]), 'translation')], [(0, 1), (1, 2)])
        changed = deepcopy(registration)
        changed['frame_indices'][-1] += 10
        with self.assertRaises(ValueError):
            build_translation_tracks(changed, graph, replays, config=CONFIG)
        with self.assertRaises(ValueError):
            build_translation_tracks(registration, graph, replays[:1], config=CONFIG)
        with self.assertRaises(ValueError):
            TranslationTrackConfig(relative_displacement_tolerance=float('nan'))

    def test_direct_fit_refuses_disconnected_or_repeated_observations(self):
        tracks = [track(0, [0, 1], lambda t: np.zeros(2)), track(1, [3, 4], lambda t: np.zeros(2))]
        with self.assertRaises(ValueError):
            fit_translation_cohort(tracks, list(range(5)), config=CONFIG)
        repeated = [track(0, [0, 0, 1], lambda t: np.zeros(2))]
        with self.assertRaises(ValueError):
            fit_translation_cohort(repeated, list(range(5)), config=CONFIG)

    def test_expanded_replay_cannot_change_rows_under_original_cache_ids(self):
        registration, graph, replays = bundle([(POINTS, lambda t: np.array([t, 0.]), 'translation')], [(0, 1), (1, 2)])
        for field in ('source_points', 'target_points', 'match_distances'):
            changed = deepcopy(replays)
            data = changed[0]['replay']['expanded_discovery'][field]
            if field == 'match_distances':
                data[0] += .1
            else:
                data[0][0] += .1
            with self.assertRaisesRegex(ValueError, 'correspondence rows'):
                build_translation_tracks(registration, graph, changed, config=CONFIG)

    def test_noisy_multiframe_joint_solve_reaches_declared_stationarity(self):
        rng = np.random.default_rng(711)
        tracks = []
        for index in range(30):
            origin = np.array([80. + 12 * (index % 6), 100. + 12 * (index // 6)])
            t = track(index, range(20), lambda frame: np.array([.8 * frame**1.2, np.sin(frame / 4)]), origin)
            for row in t['observations']:
                row['xy'] = (np.asarray(row['xy']) + rng.normal(0, .03, 2)).tolist()
            tracks.append(t)
        fit = fit_translation_cohort(tracks, list(range(20)), config=CONFIG)
        self.assertTrue(all(axis['optimality'] < 1e-6 for axis in fit['solver']))
        self.assertTrue(all(row['translation'] is not None for row in fit['frame_anchors']))


if __name__ == '__main__':
    unittest.main()
