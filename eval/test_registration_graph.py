"""Independent geometric and image controls for multiframe registration evidence."""
import json
import unittest

import cv2
import numpy as np

from cadence.motion_discovery import GeometricHypothesis, MotionDiscovery
from cadence.registration_graph import (
    PairRegistration, RegistrationConfig, _select_pair, integrate_registration_graph,
    register_sequence,
)


def similarity(tx=0., ty=0., angle=0., scale=1.):
    a, b = scale * np.cos(angle), scale * np.sin(angle)
    return np.array([[a, -b, tx], [b, a, ty], [0., 0., 1.]])


def transform(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def measured_pair(source, target, matrix, score=1.):
    points = np.array([[40., 40.], [120., 45.], [210., 50.], [50., 125.],
                       [140., 140.], [230., 130.], [40., 210.], [145., 200.], [220., 215.]])
    indices = np.arange(len(points))
    coverage = dict(points=len(points), occupied_cells=9, hull_area=30000.,
                    hull_fraction=.45, span_xy=[190., 175.])
    hypothesis = GeometricHypothesis('similarity', matrix.copy(), True, indices, indices,
        indices, coverage.copy(), coverage.copy(), .05, .1, dict(reason='test_correspondences'))
    discovery = MotionDiscovery(points, transform(points, matrix), np.ones(len(points)),
                                hypotheses=[hypothesis], status='supported_motions')
    return PairRegistration(source, target, discovery, 0, 'selected_coherent_candidate', score)


def textured_image(seed=71, shape=(320, 448)):
    rng = np.random.default_rng(seed)
    image = cv2.GaussianBlur(rng.uniform(10, 240, shape).astype(np.float32), (5, 5), .7)
    for _ in range(150):
        point = (int(rng.integers(10, shape[1] - 10)), int(rng.integers(10, shape[0] - 10)))
        cv2.circle(image, point, int(rng.integers(2, 6)), float(rng.integers(10, 240)), -1)
    return image


class RegistrationIntegrationTests(unittest.TestCase):
    def test_similarity_direction_and_nonzero_reference(self):
        truth = [similarity(), similarity(12., -6., .03, 1.025),
                 similarity(-8., 15., -.02, .98), similarity(18., 10., .08, 1.05)]
        pairs = [measured_pair(i, j, truth[j] @ np.linalg.inv(truth[i]))
                 for i, j in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3))]
        graph = integrate_registration_graph([10, 12, 17, 30], pairs, reference_index=2)
        for index, matrix in enumerate(graph.source_to_reference):
            np.testing.assert_allclose(matrix, truth[2] @ np.linalg.inv(truth[index]), atol=1e-12)
        self.assertTrue(graph.reference_connected.all())
        self.assertTrue(graph.reference_consistent.all())
        self.assertEqual(len(graph.cycles), 2)
        self.assertTrue(all(cycle['p90_error'] < 1e-10 for cycle in graph.cycles))
        self.assertFalse(graph.reference_cycle_checked[2])
        self.assertTrue(graph.reference_cycle_checked[[0, 1, 3]].all())
        report = graph.to_dict()
        self.assertEqual(report['reference_source_frame_index'], 17)
        self.assertEqual(report['pairs'][0]['source_observation_index'], 0)
        self.assertEqual(report['pairs'][0]['target_observation_index'], 1)
        self.assertEqual(report['pairs'][0]['source_frame_index'], 10)
        self.assertEqual(report['pairs'][0]['target_frame_index'], 12)

    def test_longer_link_recovers_later_observation_not_missing_one(self):
        pairs = [measured_pair(0, 2, similarity(20., -4.)),
                 measured_pair(2, 3, similarity(10., -2.))]
        graph = integrate_registration_graph(range(4), pairs)
        self.assertEqual(graph.reference_connected.tolist(), [True, False, True, True])
        self.assertTrue(np.isnan(graph.source_to_reference[1]).all())
        np.testing.assert_allclose(graph.source_to_reference[3], similarity(-30., 6.))
        self.assertEqual(graph.summary()['unsupported_observations'], [1])
        self.assertFalse(graph.reference_cycle_checked.any())

    def test_cycle_conflict_marks_all_potentially_implicated_paths(self):
        pairs = [measured_pair(0, 1, similarity(10.), 3.),
                 measured_pair(1, 2, similarity(10.), 2.),
                 measured_pair(0, 2, similarity(32.), 1.),
                 measured_pair(2, 3, similarity(10.), 2.)]
        originals = [pair.matrix.copy() for pair in pairs]
        graph = integrate_registration_graph(range(4), pairs, cycle_tolerance=1.)
        self.assertEqual(graph.cycles[0]['status'], 'inconsistent_cycle')
        self.assertAlmostEqual(graph.cycles[0]['p90_error'], 12.)
        self.assertEqual(graph.reference_consistent.tolist(), [True, False, False, False])
        self.assertFalse(graph.reference_cycle_checked.any())
        for pair, original in zip(pairs, originals):
            np.testing.assert_array_equal(pair.matrix, original)

    def test_disconnected_component_gets_own_gauge_not_requested_reference(self):
        graph = integrate_registration_graph(range(5), [
            measured_pair(0, 1, similarity(4.)), measured_pair(3, 4, similarity(-8.))])
        self.assertEqual(graph.component_references.tolist(), [0, 2, 3])
        self.assertEqual(graph.observed.tolist(), [True, True, False, True, True])
        self.assertTrue(np.isnan(graph.source_to_reference[2:]).all())
        np.testing.assert_array_equal(graph.source_to_component_reference[2], np.eye(3))
        np.testing.assert_array_equal(graph.source_to_component_reference[4], similarity(8.))
        json.dumps(graph.to_dict(include_correspondences=True), allow_nan=False)

    def test_rejected_candidate_is_retained_but_not_integrated(self):
        pair = measured_pair(0, 1, similarity(20.))
        pair.status = 'ambiguous_dominant_motion'
        graph = integrate_registration_graph([0, 1], [pair])
        self.assertEqual(len(graph.pairs), 1)
        self.assertEqual(graph.summary()['attempted_links'], 1)
        self.assertEqual(graph.summary()['accepted_links'], 0)
        self.assertFalse(graph.observed.any())
        self.assertTrue(np.isnan(graph.source_to_reference[1]).all())
        self.assertEqual(graph.to_dict()['pairs'][0]['matrix'][0][2], 20.)

    def test_distributed_near_tie_is_ambiguous_not_background(self):
        first = measured_pair(0, 1, similarity(-8.))
        second = measured_pair(0, 1, similarity(7.))
        first.discovery.hypotheses.append(second.discovery.hypotheses[0])
        selected = _select_pair(0, 1, first.discovery, RegistrationConfig())
        self.assertEqual(selected.status, 'ambiguous_dominant_motion')
        self.assertFalse(selected.accepted)
        self.assertEqual(len(selected.candidate_scores), 2)

    def test_localized_cluster_cannot_claim_distributed_support(self):
        pair = measured_pair(0, 1, similarity(4.))
        for coverage in (pair.discovery.hypotheses[0].source_coverage,
                         pair.discovery.hypotheses[0].target_coverage):
            coverage['occupied_cells'] = 1
        selected = _select_pair(0, 1, pair.discovery, RegistrationConfig())
        self.assertEqual(selected.status, 'no_spatially_supported_candidate')
        self.assertFalse(selected.accepted)

    def test_invalid_graph_inputs_fail_explicitly(self):
        for frames in ([], [1, 1], [2, 1], [-1, 0], [0., 1.]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                integrate_registration_graph(frames, [])
        for matrix in (np.zeros((3, 3)), np.array([[1., .1, 0.], [0., 1., 0.], [0., 0., 1.]])):
            with self.assertRaises(ValueError):
                integrate_registration_graph([0, 1], [measured_pair(0, 1, matrix)])
        with self.assertRaises(ValueError):
            integrate_registration_graph([0, 1], [measured_pair(0, 1, np.eye(3))] * 2)
        with self.assertRaises(ValueError):
            integrate_registration_graph([0], [], reference_index=1)


class RegistrationImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = cv2.getNumThreads()
        cv2.setNumThreads(2)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.old_threads)

    def test_noisy_similarity_sequence_and_long_links(self):
        source = textured_image()
        rng = np.random.default_rng(51)
        truth = [similarity(3. * n, -1.5 * n, .008 * n, 1. + .006 * n) for n in range(5)]
        images = [np.clip(cv2.warpAffine(source, matrix[:2], source.shape[::-1])
                          + rng.normal(0, .8, source.shape), 0, 255).astype(np.float32)
                  for matrix in truth]
        originals = [image.copy() for image in images]
        graph = register_sequence(images, baselines=(1, 2, 4), frame_indices=[3, 7, 11, 15, 19],
                                  config=RegistrationConfig(max_features=1800))
        self.assertEqual(len(graph.pairs), 8)
        self.assertTrue(graph.reference_connected.all(), graph.summary())
        self.assertTrue(graph.reference_consistent.all(), graph.summary())
        self.assertGreater(len(graph.cycles), 0)
        points = np.array([[80., 80.], [330., 80.], [80., 230.], [330., 230.]])
        for index, matrix in enumerate(graph.source_to_reference):
            errors = np.linalg.norm(transform(points, matrix)
                                    - transform(points, np.linalg.inv(truth[index])), axis=1)
            self.assertLess(errors.max(), .5)
        for original, image in zip(originals, images):
            np.testing.assert_array_equal(image, original)
        json.dumps(graph.to_dict(), allow_nan=False)

    def test_long_link_crosses_redraw_without_freezing_missing_frame(self):
        first = textured_image()
        missing = textured_image(seed=105)
        third = cv2.warpAffine(first, similarity(15., 5.)[:2], first.shape[::-1])
        graph = register_sequence([first, missing, third], baselines=(1, 2),
                                  config=RegistrationConfig(max_features=1600))
        self.assertEqual(graph.reference_connected.tolist(), [True, False, True])
        self.assertTrue(np.isnan(graph.source_to_reference[1]).all())
        np.testing.assert_allclose(graph.source_to_reference[2][:2, 2], [-15., -5.], atol=.2)
        self.assertEqual(len(graph.pairs), 3)

    def test_support_masks_select_the_supplied_candidate_not_larger_motion(self):
        background, drawing = textured_image(101), textured_image(201)
        mask = np.zeros(background.shape, bool)
        mask[70:255, 65:230] = True
        first = background.copy()
        first[mask] = drawing[mask]
        second = cv2.warpAffine(background, similarity(-10., 2.)[:2], background.shape[::-1])
        moved = cv2.warpAffine(drawing, similarity(17., -8.)[:2], background.shape[::-1])
        target_mask = cv2.warpAffine(mask.astype(np.uint8), similarity(17., -8.)[:2],
                                    background.shape[::-1], flags=cv2.INTER_NEAREST).astype(bool)
        second[target_mask] = moved[target_mask]
        graph = register_sequence([first, second], support_masks=[mask, target_mask],
                                  config=RegistrationConfig(max_features=3000, min_inliers=12))
        self.assertTrue(graph.pairs[0].accepted, graph.to_dict())
        np.testing.assert_allclose(graph.pairs[0].matrix[:2, 2], [17., -8.], atol=.2)
        points = np.rint(graph.pairs[0].discovery.source_points).astype(int)
        self.assertTrue(mask[points[:, 1], points[:, 0]].all())
        self.assertTrue(graph.diagnostics['supplied_masks'])

    def test_empty_support_is_unobserved_even_when_images_match_exactly(self):
        image = textured_image()
        empty = np.zeros(image.shape, bool)
        graph = register_sequence([image, image], support_masks=[empty, empty])
        self.assertEqual(graph.feature_counts.tolist(), [0, 0])
        self.assertFalse(graph.observed.any())
        self.assertFalse(graph.pairs[0].accepted)
        self.assertIsNone(graph.pairs[0].matrix)

    def test_blank_images_are_not_stationary_measurements(self):
        blank = np.full((64, 64, 3), 80., np.float32)
        graph = register_sequence([blank, blank, blank])
        self.assertEqual(len(graph.pairs), 3)
        self.assertEqual(graph.summary()['unsupported_observations'], [0, 1, 2])
        self.assertEqual(graph.reference_connected.tolist(), [True, False, False])
        self.assertFalse(graph.reference_consistent.any())

    def test_repeatability_and_bgr_luma_contract(self):
        first = textured_image(shape=(240, 320)).astype(np.uint8)
        second = cv2.warpAffine(first, similarity(5., -3.)[:2], first.shape[::-1])
        images = [np.repeat(first[..., None], 3, axis=2), np.repeat(second[..., None], 3, axis=2)]
        config = RegistrationConfig(max_features=1200)
        a = register_sequence(images, config=config)
        b = register_sequence(images, config=config)
        c = register_sequence([first, second], config=config)
        self.assertEqual(a.to_dict(include_correspondences=True), b.to_dict(include_correspondences=True))
        np.testing.assert_allclose(a.source_to_reference, c.source_to_reference, atol=.05)

    def test_invalid_images_masks_and_options(self):
        image = np.zeros((64, 64), np.float32)
        for images in ([], [image, image[:32]], [np.full((64, 64), np.nan)],
                       [np.full((64, 64), 256.)], [image[..., None]]):
            with self.subTest(images=len(images)), self.assertRaises(ValueError):
                register_sequence(images)
        for masks in ([np.ones_like(image)], [], [np.ones((32, 32), bool)]):
            with self.assertRaises(ValueError):
                register_sequence([image], support_masks=masks)
        for offsets in ((), (0,), (1, 1), (1.5,)):
            with self.assertRaises(ValueError):
                register_sequence([image], baselines=offsets)
        for frames in ([1, 1], [2, 1], [-1, 1], [1., 2.], [np.nan, 1.]):
            with self.assertRaises(ValueError):
                register_sequence([image, image], frame_indices=frames)
        for kwargs in ({'max_features':12}, {'descriptor_ratio':1}, {'cycle_tolerance':0},
                       {'analysis_sigma':-1}, {'minimum_occupied_cells':1}, {'seed':-1}):
            with self.assertRaises(ValueError):
                RegistrationConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
