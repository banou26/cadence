"""Independent scalar/context oracles; this does not validate RGBA recovery."""
from dataclasses import replace
import unittest

import numpy as np

from cadence.contextual_color_transfer import ContextEvidence, register_context_observations, transfer_context
from cadence.inverse_drawing import CompositeObservation


def scalar_candidate(backgrounds, images, visible, query, source_ids):
    """Exhaustive scalar segment projection, independent of the vectorized core."""
    best, chosen = float('inf'), None
    for first in range(len(source_ids)):
        if not visible[first]:
            continue
        residual = query - backgrounds[first]
        distance = float(residual @ residual)
        if distance < best:
            best, chosen = distance, (first, first, 1., backgrounds[first], images[first])
    for first in range(len(source_ids)):
        for second in range(first + 1, len(source_ids)):
            if not visible[first] or not visible[second]:
                continue
            segment = backgrounds[first] - backgrounds[second]
            length = float(segment @ segment)
            weight = min(1., max(0., float((query - backgrounds[second]) @ segment) / length)) if length > 0 else 0.
            background = backgrounds[second] + weight * segment
            residual = query - background
            distance = float(residual @ residual)
            if distance < best:
                image = images[second] + weight * (images[first] - images[second])
                best, chosen = distance, (first, second, weight, background, image)
    return best, chosen


class ContextualTransferOracleTests(unittest.TestCase):
    def test_scalar_search_matches_random_multicolor_masked_evidence(self):
        rng = np.random.default_rng(74021)
        backgrounds = rng.uniform(0, 255, (5, 3, 4, 3)).astype(np.float32)
        images = rng.uniform(0, 255, backgrounds.shape).astype(np.float32)
        visible = rng.random((5, 3, 4)) > .25
        visible[:, 0, 0] = False
        ids = (2, 7, 19, 31, 42)
        evidence = ContextEvidence('one-drawing', ids, images, backgrounds, visible)
        query = rng.uniform(0, 255, (3, 4, 3))
        alpha = rng.random((3, 4))
        output = transfer_context(evidence, query, alpha=alpha)
        for y in range(3):
            for x in range(4):
                distance, chosen = scalar_candidate(backgrounds[:, y, x].astype(float),
                    images[:, y, x].astype(float), visible[:, y, x], query[y, x], ids)
                if chosen is None:
                    self.assertFalse(output['available'][y, x])
                    self.assertTrue(np.isinf(output['alpha_only_bound'][y, x]))
                    continue
                first, second, weight, mixed_b, mixed_i = chosen
                self.assertEqual(int(output['first_source'][y, x]), ids[first])
                self.assertEqual(int(output['second_source'][y, x]), ids[second])
                self.assertAlmostEqual(float(output['first_weight'][y, x]), weight, places=12)
                self.assertAlmostEqual(float(output['background_distance'][y, x]), np.sqrt(distance), places=10)
                expected = np.clip(mixed_i + (1 - alpha[y, x]) * (query[y, x] - mixed_b), 0, 255)
                np.testing.assert_allclose(output['image'][y, x], expected, rtol=0, atol=2e-5)

    def test_noiseless_component_plus_roundoff_bound_covers_actual_returned_rgb(self):
        rng = np.random.default_rng(28419)
        backgrounds = rng.integers(20, 220, (4, 3, 5, 3)).astype(np.float32)
        foreground = rng.integers(10, 240, (3, 5, 3)).astype(np.float32)
        actual_alpha = rng.choice([0., .25, .5, .75, 1.], (3, 5))
        images = actual_alpha[None, ..., None] * foreground + (1 - actual_alpha[None, ..., None]) * backgrounds
        evidence = ContextEvidence('same-art', (0, 3, 8, 12), images, backgrounds, np.ones((4, 3, 5), bool))
        query = rng.uniform(0, 255, (3, 5, 3))
        estimated = rng.random((3, 5))
        output = transfer_context(evidence, query, alpha=estimated)
        true_rgb = actual_alpha[..., None] * foreground + (1 - actual_alpha[..., None]) * query
        error = np.abs(output['image'] - true_rgb).max(axis=2)
        self.assertTrue(np.all(error <= output['alpha_only_bound'] + output['output_roundoff_bound']))

    def test_exact_context_alpha_bound_does_not_silently_cover_output_quantization(self):
        backgrounds = np.array([0., 1.], np.float32)[:, None, None, None] * np.ones((2, 1, 1, 3), np.float32)
        evidence = ContextEvidence('transparent', (0, 1), backgrounds, backgrounds, np.ones((2, 1, 1), bool))
        query = np.full((1, 1, 3), .1, np.float64)
        output = transfer_context(evidence, query)
        actual_error = float(np.abs(output['image'] - query).max())
        self.assertGreater(actual_error, float(output['alpha_only_bound'].item()))
        self.assertLessEqual(actual_error, float((output['alpha_only_bound'] + output['output_roundoff_bound']).item()))

    def test_convex_noise_and_alpha_error_identity_before_clipping(self):
        foreground = np.array([60., 120., 180.])
        backgrounds = np.array([[30., 90., 130.], [170., 150., 80.], [80., 130., 160.]])
        noise = np.array([[1., -2., .5], [-1., 1., -.5], [2., 0., 1.]])
        true_alpha, estimate = .25, .8
        images = true_alpha * foreground + (1 - true_alpha) * backgrounds + noise
        evidence = ContextEvidence('same-art', (4, 9, 12), images[:, None, None],
            backgrounds[:, None, None], np.ones((3, 1, 1), bool))
        query = np.array([[[105., 180., 120.]]])
        output = transfer_context(evidence, query, alpha=np.array([[estimate]]))
        first = evidence.source_ids.index(int(output['first_source'].item()))
        second = evidence.source_ids.index(int(output['second_source'].item()))
        weight = float(output['first_weight'].item())
        mixed_b = weight * backgrounds[first] + (1 - weight) * backgrounds[second]
        mixed_noise = weight * noise[first] + (1 - weight) * noise[second]
        actual_rgb = true_alpha * foreground + (1 - true_alpha) * query[0, 0]
        expected = actual_rgb + (true_alpha - estimate) * (query[0, 0] - mixed_b) + mixed_noise
        np.testing.assert_allclose(output['image'][0, 0], expected, atol=2e-5, rtol=0)
        self.assertLessEqual(abs(mixed_noise).max(), max(abs(noise[first]).max(), abs(noise[second]).max()))

    def test_noise_is_not_included_in_alpha_only_bound(self):
        background = np.full((1, 1, 1, 3), 80., np.float32)
        evidence = ContextEvidence('transparent-noisy', (0,), background + 2., background, np.ones((1, 1, 1), bool))
        output = transfer_context(evidence, background[0])
        self.assertEqual(output['alpha_only_bound'].item(), 0)
        self.assertEqual(float(np.abs(output['image'] - background[0]).max()), 2.)

    def test_negative_or_out_of_range_source_identity_is_rejected(self):
        pixels = np.full((1, 1, 1, 3), 80., np.float32)
        for source_id in (-1, np.int64(-2), 2 ** 63, np.uint64(2 ** 64 - 1)):
            with self.subTest(source_id=source_id), self.assertRaises(ValueError):
                ContextEvidence('a', (source_id,), pixels, pixels, np.ones((1, 1, 1), bool))

    def test_large_valid_source_identity_does_not_overflow_or_become_unknown(self):
        pixels = np.full((1, 1, 1, 3), 80., np.float32)
        for source_id in (2 ** 31, 2 ** 63 - 1):
            evidence = ContextEvidence('a', (source_id,), pixels, pixels, np.ones((1, 1, 1), bool))
            output = transfer_context(evidence, pixels[0])
            self.assertTrue(output['available'].item())
            self.assertEqual(output['first_source'].item(), source_id)
            self.assertEqual(output['second_source'].item(), source_id)

    def test_registered_occluders_and_outside_viewport_are_not_observed_transparency(self):
        pixels = np.arange(18, dtype=np.float32).reshape(2, 3, 3) + 80
        matrix = np.eye(3)
        matrix[:2, 2] = [-1, 1]
        visible = np.ones((2, 3), bool)
        visible[1, 1] = False
        observation = CompositeObservation(7, 'a', 7 / 24., pixels, pixels + 5., matrix, visible)
        evidence = register_context_observations([observation], (3, 4))
        expected = np.zeros((3, 4), bool)
        expected[0, 1:4] = [True, False, True]
        np.testing.assert_array_equal(evidence.observed[0], expected)
        output = transfer_context(evidence, np.full((3, 4, 3), 100.))
        np.testing.assert_array_equal(output['available'], expected)
        poisoned = observation.image.copy()
        poisoned[~visible] = 255.
        changed = register_context_observations([replace(observation, image=poisoned)], (3, 4))
        np.testing.assert_array_equal(transfer_context(changed, np.full((3, 4, 3), 100.))['image'], output['image'])


if __name__ == '__main__':
    unittest.main()
