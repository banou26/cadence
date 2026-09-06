import unittest

import numpy as np

from cadence.contextual_color_transfer import ContextEvidence, register_context_observations, transfer_context
from cadence.inverse_drawing import CompositeObservation


def evidence(backgrounds, *, alpha=.375, color=(40, 200, 70), noise=None, observed=None):
    b = np.asarray(backgrounds, np.float32).reshape(-1, 1, 1, 3)
    i = alpha * np.asarray(color, np.float32) + (1 - alpha) * b
    if noise is not None:
        i = i + np.asarray(noise, np.float32).reshape(b.shape)
    visible = np.ones(b.shape[:-1], bool) if observed is None else np.asarray(observed, bool).reshape(b.shape[:-1])
    return ContextEvidence('a', tuple(range(len(b))), i, b, visible)


class ContextualTransferTests(unittest.TestCase):
    def test_segment_exact_for_every_alpha_despite_wrong_estimate(self):
        for alpha in (0., .125, .5, 1.):
            inputs = evidence([[30, 100, 60], [130, 180, 200]], alpha=alpha)
            query = .25 * inputs.backgrounds[0] + .75 * inputs.backgrounds[1]
            expected = alpha * np.array([40, 200, 70]) + (1-alpha) * query
            output = transfer_context(inputs, query, alpha=np.full((1, 1), 1-alpha))
            np.testing.assert_allclose(output['image'], expected, atol=1e-5)
            self.assertEqual(output['alpha_only_bound'].item(), 0)
            self.assertAlmostEqual(output['first_weight'].item(), .25)

    def test_outside_segment_has_tight_worst_case_alpha_bound(self):
        for actual in (0., 1.):
            inputs = evidence([[50, 70, 90], [70, 90, 110]], alpha=actual)
            query = np.array([[[80, 105, 120.]]])
            estimate = .2 if actual == 1 else .8
            output = transfer_context(inputs, query, alpha=np.full((1, 1), estimate))
            expected = actual * np.array([40, 200, 70]) + (1-actual) * query
            self.assertAlmostEqual(float(np.abs(output['image'] - expected).max()), output['alpha_only_bound'].item(), places=5)
            self.assertEqual(output['first_source'].item(), 1)

    def test_noise_is_convex_not_amplified(self):
        inputs = evidence([[30, 100, 60], [130, 180, 200]], noise=[[2, -1, 3], [-2, 3, 1]])
        query = .5 * (inputs.backgrounds[0] + inputs.backgrounds[1])
        output = transfer_context(inputs, query)
        clean = .375 * np.array([40, 200, 70]) + .625 * query
        np.testing.assert_allclose(output['image'] - clean, [[[0, 1, 2]]], atol=1e-5)

    def test_donor_selection_does_not_use_image_color(self):
        inputs = evidence([[30, 100, 60], [130, 180, 200], [190, 80, 20]])
        changed = ContextEvidence('a', inputs.source_ids, 255-inputs.images, inputs.backgrounds, inputs.observed)
        query = np.array([[[55., 121., 83.]]])
        first, second = transfer_context(inputs, query), transfer_context(changed, query)
        for key in ('first_source', 'second_source', 'first_weight', 'background_distance'):
            np.testing.assert_array_equal(first[key], second[key])

    def test_unseen_is_not_transparent_or_supported(self):
        inputs = evidence([[30, 100, 60]], observed=[False])
        output = transfer_context(inputs, inputs.backgrounds[0])
        self.assertFalse(output['available'].item())
        self.assertTrue(np.isinf(output['alpha_only_bound'].item()))
        self.assertEqual(output['first_source'].item(), -1)

    def test_occluded_donor_never_used(self):
        inputs = evidence([[30, 100, 60], [130, 180, 200]], observed=[False, True])
        output = transfer_context(inputs, inputs.backgrounds[0])
        self.assertEqual(output['first_source'].item(), 1)
        self.assertEqual(output['second_source'].item(), 1)
        self.assertGreater(output['alpha_only_bound'].item(), 0)

    def test_equal_background_tie_holds_first_original_sample(self):
        inputs = evidence([[100, 100, 100], [100, 100, 100]], noise=[[1, 0, 0], [-1, 0, 0]])
        output = transfer_context(inputs, inputs.backgrounds[0])
        np.testing.assert_array_equal(output['image'], inputs.images[0])
        self.assertEqual(output['first_source'].item(), 0)

    def test_two_point_pool_does_not_claim_entire_convex_hull(self):
        inputs = evidence([[10, 10, 10], [100, 10, 10], [10, 100, 10]])
        output = transfer_context(inputs, np.array([[[40., 40., 10.]]]))
        self.assertGreater(output['background_distance'].item(), 0)

    def test_inputs_are_immutable_and_reject_invalid_values(self):
        inputs = evidence([[30, 100, 60]])
        with self.assertRaises(ValueError):
            inputs.images.setflags(write=True)
        with self.assertRaises(ValueError):
            transfer_context(inputs, np.full((1, 1, 3), np.nan))
        with self.assertRaises(ValueError):
            transfer_context(inputs, inputs.backgrounds[0], alpha=np.array([[1.1]]))
        with self.assertRaises(ValueError):
            ContextEvidence('a', (False,), inputs.images, inputs.backgrounds, inputs.observed)

    def test_register_crops_and_rejects_different_art(self):
        def observation(source_id, drawing_id='a', translation=-1):
            matrix = np.eye(3)
            matrix[0, 2] = translation
            return CompositeObservation(source_id, drawing_id, source_id/24,
                np.full((2, 3, 3), 70, np.float32), np.full((2, 3, 3), 100, np.float32),
                matrix, np.ones((2, 3), bool))
        inputs = register_context_observations([observation(0)], (2, 3))
        np.testing.assert_array_equal(inputs.observed[0], [[False, True, True], [False, True, True]])
        with self.assertRaises(ValueError):
            register_context_observations([observation(0), observation(1, 'b')], (2, 3))
        with self.assertRaises(ValueError):
            register_context_observations([observation(0, translation=.5)], (2, 3))


if __name__ == '__main__':
    unittest.main()
