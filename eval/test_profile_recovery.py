"""Declared-energy and byte-preservation controls, without fixture truth."""
from dataclasses import replace
from itertools import product
import json
import unittest

import numpy as np

from cadence.inverse_drawing import InverseDrawing
from cadence.occupancy_graph import solve_occupancy_costs
from cadence.profile_recovery import (
    direct_energy, expansion_costs, recover_continuous_profile,
)


def drawing(alpha, *, supported=None):
    alpha = np.asarray(alpha, np.float32)
    supported = np.ones(alpha.shape, bool) if supported is None else supported
    return InverseDrawing('a', (alpha[..., None]*np.full((*alpha.shape, 3), 100, np.float32)),
        alpha, supported, np.where(supported, 8, 0).astype(np.int64),
        np.ones(alpha.shape, np.float32), True, {'unchanged': 'metadata'})


def scores(current, keep=3., profile=1.):
    shape = current.alpha.shape
    state = np.where(current.supported, 1, -1).astype(np.int8)
    return dict(state=state, penalized_endpoint_sse=np.full((*shape, 2), keep),
        penalized_continuous_sse=np.full(shape, profile), continuous_sse=np.zeros(shape),
        arithmetic_allowance=np.zeros(shape), noise_energy_sum=np.ones(shape),
        horizontal_weight=np.zeros((shape[0], shape[1]-1)),
        vertical_weight=np.zeros((shape[0]-1, shape[1])))


class ProfileRecoveryTests(unittest.TestCase):
    def test_lower_profile_emits_exact_archived_bytes_without_metadata_changes(self):
        current, independent = drawing([[1.]]), drawing([[.372891]])
        diagnostic = scores(current)
        result = recover_continuous_profile(current, independent, current, diagnostic,
            diagnostic['state'], precision=np.eye(3))
        self.assertEqual(result.state[0, 0], 4)
        for name in ('alpha', 'premultiplied'):
            self.assertEqual(getattr(result.drawing, name).tobytes(), getattr(independent, name).tobytes())
        for name in ('supported', 'observation_count', 'information_ratio'):
            self.assertEqual(getattr(result.drawing, name).tobytes(), getattr(current, name).tobytes())
        self.assertGreater(result.report['declared_energy_reduction'], 0)
        json.dumps(result.report, allow_nan=False)

    def test_equal_or_higher_profile_preserves_original_object(self):
        current, independent = drawing([[1.]]), drawing([[.5]])
        for profile in (3., 5.):
            diagnostic = scores(current, profile=profile)
            result = recover_continuous_profile(current, independent, current, diagnostic,
                diagnostic['state'], precision=np.eye(3))
            self.assertIs(result.drawing, current)
            self.assertEqual(result.state[0, 0], 1)

    def test_exhaustive_small_graph_matches_original_alpha_tv_energy(self):
        rng = np.random.default_rng(170901)
        for _ in range(35):
            shape = (2, 3)
            eligible = rng.random(shape) > .25
            alpha = np.where(eligible, 1., rng.uniform(0, 1, shape))
            proposed = rng.uniform(.01, .99, shape)
            keep, profile = rng.uniform(0, 8, (2, *shape))
            h, v = rng.uniform(0, 6, (2, 2)), rng.uniform(0, 6, (1, 3))
            costs, _ = expansion_costs(alpha, proposed, eligible, keep, profile, h, v)
            labels, _ = solve_occupancy_costs(costs)
            chosen = eligible & (labels == 1)
            actual = direct_energy(np.where(chosen, proposed, alpha), eligible, chosen, keep, profile, h, v)
            possibilities = []
            for bits in product((False, True), repeat=int(eligible.sum())):
                selected = np.zeros(shape, bool)
                selected[eligible] = bits
                possibilities.append(direct_energy(np.where(selected, proposed, alpha), eligible,
                    selected, keep, profile, h, v))
            self.assertAlmostEqual(actual, min(possibilities), places=10)

    def test_clean_bypass_is_explicit_bound_and_byte_exact(self):
        current = drawing([[.5, 1.]])
        state = np.full((1, 2), 2, np.int8)
        result = recover_continuous_profile(current, current, current, {'state': state}, state,
            precision=np.eye(3), zero_noise_confirmed=True,
            zero_noise_provenance='sha256:declared-reliable-zero-covariance-control')
        self.assertIs(result.drawing, current)
        self.assertEqual(result.state.tobytes(), state.tobytes())
        json.dumps(result.report, allow_nan=False)
        with self.assertRaises(KeyError):
            recover_continuous_profile(current, current, current, {'state': state}, state,
                precision=np.eye(3))
        with self.assertRaises(ValueError):
            recover_continuous_profile(current, current, current, {'state': state}, state,
                precision=np.eye(3), zero_noise_confirmed=True)
        changed = replace(current, premultiplied=current.premultiplied.copy())
        changed.premultiplied[0, 0, 0] += 1
        with self.assertRaises(ValueError):
            recover_continuous_profile(current, changed, current, {'state': state}, state,
                precision=np.eye(3), zero_noise_confirmed=True, zero_noise_provenance='declared')

    def test_downstream_changed_opaque_and_state_three_are_protected(self):
        complexity = drawing([[1., 1., 1.]])
        independent = drawing([[.4, .4, .4]])
        current = replace(complexity, premultiplied=complexity.premultiplied.copy())
        current.premultiplied[0, 0, 0] += 1
        diagnostic = scores(complexity)
        state = np.array([[1, 3, 1]], np.int8)
        result = recover_continuous_profile(current, independent, complexity, diagnostic,
            state, precision=np.eye(3))
        np.testing.assert_array_equal(result.diagnostics['selected'], [[False, False, True]])
        self.assertEqual(result.drawing.premultiplied[0, :2].tobytes(), current.premultiplied[0, :2].tobytes())

    def test_unknown_is_not_promoted_and_cannot_have_boundary_weights(self):
        supported = np.array([[True, False]])
        current, independent = drawing([[1., 1.]], supported=supported), drawing([[.5, .5]], supported=supported)
        diagnostic = scores(current)
        result = recover_continuous_profile(current, independent, current, diagnostic,
            diagnostic['state'], precision=np.eye(3))
        self.assertEqual(result.state[0, 1], -1)
        self.assertFalse(result.drawing.supported[0, 1])
        diagnostic['horizontal_weight'][0, 0] = 1
        with self.assertRaises(ValueError):
            recover_continuous_profile(current, independent, current, diagnostic,
                diagnostic['state'], precision=np.eye(3))

    def test_invalid_precision_state_and_physical_color_rejected(self):
        current, independent = drawing([[1.]]), drawing([[.5]])
        diagnostic = scores(current)
        for precision in (np.zeros((3, 3)), np.ones((2, 2)), np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])):
            with self.assertRaises(ValueError):
                recover_continuous_profile(current, independent, current, diagnostic,
                    diagnostic['state'], precision=precision)
        invalid = replace(independent, premultiplied=np.full((1, 1, 3), 200, np.float32))
        with self.assertRaises(ValueError):
            recover_continuous_profile(current, invalid, current, diagnostic,
                diagnostic['state'], precision=np.eye(3))
        with self.assertRaises(ValueError):
            recover_continuous_profile(current, independent, current, diagnostic,
                np.array([[0]], np.int8), precision=np.eye(3))


if __name__ == '__main__':
    unittest.main()
