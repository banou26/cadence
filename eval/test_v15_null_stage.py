import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from probes.v15_null_stage import apply_null_stage, class_members, replay_query_costs
from probes.probe_v13_null_profile import physical_profiles
from probes.probe_v15_multiscene import source_only, specs


class NullStagePortabilityTests(unittest.TestCase):
    def test_classes_keep_different_donors_paths_and_drawing_identity_separate(self):
        rows = [[(0, 0, True, 2, 3), (2, 0, True, 8, 3)],
                [(0, 0, True, 10, 3), (2, 0, True, 16, 3)],
                [(0, 1, True, 2, 3), (2, 1, True, 8, 3)],
                [(0, 0, True, 2, 3), (2, 0, True, 9, 3)]]
        groups = class_members(rows, [2]*4, 'a', {0: (1,), 1: (1, 3)})
        self.assertEqual(list(groups.values()), [[0, 1], [2], [3]])
        other = class_members(rows, [2]*4, 'b', {0: (1,), 1: (1, 3)})
        self.assertFalse(set(groups) & set(other))
        with self.assertRaises(ValueError):
            class_members(rows, [1]*4, 'a', {0: (1,), 1: (1, 3)})

    def test_query_replay_rejects_wrong_scene_source_costs(self):
        rng = np.random.default_rng(140)
        b = rng.uniform(30, 180, (1, 12, 3))
        i = .2*np.array([100., 110., 130.])+.8*b
        physical = physical_profiles(i, b[0], np.eye(3))
        diagnostic = dict(endpoint_sse=np.array([[[physical['transparent_cost'][0], 0]]]),
                          continuous_sse=np.array([[physical['continuous_cost'][0]]]))
        self.assertLess(replay_query_costs(i, b, np.eye(3), diagnostic, [[0, 0]]), 1e-10)
        diagnostic['endpoint_sse'][0, 0, 0] += 1
        with self.assertRaises(ValueError):
            replay_query_costs(i, b, np.eye(3), diagnostic, [[0, 0]])

    def test_zero_energy_bypass_never_reads_target_or_attempts_controls(self):
        drawing, diagnostics = {'a': object()}, {'a': {'state': np.array([[0]], np.int8)}}
        fit = SimpleNamespace(source_hashes={0: 'source'}, current_color=drawing,
            diagnostics_color=diagnostics,
            baseline_complexity={'a': SimpleNamespace(stats={'noise_energy_sum': np.zeros((1, 1))})})
        with tempfile.TemporaryDirectory() as tmp, patch('probes.v15_null_stage.collect_classes') as collect:
            actual, states, report = apply_null_stage(fit, Path(tmp)/'fresh')
        self.assertIs(actual, drawing)
        self.assertIs(states, diagnostics)
        self.assertEqual(report['changed_pixels'], 0)
        collect.assert_not_called()

    def test_facade_exposes_no_target_api_and_suite_has_fixed_roles(self):
        case = SimpleNamespace(source_ids=(0, 1), drawing_ids=('a', 'b'), local_shape=(32, 40),
            screen_shape=(80, 100), source_observation=lambda i: i, drawing_id_at_source=lambda i: 'ab'[i])
        facade = source_only(case)
        self.assertFalse(hasattr(facade, 'truth'))
        self.assertEqual(facade.source_observation(1), 1)
        planned = specs()
        self.assertEqual(len(planned), 6)
        self.assertEqual(sum(row['role'] == 'heldout' for row in planned), 4)
        self.assertEqual({tuple(row['fixture_kwargs']['screen_shape']) for row in planned}, {(1080, 1920)})
        self.assertEqual({row['fixture_kwargs']['noise_sigma'] for row in planned}, {0., 1.7})


if __name__ == '__main__':
    unittest.main()
