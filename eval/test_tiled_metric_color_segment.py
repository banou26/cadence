"""Native tiling changes work size, never donor evidence or abstention policy."""
from dataclasses import replace
import json
import unittest

import numpy as np

from cadence.inverse_drawing import _readonly
from cadence.local_color_segment import LocalColorSegmentConfig
from cadence.metric_color_segment import fit_metric_color_segment
from cadence.tiled_metric_color_segment import _slice_evidence, fit_tiled_metric_color_segment
from eval.test_local_color_segment import edge_control


class TiledMetricColorSegmentTests(unittest.TestCase):
    def test_halo_tiling_matches_whole_kernel_and_maps_global_donors(self):
        original, _, _, _ = edge_control()
        whole = fit_metric_color_segment(original)
        accepted = whole.diagnostics['reasons'] == whole.report['reason_codes']['accepted']
        self.assertTrue(accepted.any())
        for side in (1, 2, 3, 58):
            with self.subTest(tile_side=side):
                actual = fit_tiled_metric_color_segment(original, tile_side=side)
                expected_alpha, expected_p = original.drawing.alpha.copy(), original.drawing.premultiplied.copy()
                expected_alpha[accepted] = whole.drawing.alpha[accepted]
                expected_p[accepted] = whole.drawing.premultiplied[accepted]
                np.testing.assert_array_equal(actual.drawing.alpha, expected_alpha)
                np.testing.assert_array_equal(actual.drawing.premultiplied, expected_p)
                np.testing.assert_array_equal(actual.diagnostics['color_segment_reasons'], whole.diagnostics['reasons'])
                self.assertEqual(actual.report['tiled_local_color_segment']['accepted'], whole.report['accepted'])
                for key in ('supported', 'observation_count', 'information_ratio'):
                    self.assertIs(getattr(actual.drawing, key), getattr(original.drawing, key))
                self.assertIs(actual.stats, original.stats)
                json.dumps(actual.report, allow_nan=False)

    def test_abstention_keeps_incoming_prior_not_independent_baseline(self):
        original, _, _, _ = edge_control()
        alpha, colors = original.drawing.alpha.copy(), original.drawing.premultiplied.copy()
        alpha[0, 0], colors[0, 0] = .9, colors[0, 0]*.9
        incoming = replace(original, drawing=replace(original.drawing,
            alpha=_readonly(alpha), premultiplied=_readonly(colors)))
        actual = fit_tiled_metric_color_segment(incoming, tile_side=2)
        self.assertFalse(actual.diagnostics['color_segment_accepted'][0, 0])
        self.assertNotEqual(incoming.drawing.alpha[0, 0], incoming.baseline.alpha[0, 0])
        self.assertEqual(actual.drawing.alpha[0, 0], incoming.drawing.alpha[0, 0])
        np.testing.assert_array_equal(actual.drawing.premultiplied[0, 0], incoming.drawing.premultiplied[0, 0])
        unchanged_donors = fit_tiled_metric_color_segment(original, tile_side=2)
        np.testing.assert_array_equal(actual.drawing.alpha[2, 3], unchanged_donors.drawing.alpha[2, 3])
        np.testing.assert_array_equal(actual.drawing.premultiplied[2, 3], unchanged_donors.drawing.premultiplied[2, 3])
        self.assertEqual(actual.state[2, 3], 3)

    def test_statistics_and_precision_are_sliced_without_recalibration(self):
        original, _, _, _ = edge_control()
        tile = _slice_evidence(original, 1, 4, 2, 5)
        self.assertEqual(tile.stats['shape'], (3, 3))
        self.assertIs(tile.stats['precision'], original.stats['precision'])
        self.assertIs(tile.stats['sources'], original.stats['sources'])
        for key in ('mean_b', 'mean_d', 'variance_b', 'noise_energy_sum'):
            np.testing.assert_array_equal(tile.stats[key], original.stats[key][1:4, 2:5])
        self.assertEqual(tile.stats['pairs'][0]['count'].shape, (3, 2))
        self.assertEqual(tile.stats['pairs'][1]['count'].shape, (2, 3))
        self.assertFalse(tile.drawing.outside_known)

    def test_zero_energy_exact_bypass_and_work_limits(self):
        original, _, _, _ = edge_control(energy=0, noise_slope=0)
        self.assertIs(fit_tiled_metric_color_segment(original), original)
        for side in (0, -1, True, 59, 2.5):
            with self.assertRaises(ValueError):
                fit_tiled_metric_color_segment(original, tile_side=side)
        with self.assertRaises(ValueError):
            fit_tiled_metric_color_segment(original, LocalColorSegmentConfig(maximum_pixels=16))

    def test_supported_zero_energy_tile_is_not_reported_as_unsupported(self):
        original, _, _, _ = edge_control()
        energy = original.stats['noise_energy_sum'].copy()
        energy[:, :-1] = 0
        mixed = replace(original, stats=dict(original.stats, noise_energy_sum=energy))
        result = fit_tiled_metric_color_segment(mixed, tile_side=1)
        code = result.report['tiled_local_color_segment']['reason_codes']['zero_noise_bypass']
        self.assertTrue(result.drawing.supported[:, 0].all())
        self.assertTrue((result.diagnostics['color_segment_reasons'][:, 0] == code).all())
        np.testing.assert_array_equal(result.drawing.alpha[:, 0], original.drawing.alpha[:, 0])


if __name__ == '__main__':
    unittest.main()
