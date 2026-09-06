"""Oracle-dependent grain component controls, not matte/noise-estimation tests."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from eval.hd_entry_fixture import HDEntryCase, make_hd_entry_case
from probes.probe_v8_grain_transport import (LAYERS, compose, integer_copy,
                                            oracle_residual, run_case, transport_residual)


def weights(shape, target=1., front=0.):
    return dict(background=np.full(shape, (1-front)*(1-target), np.float32),
                target=np.full(shape, (1-front)*target, np.float32),
                front=np.full(shape, front, np.float32))


def offsets(target=(0, 0), background=(0, 0)):
    return dict(background=background, target=target, front=(0, 0))


class GrainTransportTests(unittest.TestCase):
    def test_integer_copy_has_explicit_exterior_and_correct_direction(self):
        source = np.arange(20).reshape(4, 5)
        for dx, dy in ((1, -1), (-2, 1), (0, 0), (20, 0)):
            moved, valid = integer_copy(source, (dx, dy))
            expected, support = np.zeros_like(source), np.zeros(source.shape, bool)
            for y in range(4):
                for x in range(5):
                    if 0 <= y-dy < 4 and 0 <= x-dx < 5:
                        expected[y, x] = source[y-dy, x-dx]
                        support[y, x] = True
            np.testing.assert_array_equal(moved, expected)
            np.testing.assert_array_equal(valid, support)
        for invalid in ((.5, 0), (1., 0), (True, 0)):
            with self.assertRaises(ValueError):
                integer_copy(source, invalid)

    def test_stationary_and_source_anchor_are_exact_and_inputs_unchanged(self):
        rng = np.random.default_rng(94)
        clean = rng.uniform(10, 240, (7, 9, 3)).astype(np.float32)
        source = clean + rng.uniform(-2, 2, clean.shape).astype(np.float32)
        before_source, before_clean = source.copy(), clean.copy()
        residual = oracle_residual(source, clean)
        cover = weights(clean.shape[:2], .37, .12)
        for mode in ('screen', 'layer'):
            moved, _ = transport_residual(residual, cover, cover, offsets(), mode=mode)
            restored, clipped = compose(clean, moved)
            np.testing.assert_array_equal(moved, residual)
            np.testing.assert_array_equal(restored, source)
            self.assertEqual(clipped, 0)
        np.testing.assert_array_equal(source, before_source)
        np.testing.assert_array_equal(clean, before_clean)

    def test_screen_hold_ignores_motion_without_altering_samples(self):
        residual = np.random.default_rng(14).normal(size=(5, 7, 3)).astype(np.float32)
        cover = weights((5, 7))
        moved, report = transport_residual(residual, cover, cover,
            offsets(target=(3, -1), background=(-2, 0)), mode='screen')
        np.testing.assert_array_equal(moved, residual)
        self.assertTrue(report['exact_same_coordinate_samples'])
        self.assertEqual(report['changed_screen_sample_pixels'], 0)

    def test_pure_layer_copy_and_newly_exposed_border_use_same_donor_fallback(self):
        residual = np.arange(5*7*3, dtype=np.float32).reshape(5, 7, 3)
        cover = weights((5, 7))
        moved, report = transport_residual(residual, cover, cover, offsets(target=(1, 0)), mode='layer')
        np.testing.assert_array_equal(moved[:, 1:], residual[:, :-1])
        np.testing.assert_array_equal(moved[:, 0], residual[:, 0])
        self.assertEqual(report['fallback_pixels'], 5)
        self.assertEqual(report['fallback_by_layer']['target'], 5)

    def test_fractional_coverage_blends_and_is_not_claimed_exact(self):
        residual = np.random.default_rng(36).normal(size=(5, 7, 3)).astype(np.float32)
        cover = weights((5, 7), .5)
        moved, report = transport_residual(residual, cover, cover,
            offsets(target=(1, 0), background=(-1, 0)), mode='layer')
        expected = ((residual[:, :-2].astype(np.float64) + residual[:, 2:]) * .5).astype(np.float32)
        np.testing.assert_array_equal(moved[:, 1:-1], expected)
        self.assertFalse(report['exact_same_coordinate_samples'])
        self.assertEqual(report['mixed_coverage_pixels'], 35)
        self.assertGreater(report['changed_screen_sample_pixels'], 0)

    def test_occluded_source_layer_is_not_used_as_a_known_layer_sample(self):
        residual = np.random.default_rng(36).normal(size=(5, 7, 3)).astype(np.float32)
        source, query = weights((5, 7)), weights((5, 7))
        source['target'][:, 3] = 0
        source['front'][:, 3] = 1
        moved, report = transport_residual(residual, source, query, offsets(), mode='layer')
        np.testing.assert_array_equal(moved, residual)
        self.assertEqual(report['fallback_by_layer']['target'], 5)

    def test_constant_residual_does_not_acquire_art_edges_from_layer_coverage(self):
        residual = np.full((5, 7, 3), [1., -2., .5], np.float32)
        source, query = weights((5, 7), .2), weights((5, 7), .7)
        moved, _ = transport_residual(residual, source, query,
            offsets(target=(3, 1), background=(-2, 0)), mode='layer')
        np.testing.assert_array_equal(moved, residual)

    def test_misregistered_clean_negative_control_contains_structured_art(self):
        clean = np.full((5, 7, 3), 40., np.float32)
        clean[:, 3:] = 180.
        source = clean + 1
        good = oracle_residual(source, clean)
        wrong, valid = integer_copy(clean, (1, 0))
        wrong[~valid] = clean[~valid]
        bad = oracle_residual(source, wrong)
        np.testing.assert_array_equal(bad - good, clean - wrong)
        self.assertEqual(float(np.abs(bad-good).max()), 140.)
        np.testing.assert_array_equal(good, np.ones_like(clean))

    def test_clipping_and_invalid_inputs_are_explicit(self):
        clean = np.full((2, 3, 3), 254., np.float32)
        result, count = compose(clean, np.full_like(clean, 2.))
        self.assertEqual(count, 6)
        np.testing.assert_array_equal(result, np.full_like(clean, 255.))
        with self.assertRaises(ValueError):
            oracle_residual(clean.astype(np.float64), clean)
        with self.assertRaises(ValueError):
            transport_residual(clean, weights((2, 3)), weights((2, 3)), offsets(target=(.1, 0)), mode='layer')
        invalid = weights((2, 3))
        invalid['target'] *= .5
        with self.assertRaises(ValueError):
            transport_residual(clean, invalid, invalid, offsets(), mode='screen')

    def test_complete_reduced_entry_control_and_redraw_reset_without_fitting(self):
        case = make_hd_entry_case(screen_shape=(108, 192), noise_sigma=1.7)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                mock.patch('probes.probe_hd_drawing.fit_integer_drawing', side_effect=AssertionError('fitter used')), \
                mock.patch.object(HDEntryCase, 'source_layer_crop', side_effect=AssertionError('RGBA crop used')):
            report = run_case(case, Path(temporary) / 'control')
        self.assertTrue(report['clean_oracle_required'])
        self.assertFalse(report['matte_fitter_used'])
        self.assertFalse(report['production_noise_extraction'])
        self.assertEqual(report['exports'], {})
        self.assertEqual(report['output_frames'], 121)
        self.assertEqual([row['source_id'] for row in report['source_manifest']], list(range(49)))
        self.assertEqual(report['ledger'][14]['drawing_id'], 'a')
        self.assertEqual(report['ledger'][15]['drawing_id'], 'b')
        self.assertEqual(report['ledger'][15]['donor_source_id'], 6)
        self.assertEqual(report['totals']['screen']['changed_screen_sample_pixels'], 0)
        self.assertGreater(report['totals']['layer']['fallback_pixels'], 0)
        for mode in ('screen', 'layer'):
            anchors = report['source_anchor_and_stationary_controls'][mode]
            self.assertEqual(len(anchors), 49)
            self.assertTrue(all(row['maximum_error'] == 0 and row['residual_exact'] for row in anchors))
        self.assertGreater(max(row['contaminated_clean_control']['maximum_structured_contamination']
                               for row in report['source_manifest']), 20.)


if __name__ == '__main__':
    unittest.main()
