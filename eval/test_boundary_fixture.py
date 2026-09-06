"""Boundary truth distinguishes center ownership, context mixtures, and absent signal."""
from dataclasses import fields
import unittest

import cv2
import numpy as np

from eval.boundary_fixture import make_boundary_suite
from eval.recovery_fixture import ObservationPair, ObservationSequence


class BoundaryFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_boundary_suite()
        cls.by_name = {case.name: case for case in cls.cases}

    def test_suite_is_bounded_deterministic_and_observations_have_no_truth_paths(self):
        self.assertEqual(len(self.cases), 8)
        self.assertEqual(sum(len(case.observations.frames) - 1 for case in self.cases), 8)
        self.assertEqual([field.name for field in fields(ObservationPair)], ['source', 'target', 'source_time', 'target_time'])
        self.assertEqual([field.name for field in fields(ObservationSequence)], ['frames', 'times', 'source_fps'])
        for first, second in zip(self.cases, make_boundary_suite()):
            np.testing.assert_array_equal(first.observations.frames, second.observations.frames)

    def test_opaque_mixture_and_occluded_partition_complete_layer_support(self):
        for case in self.cases:
            pair = case.truth.pair(0)
            for prefix in ('', 'target_'):
                for name in pair.transforms:
                    full = getattr(pair, prefix + 'fully_opaque_masks')[name]
                    mixed = getattr(pair, prefix + 'alpha_mixture_masks')[name]
                    hidden = getattr(pair, prefix + 'occluded_masks')[name]
                    raw = getattr(pair, prefix + 'raw_support_masks')[name]
                    np.testing.assert_array_equal(full.astype(int) + mixed + hidden, raw.astype(int))
                    visible = pair.target_visible_masks[name] if prefix else pair.visible_masks[name]
                    np.testing.assert_array_equal(full | mixed, visible)
            self.assertGreater(pair.alpha_mixture_masks['figure'].sum(), 30)
            self.assertGreater(pair.occluded_masks['background'].sum(), 100)

    def test_foreground_center_can_have_background_dominated_neighborhood(self):
        pair = self.by_name['boundary_thin_clean'].truth.pair(0)
        background_context = cv2.boxFilter(pair.fully_opaque_masks['background'].astype(np.float32),
                                           -1, (9, 9), normalize=True)
        centers = pair.fully_opaque_masks['figure'] & pair.source_faint_ink_masks['figure']
        centers &= background_context > .5
        self.assertGreater(centers.sum(), 8)
        self.assertFalse((centers & pair.fully_opaque_masks['background']).any())
        self.assertGreater(abs(pair.transforms['figure'][0, 2] - pair.transforms['background'][0, 2]), 5)

    def test_thin_line_signal_survives_correlated_grain(self):
        case = self.by_name['boundary_thin_grain']
        clean = self.by_name['boundary_thin_clean']
        np.testing.assert_array_equal(case.truth.render(1), clean.truth.render(1))
        scope = case.truth.pair(0).faint_ink_masks['figure']
        signal = np.abs(case.truth.render(1) - case.truth.without_thin_details(1)).max(axis=2)
        grain = np.abs(case.observations.frames[1] - case.truth.render(1)).max(axis=2)
        self.assertGreater((scope & (signal > 10 * np.maximum(grain, 1))).sum(), 100)
        self.assertGreater(signal[scope].mean(), 15)

    def test_same_color_case_has_invisible_moving_boundaries(self):
        case = self.by_name['boundary_same_color']
        pair = case.truth.pair(0)
        self.assertFalse(pair.unique_fractional_truth)
        self.assertFalse(any(pair.clean_motion_identifiable.values()))
        self.assertGreater(np.linalg.norm(pair.transforms['figure'] - np.eye(3)), 1)
        self.assertFalse(np.array_equal(pair.raw_support_masks['figure'], pair.target_raw_support_masks['figure']))
        np.testing.assert_array_equal(case.truth.render(0), case.truth.render(1))
        self.assertTrue((case.truth.render(.5) == 155).all())
        np.testing.assert_array_equal(case.observations.frames[0], case.observations.frames[1])

    def test_occluding_layer_hides_real_figure_support_without_erasing_denominator(self):
        pair = self.by_name['boundary_occluder'].truth.pair(0)
        self.assertGreater(pair.occluded_masks['figure'].sum(), 100)
        self.assertGreater(pair.raw_support_masks['figure'].sum(), pair.visible_masks['figure'].sum())
        self.assertFalse((pair.occluded_masks['figure'] & pair.visible_masks['figure']).any())
        self.assertGreater(pair.boundary_band_masks['figure'].sum(), 100)

    def test_redraw_boundary_and_lowcontrast_edge_remain_real_truth_changes(self):
        redraw = self.by_name['boundary_redraw'].truth.pair(0)
        self.assertFalse(redraw.drawing_same['figure'])
        self.assertGreater(redraw.redraw_masks['figure'].sum(), 10)
        low = self.by_name['boundary_low_contrast']
        self.assertTrue(low.truth.clean_motion_identifiable['figure'])
        difference = np.abs(low.truth.render(1) - low.truth.render(0)).max(axis=2)
        self.assertGreater((difference > .5).sum(), 50)
        self.assertLess(difference.max(), 5)


if __name__ == '__main__':
    unittest.main()
