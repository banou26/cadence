"""Viewport-driven whole-layer fallback against independent source-crop controls."""
from dataclasses import replace
import unittest

import numpy as np

from cadence.inverse_drawing import _readonly
from cadence.viewport_exposure import select_viewport_exposure
from eval.entry_visibility_fixture import make_entry_visibility_suite, recover_visible_crops
from probes.probe_hd_drawing import composite_drawing


class ViewportExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_entry_visibility_suite()

    def select(self, name, **kwargs):
        case = self.cases[name]
        context = case.truth.layers_at(case.query_time)
        previous = case.drawings[case.source_drawing_ids[0]]
        following = case.drawings[case.source_drawing_ids[1]]
        options = dict(previous_transform=case.source_matrices[0], query_transform=context.local_to_screen,
                       screen_shape=case.screen_shape, front_alpha=context.occluder_alpha)
        options.update(kwargs)
        return case, context, select_viewport_exposure(previous, following, **options)

    def test_future_same_drawing_completion_keeps_art_timing(self):
        case, context, result = self.select('same_drawing_future_completion')
        self.assertFalse(result.used_following)
        self.assertFalse(result.art_advanced)
        self.assertEqual(result.reason, 'held_complete')
        self.assertEqual(result.crop_missing_pixels, 0)
        prediction, supported = composite_drawing(result.drawing, context.local_to_screen,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        np.testing.assert_array_equal(prediction, case.truth.render(case.query_time))
        self.assertTrue(supported.all())

    def test_next_art_replaces_whole_layer_without_pose_stitching(self):
        case, context, result = self.select('next_drawing_fallback')
        self.assertTrue(result.used_following)
        self.assertTrue(result.art_advanced)
        self.assertEqual(result.reason, 'next_drawing_for_viewport_reveal')
        self.assertEqual(result.crop_missing_pixels, 12)
        self.assertEqual(result.previous_unknown_pixels, 12)
        self.assertEqual(result.following_unknown_pixels, 0)
        self.assertIs(result.drawing, case.drawings['b'])
        prediction, supported = composite_drawing(result.drawing, context.local_to_screen,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        np.testing.assert_array_equal(prediction, case.truth.render(case.query_time, 'b'))
        self.assertGreater(np.abs(prediction - case.truth.render(case.query_time, 'a')).max(), 100)
        self.assertTrue(supported.all())

    def test_neither_supported_keeps_unknown_explicit(self):
        case, _, result = self.select('neither_supported')
        self.assertFalse(result.used_following)
        self.assertEqual(result.reason, 'following_incomplete')
        self.assertEqual(result.previous_unknown_pixels, 12)
        self.assertEqual(result.following_unknown_pixels, 12)
        self.assertIs(result.drawing.supported, case.drawings['a'].supported)

    def test_opaque_occluder_hides_unknown_without_changing_support(self):
        case, context, result = self.select('occluder_hides_unknown')
        self.assertFalse(result.used_following)
        self.assertEqual(result.crop_missing_pixels, 0)
        self.assertEqual(result.previous_unknown_pixels, 0)
        self.assertTrue((~result.drawing.supported).any())
        prediction, supported = composite_drawing(result.drawing, context.local_to_screen,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        self.assertTrue(supported.all())
        np.testing.assert_array_equal(prediction, case.truth.render(case.query_time))

    def test_partial_occluder_does_not_hide_missing_data(self):
        case = self.cases['occluder_hides_unknown']
        front = case.truth.layers_at(case.query_time).occluder_alpha * .5
        _, _, result = self.select('occluder_hides_unknown', front_alpha=front)
        self.assertEqual(result.crop_missing_pixels, 12)
        self.assertEqual(result.previous_unknown_pixels, 12)

    def test_all_source_anchors_keep_original_art_even_with_latched_advance(self):
        for case in self.cases.values():
            for index in case.source_ids:
                context = case.truth.layers_at(index / case.source_fps)
                drawing = case.drawings[case.source_drawing_ids[index]]
                following = case.drawings[case.source_drawing_ids[min(index+1, 2)]]
                result = select_viewport_exposure(drawing, following,
                    previous_transform=case.source_matrices[index], query_transform=context.local_to_screen,
                    screen_shape=case.screen_shape, source_anchor=True, prefer_following=True,
                    front_alpha=context.occluder_alpha)
                self.assertIs(result.drawing, drawing)
                self.assertEqual(result.reason, 'original_source_anchor')
                prediction, supported = composite_drawing(result.drawing, context.local_to_screen,
                    context.background, context.occluder_premultiplied, context.occluder_alpha)
                np.testing.assert_array_equal(prediction, case.observations[index].image)
                self.assertTrue(supported.all())

    def test_later_crop_of_same_art_is_not_an_exposure_advance(self):
        case = self.cases['same_drawing_future_completion']
        first = recover_visible_crops(case.observations[:1], case.local_shape)['a']
        result = select_viewport_exposure(first, case.drawings['a'],
            previous_transform=case.source_matrices[0],
            query_transform=case.truth.local_to_screen(case.query_time), screen_shape=case.screen_shape)
        self.assertTrue(result.used_following)
        self.assertFalse(result.art_advanced)
        self.assertEqual(result.reason, 'later_same_drawing')

    def test_latched_advance_does_not_switch_back_when_strip_is_occluded(self):
        case, context, first = self.select('next_drawing_fallback')
        self.assertTrue(first.used_following)
        hidden = np.zeros(case.screen_shape, np.float32)
        hidden[:, 18:] = 1
        _, _, result = self.select('next_drawing_fallback', front_alpha=hidden, prefer_following=True)
        self.assertEqual(result.crop_missing_pixels, 0)
        self.assertTrue(result.used_following)
        self.assertEqual(result.reason, 'continued_following_exposure')

    def test_observability_failure_is_not_mistaken_for_viewport_clipping(self):
        case = self.cases['next_drawing_fallback']
        previous = case.drawings['a']
        count = np.maximum(previous.observation_count, 1)
        observed_but_unresolved = replace(previous, observation_count=_readonly(count))
        result = select_viewport_exposure(observed_but_unresolved, case.drawings['b'],
            previous_transform=case.source_matrices[0], query_transform=case.truth.local_to_screen(case.query_time),
            screen_shape=case.screen_shape)
        self.assertFalse(result.used_following)
        self.assertEqual(result.crop_missing_pixels, 0)
        self.assertEqual(result.reason, 'held_nonviewport_unknown')

    def test_latched_drawing_that_loses_support_stays_whole_and_reports_unknown(self):
        case = self.cases['next_drawing_fallback']
        following = case.drawings['b']
        support = following.supported.copy()
        support[0, 0] = False
        incomplete = replace(following, supported=_readonly(support))
        result = select_viewport_exposure(case.drawings['a'], incomplete,
            previous_transform=case.source_matrices[0], query_transform=case.truth.local_to_screen(case.query_time),
            screen_shape=case.screen_shape, prefer_following=True)
        self.assertIs(result.drawing, incomplete)
        self.assertTrue(result.used_following)
        self.assertEqual(result.reason, 'following_became_incomplete')
        self.assertEqual(result.following_unknown_pixels, 1)
        self.assertFalse(result.drawing.supported[0, 0])

    def test_unknown_inside_original_viewport_does_not_trigger_fallback(self):
        case = self.cases['next_drawing_fallback']
        previous = case.drawings['a']
        count, supported = previous.observation_count.copy(), previous.supported.copy()
        count[0, 0], supported[0, 0] = 0, False
        missing = replace(previous, observation_count=_readonly(count), supported=_readonly(supported))
        result = select_viewport_exposure(missing, case.drawings['b'],
            previous_transform=case.source_matrices[0], query_transform=case.source_matrices[0],
            screen_shape=case.screen_shape)
        self.assertFalse(result.used_following)
        self.assertEqual(result.crop_missing_pixels, 0)
        self.assertEqual(result.previous_unknown_pixels, 1)

    def test_missing_following_drawing_is_not_filled(self):
        case = self.cases['next_drawing_fallback']
        result = select_viewport_exposure(case.drawings['a'], None,
            previous_transform=case.source_matrices[0], query_transform=case.truth.local_to_screen(case.query_time),
            screen_shape=case.screen_shape)
        self.assertEqual(result.reason, 'no_following_drawing')
        self.assertIsNone(result.following_unknown_pixels)
        self.assertGreater(result.previous_unknown_pixels, 0)

    def test_invalid_geometry_flags_and_occluder_are_rejected(self):
        case = self.cases['next_drawing_fallback']
        matrix = case.truth.local_to_screen(case.query_time)
        for replacement in (dict(query_transform=matrix + np.diag([.1, 0, 0])),
                            dict(query_transform=np.full((3, 3), np.nan)),
                            dict(source_anchor=1), dict(source_anchor=True),
                            dict(front_alpha=np.full(case.screen_shape, 1.01))):
            with self.subTest(replacement=replacement.keys()), self.assertRaises(ValueError):
                self.select('next_drawing_fallback', **replacement)


if __name__ == '__main__':
    unittest.main()
