"""Supplied-crop entrance coverage controls; no selector is imported here."""
import unittest

import numpy as np

from eval.entry_visibility_fixture import _paste, make_entry_visibility_suite, recover_visible_crops


def visible_unknown(case, identity, time):
    context = case.truth.layers_at(time)
    inside = _paste(np.ones(case.local_shape,bool),context.local_to_screen,case.screen_shape)
    support = _paste(case.drawings[identity].supported,context.local_to_screen,case.screen_shape)
    return inside & ~support & (context.occluder_alpha==0)


def render_recovered(case, identity, time):
    drawing, context = case.drawings[identity], case.truth.layers_at(time)
    p = _paste(drawing.premultiplied,context.local_to_screen,case.screen_shape)
    a = _paste(drawing.alpha,context.local_to_screen,case.screen_shape)
    under = p+(1-a[...,None])*context.background
    return context.occluder_premultiplied+(1-context.occluder_alpha[...,None])*under


class EntryVisibilityFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = make_entry_visibility_suite()

    def test_same_drawing_future_samples_fill_entry_without_changing_art(self):
        case = self.cases['same_drawing_future_completion']
        first_only = recover_visible_crops(case.observations[:1],case.local_shape)['a']
        self.assertEqual(first_only.supported.sum(),12)
        self.assertEqual(case.drawings['a'].supported.sum(),60)
        self.assertFalse(visible_unknown(case,'a',case.query_time).any())
        np.testing.assert_array_equal(render_recovered(case,'a',case.query_time),case.truth.render(case.query_time))
        self.assertEqual(case.source_drawing_ids,('a','a','a'))

    def test_next_art_covers_entry_but_requires_whole_layer_change(self):
        case = self.cases['next_drawing_fallback']
        self.assertEqual(visible_unknown(case,'a',case.query_time).sum(),12)
        self.assertFalse(visible_unknown(case,'b',case.query_time).any())
        self.assertEqual(case.query_expected_drawing,'b')
        np.testing.assert_array_equal(render_recovered(case,'b',case.query_time),case.truth.render(case.query_time,'b'))
        # Previously visible columns differ too: replacing only the new strip
        # would create a third, unsupported hybrid drawing.
        self.assertFalse(np.array_equal(case.drawings['a'].premultiplied[:,:2],
                                       case.drawings['b'].premultiplied[:,:2]))

    def test_neither_drawing_can_fill_the_visible_strip(self):
        case = self.cases['neither_supported']
        self.assertEqual(visible_unknown(case,'a',case.query_time).sum(),12)
        self.assertEqual(visible_unknown(case,'b',case.query_time).sum(),12)
        self.assertIsNone(case.query_expected_drawing)
        self.assertEqual(case.query_expected_action,'unknown')

    def test_foreground_occlusion_is_not_viewport_clipping_or_transparency(self):
        case = self.cases['neither_supported']
        observation = case.observations[1]
        self.assertEqual(observation.canonical_in_view.sum(),36)
        self.assertEqual(observation.canonical_visible.sum(),12)
        occluded = observation.canonical_in_view & ~observation.canonical_visible
        clipped = ~observation.canonical_in_view
        self.assertEqual(occluded.sum(),24)
        self.assertEqual(clipped.sum(),24)
        self.assertFalse(case.drawings['b'].supported[occluded|clipped].any())

    def test_current_occluder_can_hide_unknown_pixels_without_filling_them(self):
        case = self.cases['occluder_hides_unknown']
        context = case.truth.layers_at(case.query_time)
        in_view = _paste(np.ones(case.local_shape,bool),context.local_to_screen,case.screen_shape)
        support = _paste(case.drawings['a'].supported,context.local_to_screen,case.screen_shape)
        self.assertEqual((in_view&~support).sum(),12)
        self.assertFalse(visible_unknown(case,'a',case.query_time).any())
        self.assertEqual(case.drawings['a'].supported.sum(),12)
        np.testing.assert_array_equal(render_recovered(case,'a',case.query_time),case.truth.render(case.query_time))

    def test_every_original_anchor_is_exact_with_its_original_drawing(self):
        for case in self.cases.values():
            for index in case.source_ids:
                time, identity = index/case.source_fps, case.drawing_id_at_source(index)
                self.assertFalse(visible_unknown(case,identity,time).any())
                np.testing.assert_array_equal(render_recovered(case,identity,time),case.source_observation(index).image)
                self.assertEqual(case.truth.drawing_id_at(time),identity)
        case = self.cases['next_drawing_fallback']
        self.assertFalse(np.array_equal(render_recovered(case,'b',0),case.source_observation(0).image))

    def test_support_is_exact_crop_union_and_unknown_storage_stays_zero(self):
        for case in self.cases.values():
            for identity,drawing in case.drawings.items():
                union = np.logical_or.reduce([o.canonical_visible for o in case.observations if o.drawing_id==identity])
                np.testing.assert_array_equal(drawing.supported,union)
                self.assertTrue((drawing.alpha[~union]==0).all())
                self.assertTrue((drawing.premultiplied[~union]==0).all())
                self.assertFalse(drawing.premultiplied.flags.writeable)
                self.assertFalse(drawing.supported.flags.writeable)
            self.assertFalse(case.source_matrices.flags.writeable)
            self.assertFalse(case.observations[0].image.flags.writeable)

    def test_declared_query_geometry_and_invalid_times(self):
        for case in self.cases.values():
            np.testing.assert_array_equal(case.truth.local_to_screen(case.query_time)[:2,2],[16,3])
            for index in (-1,3,True,.5):
                with self.assertRaises(ValueError):
                    case.source_observation(index)
            for time in (-.01,.1,np.nan):
                with self.assertRaises(ValueError):
                    case.truth.render(time)


if __name__=='__main__':
    unittest.main()
