"""HD entrance selector integration using supplied RGBA, not RGB recovery.

The original fixture artwork is evaluation-only. Selector input is restricted
to the two adjacent, individually cropped source layers and supplied geometry.
"""
from fractions import Fraction
import unittest

import numpy as np

from cadence.viewport_exposure import select_viewport_exposure
from eval.hd_entry_fixture import SOURCE_LAYER_PROVENANCE, make_hd_entry_case
from probes.probe_hd_drawing import composite_drawing, sample_track


def independent_reference(case, identity, matrix, context):
    """Direct integer placement of evaluation artwork, not a selected crop."""
    height, width = case.screen_shape
    yy, xx = np.indices(case.screen_shape)
    local_x, local_y = xx-int(matrix[0,2]), yy-int(matrix[1,2])
    inside = ((local_x >= 0) & (local_x < case.local_shape[1])
              & (local_y >= 0) & (local_y < case.local_shape[0]))
    pixels = np.zeros((height,width,3), np.float32)
    alpha = np.zeros((height,width), np.float32)
    pixels[inside] = case.truth.premultiplied[identity][local_y[inside],local_x[inside]]
    alpha[inside] = case.truth.alpha[identity][local_y[inside],local_x[inside]]
    under = pixels+(1-alpha[...,None])*context.background
    return context.occluder_premultiplied+(1-context.occluder_alpha[...,None])*under


class HDEntryExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {shape: make_hd_entry_case(screen_shape=shape)
                     for shape in ((108,192),(216,384))}

    def metadata(self, case):
        matrices = np.stack([case.source_local_to_screen(index) for index in case.source_ids])
        identities = tuple(case.drawing_id_at_source(index) for index in case.source_ids)
        crops = {index: case.source_layer_crop(index) for index in case.source_ids}
        return matrices, identities, crops

    def entrance_trace(self, case):
        matrices, identities, crops = self.metadata(case)
        previous_interval, prefer_following = None, False
        records = []
        for output_index in range(61):
            position = Fraction(output_index,60)*24
            lower = position.numerator//position.denominator
            upper = min(lower+1,48)
            track = sample_track(matrices,identities,output_index)
            self.assertEqual(track.source_index,lower)
            if lower != previous_interval:
                prefer_following = False
            passed_latch = prefer_following
            source_anchor = position.denominator == 1
            context = case.truth.layers_at(float(Fraction(output_index,60)))
            decision = select_viewport_exposure(crops[lower],crops[upper],
                previous_transform=matrices[lower],query_transform=track.matrix,
                screen_shape=case.screen_shape,front_alpha=context.occluder_alpha,
                source_anchor=source_anchor,prefer_following=passed_latch)
            expected_object = crops[upper] if decision.used_following else crops[lower]
            self.assertIs(decision.drawing,expected_object)
            if lower != previous_interval:
                self.assertFalse(passed_latch)
            if source_anchor:
                self.assertIs(decision.drawing,crops[lower])
                self.assertEqual(decision.reason,'original_source_anchor')
            selected, known = composite_drawing(decision.drawing,track.matrix,context.background,
                context.occluder_premultiplied,context.occluder_alpha)
            self.assertTrue(known.all(),(case.screen_shape,output_index,decision.summary()))
            expected = independent_reference(case,expected_object.drawing_id,track.matrix,context)
            np.testing.assert_array_equal(selected,expected)
            held, held_known = composite_drawing(crops[lower],track.matrix,context.background,
                context.occluder_premultiplied,context.occluder_alpha)
            held_reference = independent_reference(case,crops[lower].drawing_id,track.matrix,context)
            records.append(dict(index=output_index,source_index=lower,source_anchor=source_anchor,
                previous_interval=previous_interval,passed_latch=passed_latch,decision=decision,
                held_unknown=int((~held_known).sum()),
                held_rgb_mismatch=bool(np.any(held != held_reference))))
            # The next crop may have the SAME art identity; used_following, not
            # art_advanced, controls whether that crop remains latched.
            prefer_following = decision.used_following
            previous_interval = lower
        return records

    def test_first_second_is_fully_supported_and_exact_for_whole_selected_art(self):
        for shape,case in self.cases.items():
            with self.subTest(shape=shape):
                records = self.entrance_trace(case)
                self.assertEqual(len(records),61)
                self.assertTrue(any(row['held_unknown'] > 0 for row in records))
                self.assertTrue(any(row['held_rgb_mismatch'] for row in records))
                for row in records:
                    if row['held_unknown']:
                        self.assertTrue(row['decision'].used_following)
                        self.assertEqual(row['decision'].following_unknown_pixels,0)
                if shape == (108,192):
                    advances = [row['index'] for row in records if row['decision'].art_advanced]
                    self.assertEqual(advances,[14,29,44,59])

    def test_latch_uses_crop_selection_and_resets_between_output_samples(self):
        records = self.entrance_trace(self.cases[(108,192)])
        first, second, boundary = records[1], records[2], records[3]
        self.assertTrue(first['decision'].used_following)
        self.assertFalse(first['decision'].art_advanced)
        self.assertTrue(second['passed_latch'])
        self.assertEqual(second['decision'].reason,'continued_following_exposure')
        self.assertNotEqual(boundary['source_index'],boundary['previous_interval'])
        self.assertFalse(boundary['source_anchor'])
        self.assertFalse(boundary['passed_latch'])
        self.assertFalse(boundary['decision'].used_following)
        self.assertEqual(boundary['decision'].reason,'held_complete')
        for previous,current in zip(records,records[1:]):
            expected = (previous['decision'].used_following
                        if current['source_index']==previous['source_index'] else False)
            self.assertEqual(current['passed_latch'],expected)

    def test_all_original_source_anchors_remain_exact_even_with_prior_latch(self):
        for shape,case in self.cases.items():
            matrices,identities,crops = self.metadata(case)
            for index in case.source_ids:
                # 120fps provides an exact rational output sample for every
                # 24fps source anchor, including those not present on a 60fps grid.
                track = sample_track(matrices,identities,index*5,output_rate=120)
                self.assertEqual(track.source_index,index)
                np.testing.assert_array_equal(track.matrix,matrices[index])
                context = case.truth.layers_at(float(Fraction(index,24)))
                decision = select_viewport_exposure(crops[index],crops[min(index+1,48)],
                    previous_transform=matrices[index],query_transform=track.matrix,
                    screen_shape=shape,front_alpha=context.occluder_alpha,
                    source_anchor=True,prefer_following=True)
                self.assertIs(decision.drawing,crops[index])
                self.assertFalse(decision.used_following)
                self.assertFalse(decision.art_advanced)
                selected,known = composite_drawing(decision.drawing,track.matrix,context.background,
                    context.occluder_premultiplied,context.occluder_alpha)
                self.assertTrue(known.all())
                np.testing.assert_array_equal(selected,case.source_observation(index).image)

    def test_later_foreground_disocclusion_is_not_misclassified_as_viewport_entry(self):
        case = self.cases[(108,192)]
        matrices,identities,crops = self.metadata(case)
        for output_index in (96,97):
            track = sample_track(matrices,identities,output_index)
            lower = track.source_index
            context = case.truth.layers_at(output_index/60)
            previous,following = crops[lower],crops[lower+1]
            self.assertGreater(previous.report['front_occluded_pixels'],0)
            self.assertEqual(previous.report['offscreen_pixels'],0)
            decision = select_viewport_exposure(previous,following,
                previous_transform=matrices[lower],query_transform=track.matrix,
                screen_shape=case.screen_shape,front_alpha=context.occluder_alpha)
            self.assertEqual(decision.reason,'held_nonviewport_unknown')
            self.assertEqual(decision.crop_missing_pixels,0)
            self.assertGreater(decision.previous_unknown_pixels,0)
            self.assertFalse(decision.used_following)
            self.assertIs(decision.drawing,previous)
            selected,known = composite_drawing(decision.drawing,track.matrix,context.background,
                context.occluder_premultiplied,context.occluder_alpha)
            self.assertEqual((~known).sum(),decision.previous_unknown_pixels)
            expected = independent_reference(case,previous.drawing_id,track.matrix,context)
            np.testing.assert_array_equal(selected[known],expected[known])
            if output_index == 97:
                self.assertEqual(decision.following_unknown_pixels,0)
                self.assertEqual(decision.previous_unknown_pixels,118)

    def test_component_input_does_not_claim_rgb_recovery(self):
        case = self.cases[(108,192)]
        crop = case.source_layer_crop(12)
        self.assertEqual(crop.report['provenance'],SOURCE_LAYER_PROVENANCE)
        self.assertFalse(crop.report['solver']['converged'])
        self.assertEqual(crop.report['global_observability']['status'],'not_assessed_supplied_rgba')
        self.assertFalse(crop.information_ratio.any())


if __name__=='__main__':
    unittest.main()
