import unittest

import numpy as np

from cadence.transfer_cels import TransferDrawing, extract_transfer
from probes.render_battle_layers import declared_layer_order, inferred_foreground_drawing, motion_fallbacks


class InferredTransferTests(unittest.TestCase):
    def fixture(self):
        shape = (8, 10)
        alpha = np.full(shape, .5, np.float32)
        alpha[0] = 1
        alpha[1] = 0
        source = np.full((*shape, 3), 80, np.float32)
        drawing, _ = extract_transfer(source, 1 - alpha, source * 0,
            np.zeros(shape, bool), np.ones(shape, bool))
        return drawing, alpha, np.full_like(source, 60), np.ones(shape, bool), np.zeros(shape, bool)

    def test_unknown_background_is_not_added_twice_in_color_control(self):
        drawing, alpha, colors, support, failed = self.fixture()
        candidate, report = inferred_foreground_drawing(drawing, alpha, colors, support, failed)
        self.assertEqual(float((drawing.offset + drawing.attenuation * 40)[3, 3, 0]), 100)
        self.assertEqual(float((candidate.offset + candidate.attenuation * 40)[3, 3, 0]), 80)
        self.assertFalse(candidate.known[3, 3])
        self.assertEqual(report['inferred_pixels_promoted_known'], 0)

    def test_known_opaque_and_transparent_pixels_are_not_changed(self):
        drawing, alpha, colors, support, failed = self.fixture()
        candidate, _ = inferred_foreground_drawing(drawing, alpha, colors, support, failed)
        np.testing.assert_array_equal(candidate.offset[:2], drawing.offset[:2])
        np.testing.assert_array_equal(candidate.attenuation, drawing.attenuation)
        np.testing.assert_array_equal(candidate.known, drawing.known)

    def test_known_soft_edge_is_not_replaced_by_inference(self):
        drawing, alpha, colors, support, failed = self.fixture()
        known = drawing.known.copy()
        known[4, 4] = True
        drawing = TransferDrawing(drawing.offset, drawing.attenuation, known=known)
        candidate, _ = inferred_foreground_drawing(drawing, alpha, colors, support, failed)
        np.testing.assert_array_equal(candidate.offset[4, 4], drawing.offset[4, 4])

    def test_failed_or_unsupported_estimate_is_not_used(self):
        drawing, alpha, colors, support, failed = self.fixture()
        support[3, 3] = False
        failed[4, 4] = True
        candidate, _ = inferred_foreground_drawing(drawing, alpha, colors, support, failed)
        np.testing.assert_array_equal(candidate.offset[3, 3], drawing.offset[3, 3])
        np.testing.assert_array_equal(candidate.offset[4, 4], drawing.offset[4, 4])

    def test_invalid_color_and_nonboolean_support_are_rejected(self):
        for malformed in ('nan', 'shape', 'support'):
            drawing, alpha, colors, support, failed = self.fixture()
            if malformed == 'nan':
                colors[3, 3] = np.nan
            elif malformed == 'shape':
                colors = colors[:2]
            else:
                support = support.astype(np.float32)
            with self.assertRaises(ValueError):
                inferred_foreground_drawing(drawing, alpha, colors, support, failed)

    def test_additional_characters_require_explicit_complete_depth_order(self):
        placement = dict(groups=[dict(name='rear'), dict(name='front')], depth_order=['rear', 'front'])
        self.assertEqual(declared_layer_order(placement), [0, 1])
        for order in [['rear'], ['rear', 'rear'], ['rear', 'missing']]:
            placement['depth_order'] = order
            with self.assertRaises(ValueError):
                declared_layer_order(placement)

    def test_unrecovered_frozen_character_is_rejected_without_explicit_opt_in(self):
        placement = dict(groups=[dict(name='rear', interval_provenance=['assumed_screen_reference'])])
        with self.assertRaisesRegex(ValueError, 'rear'):
            motion_fallbacks(placement)
        self.assertEqual(motion_fallbacks(placement, allow_static=True), ['rear'])

    def test_measured_zero_motion_is_not_confused_with_failed_estimation(self):
        placement = dict(groups=[dict(name='still', interval_provenance=['measured_local_reference'],
                                     positions_xy=[[0, 0], [0, 0]])])
        self.assertEqual(motion_fallbacks(placement), [])


if __name__ == '__main__':
    unittest.main()
