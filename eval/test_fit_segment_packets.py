"""Restricted source-packet compilation and native endpoint storage controls."""
import unittest

import numpy as np

from eval.test_segment_source_packets import inputs
from probes.fit_segment_packets import compile_packet, blend_segment_coefficients
from probes.joint_screen_gls import JointScreenGLS, ScreenNoiseModel
from probes.segment_screen_gls import compile_segments
from probes.segment_source_packets import extract_segment_sources


class FitSegmentPacketTests(unittest.TestCase):
    def test_compiled_packet_matches_full_absolute_joint_model(self):
        case, _, kwargs = inputs()
        packet = extract_segment_sources(case, **kwargs)
        arrays = packet['arrays']
        noise = ScreenNoiseModel(np.zeros(18), np.eye(18)+.1*np.ones((18, 18)))
        keys = tuple((identity, y, x) for identity in case.drawing_ids for y in range(2) for x in range(3))
        index = {key: position for position, key in enumerate(keys)}
        mapping = np.full_like(arrays['variable_ids'], -1)
        for screen, (sx, sy) in enumerate(arrays['screen_xy']):
            for column, (dx, dy) in enumerate(arrays['translations']):
                x, y = int(sx-dx), int(sy-dy)
                if 0 <= x < 3 and 0 <= y < 2:
                    mapping[screen, column] = index[(packet['drawing_ids'][column], y, x)]
        model = JointScreenGLS.from_sources(variable_keys=keys, screen_xy=arrays['screen_xy'],
            source_ids=arrays['source_ids'], drawing_ids=packet['drawing_ids'], variable_ids=mapping,
            original=arrays['original'], background=arrays['background'], visible=arrays['visible'],
            known_null=arrays['known_null'], noise=noise)
        endpoints = []
        for field in ('base', 'proposal'):
            endpoints.append(np.asarray([list(kwargs[field][identity]['premultiplied'][y, x]/255.)
                + [kwargs[field][identity]['alpha'][y, x]] for identity, y, x in keys], np.float64))
        # Normalize after float64 promotion, avoiding a separate binary32 division.
        for endpoint, field in zip(endpoints, ('base', 'proposal')):
            endpoint[:, :3] = np.asarray([kwargs[field][identity]['premultiplied'][y, x]
                for identity, y, x in keys], np.float64)/255
        direct = compile_segments(model, *endpoints, [index[key] for key in packet['variable_keys']])
        compiled = compile_packet(packet, noise)
        np.testing.assert_allclose(compiled.matrix.toarray(), direct.matrix.toarray(), rtol=0, atol=2e-12)
        np.testing.assert_allclose(compiled.linear, direct.linear, rtol=0, atol=2e-12)
        self.assertAlmostEqual(compiled.constant, direct.constant, places=10)
        point = np.array([.2, .8])
        np.testing.assert_allclose(compiled.objective_gradient(point)[1], direct.objective_gradient(point)[1],
            rtol=0, atol=2e-12)
        self.assertEqual(compiled.report['covered_original_rows'], packet['report']['counts']['visible_covered'])
        self.assertGreater(compiled.report['inactive_source_rows'], 0)

    def test_empty_clean_packet_has_no_optimization_or_coefficient_change(self):
        case, _, kwargs = inputs()
        for identity in case.drawing_ids:
            kwargs['selected'][identity][:] = False
            kwargs['proposal'][identity] = kwargs['base'][identity]
        packet = extract_segment_sources(case, **kwargs)
        compiled = compile_packet(packet, ScreenNoiseModel(np.zeros(18), np.eye(18)))
        self.assertEqual(compiled.solve()['status'], 'no_variables')
        result = blend_segment_coefficients(kwargs['base'], kwargs['proposal'], (), np.zeros(0))
        for identity in case.drawing_ids:
            self.assertIs(result[identity]['premultiplied'], kwargs['base'][identity]['premultiplied'])

    def test_partial_blend_preserves_other_coefficients_and_support_objects(self):
        case, _, kwargs = inputs()
        keys = (('a', 0, 1), ('b', 0, 1))
        result = blend_segment_coefficients(kwargs['base'], kwargs['proposal'], keys, np.array([.5, 0.]))
        np.testing.assert_array_equal(result['a']['premultiplied'][0, 1], [40.5]*3)
        self.assertEqual(result['a']['alpha'][0, 1], .75)
        self.assertIs(result['b']['alpha'], kwargs['base']['b']['alpha'])
        self.assertIs(result['a']['supported'], kwargs['base']['a']['supported'])
        self.assertEqual(kwargs['base']['a']['alpha'][0, 1], 1.)
        np.testing.assert_array_equal(result['a']['premultiplied'][~kwargs['selected']['a']],
                                      kwargs['base']['a']['premultiplied'][~kwargs['selected']['a']])

    def test_endpoint_copy_preserves_subnormal_and_signed_zero_bits(self):
        _, _, kwargs = inputs()
        tiny = np.nextafter(np.float32(0), np.float32(1))
        kwargs['base']['a']['premultiplied'][0, 1] = 255.
        kwargs['proposal']['a']['premultiplied'][0, 1] = tiny
        kwargs['base']['b']['premultiplied'][0, 1] = -0.
        result = blend_segment_coefficients(kwargs['base'], kwargs['proposal'],
            (('a', 0, 1), ('b', 0, 1)), np.array([1., 0.]))
        self.assertEqual(result['a']['premultiplied'].tobytes(), kwargs['proposal']['a']['premultiplied'].tobytes())
        self.assertEqual(result['b']['premultiplied'].tobytes(), kwargs['base']['b']['premultiplied'].tobytes())
        # Even float64 old+delta cannot represent this extreme endpoint exactly.
        old = kwargs['base']['a']['premultiplied'][0, 1].astype(np.float64)
        new = kwargs['proposal']['a']['premultiplied'][0, 1].astype(np.float64)
        self.assertFalse(np.array_equal((old+(new-old)).astype(np.float32), new.astype(np.float32)))

    def test_invalid_weights_and_duplicate_keys_fail(self):
        _, _, kwargs = inputs()
        keys = (('a', 0, 1), ('b', 0, 1))
        for weights in ([0, 2], [np.nan, 0], [True, False], [0], [0, -1]):
            with self.assertRaises(ValueError):
                blend_segment_coefficients(kwargs['base'], kwargs['proposal'], keys, np.asarray(weights))
        with self.assertRaises(ValueError):
            blend_segment_coefficients(kwargs['base'], kwargs['proposal'], (keys[0], keys[0]), np.zeros(2))

    def test_compiler_rejects_missing_original_row_count_or_noise_times(self):
        case, _, kwargs = inputs()
        packet = extract_segment_sources(case, **kwargs)
        with self.assertRaisesRegex(ValueError, 'original times'):
            compile_packet(packet, ScreenNoiseModel(np.zeros(15), np.eye(15)))
        packet['report']['counts']['visible_covered'] += 1
        with self.assertRaisesRegex(ValueError, 'omitted covered'):
            compile_packet(packet, ScreenNoiseModel(np.zeros(18), np.eye(18)))


if __name__ == '__main__':
    unittest.main()
