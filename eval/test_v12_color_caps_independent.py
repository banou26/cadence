"""Independent packet-energy and full-channel-metric cap-audit controls."""
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.local_color_segment import fit_local_color_segment
from eval.test_local_color_segment import edge_control
from probes.audit_v12_color_caps import check_caps, source_costs


class IndependentColorCapsTests(unittest.TestCase):
    def test_packet_energy_reaches_original_cap_without_fitter_derived_replacement(self):
        conditioned, observations, _, _ = edge_control(energy=.3)
        result = fit_local_color_segment(conditioned)
        accepted = result.diagnostics['reasons'] == result.report['reason_codes']['accepted']
        arrays = lambda drawing: {name: getattr(drawing, name) for name in
            ('alpha', 'premultiplied', 'observation_count')}
        packets = [SimpleNamespace(original=observation, mean=np.zeros_like(observation.image),
            noise_energy=np.full(observation.image.shape[:2], .3)) for observation in observations]
        evidence = source_costs(packets, accepted, arrays(result.drawing), arrays(conditioned.baseline), conditioned.stats['precision'])
        np.testing.assert_allclose(evidence['energy'], 12*.3, rtol=1e-15)
        diagnostics = {'color_segment_'+name: result.diagnostics[name] for name in
            ('source_ceiling', 'emitted_source_cost')}
        report = check_caps(evidence, accepted, arrays(result.drawing), diagnostics, .25)
        self.assertEqual(report['accepted_pixels'], 1)
        self.assertLess(report['maximum_cap_replay_discrepancy'], 1e-7)
        # Changing just the supplied packet energy must invalidate the old cap.
        for packet in packets:
            packet.noise_energy = np.full_like(packet.noise_energy, .4)
        changed = source_costs(packets, accepted, arrays(result.drawing), arrays(conditioned.baseline), conditioned.stats['precision'])
        with self.assertRaisesRegex(ValueError, 'baseline and noise allowance'):
            check_caps(changed, accepted, arrays(result.drawing), diagnostics, .25)

    def test_full_offdiagonal_precision_and_signed_correction_match_scalar_replay(self):
        accepted = np.array([[True, False], [False, True]])
        candidate = dict(alpha=np.array([[.3, 0], [0, .8]]),
            premultiplied=np.array([[[10., 30., 70.], [0., 0., 0.]], [[0., 0., 0.], [40., 110., 180.]]]))
        independent = dict(alpha=np.zeros((2, 2)), premultiplied=np.zeros((2, 2, 3)))
        w = np.array([[2., -.4, .2], [-.4, 1., .3], [.2, .3, 1.5]])
        packets = []
        for i in range(3):
            observation = SimpleNamespace(local_to_screen=np.eye(3), unoccluded=np.ones((2, 2), bool),
                image=np.full((2, 2, 3), 20.+i), background=np.full((2, 2, 3), 80.-i))
            packets.append(SimpleNamespace(original=observation, mean=np.full((2, 2, 3), 40.+i),
                noise_energy=np.full((2, 2), .1*(i+1))))
        actual = source_costs(packets, accepted, candidate, independent, w)
        for name, drawing in (('candidate', candidate), ('independent', independent)):
            expected = []
            for y, x in ((0, 0), (1, 1)):
                total = 0.
                for packet in packets:
                    residual = drawing['premultiplied'][y, x]+(1-drawing['alpha'][y, x])*packet.original.background[y, x]
                    residual -= packet.original.image[y, x]-packet.mean[y, x]
                    total += sum(residual[j]*w[j, k]*residual[k] for j in range(3) for k in range(3))
                expected.append(total)
            np.testing.assert_allclose(actual['costs'][name], expected, rtol=1e-15)
        np.testing.assert_array_equal(actual['count'], [3, 3])
        np.testing.assert_allclose(actual['energy'], [.6, .6], rtol=1e-15)

    def test_consistent_archived_cost_still_rejects_actual_cap_violation(self):
        evidence = dict(costs=dict(candidate=np.array([2.]), independent=np.array([0.])),
            energy=np.array([4.]), count=np.array([3]))
        accepted = np.ones((1, 1), bool)
        diagnostics = dict(color_segment_source_ceiling=np.array([[1.]]),
            color_segment_emitted_source_cost=np.array([[2.]]))
        with self.assertRaisesRegex(ValueError, 'exceeds original source cap'):
            check_caps(evidence, accepted, dict(observation_count=np.array([[3]])), diagnostics, .25)


if __name__ == '__main__':
    unittest.main()
