"""Direct source-RGB replay controls for native palette-cap audits."""
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.local_color_segment import fit_local_color_segment
from cadence.screen_grain_conditioning import ConditionedObservation
from eval.test_local_color_segment import edge_control
from probes.audit_v12_color_caps import check_caps, source_costs


class ColorCapsAuditTests(unittest.TestCase):
    def evidence(self):
        conditioned, observations, _, _ = edge_control()
        result = fit_local_color_segment(conditioned)
        accepted = result.diagnostics['reasons'] == result.report['reason_codes']['accepted']
        arrays = lambda drawing: {key: getattr(drawing, key) for key in
            ('alpha', 'premultiplied', 'observation_count')}
        packets = [ConditionedObservation(observation, np.zeros_like(observation.image),
            np.full(observation.image.shape[:2], .01), conditioned.stats['precision']) for observation in observations]
        candidate, independent = arrays(result.drawing), arrays(conditioned.baseline)
        evidence = source_costs(packets, accepted, candidate, independent, conditioned.stats['precision'])
        # Match this test's packet energy to the fitter's independently supplied
        # diagnostic allowance; no target alpha is used in replay.
        factor = result.report['config']['allowance_factor']
        evidence['energy'] = result.diagnostics['allowance'][accepted]/factor
        diagnostics = {('color_segment_'+key): value.copy() for key, value in
            result.diagnostics.items() if key in ('source_ceiling', 'emitted_source_cost')}
        return evidence, accepted, candidate, diagnostics, factor, packets, independent

    def test_direct_original_rgb_reproduces_accepted_native_cost_and_cap(self):
        evidence, accepted, candidate, diagnostics, factor, _, _ = self.evidence()
        report = check_caps(evidence, accepted, candidate, diagnostics, factor)
        self.assertEqual(report['accepted_pixels'], 1)
        self.assertEqual(report['source_cap_violations'], 0)
        self.assertLess(report['maximum_cost_replay_discrepancy'], 1e-7)

    def test_archived_cost_and_cap_corruption_are_rejected(self):
        for field in ('source_ceiling', 'emitted_source_cost'):
            with self.subTest(field=field):
                evidence, accepted, candidate, diagnostics, factor, _, _ = self.evidence()
                diagnostics['color_segment_'+field][accepted] += 1
                with self.assertRaises(ValueError):
                    check_caps(evidence, accepted, candidate, diagnostics, factor)

    def test_visibility_count_mismatch_rejected(self):
        evidence, accepted, candidate, diagnostics, factor, _, _ = self.evidence()
        evidence['count'][0] -= 1
        with self.assertRaisesRegex(ValueError, 'view count'):
            check_caps(evidence, accepted, candidate, diagnostics, factor)

    def test_packet_mean_is_subtracted_without_clipping(self):
        evidence, accepted, candidate, _, _, packets, independent = self.evidence()
        shifted = [SimpleNamespace(original=p.original, mean=np.full_like(p.mean, 500),
                                  noise_energy=p.noise_energy) for p in packets]
        actual = source_costs(shifted, accepted, candidate, independent, np.eye(3))
        yy, xx = np.nonzero(accepted)
        expected = np.zeros(len(xx))
        for packet in shifted:
            residual = candidate['premultiplied'][yy, xx].astype(float)+(1-candidate['alpha'][yy, xx].astype(float))[:, None]*packet.original.background[yy, xx]
            residual -= packet.original.image[yy, xx].astype(float)-500
            expected += np.sum(residual**2, axis=1)
        np.testing.assert_allclose(actual['costs']['candidate'], expected, rtol=1e-12)

    def test_offscreen_and_occluded_observations_are_excluded(self):
        accepted = np.ones((1, 3), bool)
        drawing = dict(alpha=np.ones((1, 3)), premultiplied=np.full((1, 3, 3), 10.))
        packets = []
        for dx in (-1, 1):
            transform = np.eye(3)
            transform[0, 2] = dx
            visible = np.array([[True, False, True]])
            observation = SimpleNamespace(local_to_screen=transform, unoccluded=visible,
                image=np.full((1, 3, 3), 8.), background=np.zeros((1, 3, 3)))
            packets.append(SimpleNamespace(original=observation, mean=np.zeros((1, 3, 3)),
                noise_energy=np.full((1, 3), .1)))
        result = source_costs(packets, accepted, drawing, drawing, np.eye(3))
        np.testing.assert_array_equal(result['count'], [0, 2, 0])
        np.testing.assert_array_equal(result['costs']['candidate'], [0, 24, 0])
        np.testing.assert_allclose(result['energy'], [0, .2, 0])


if __name__ == '__main__':
    unittest.main()
