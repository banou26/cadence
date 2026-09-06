"""Exact-endpoint preservation without a near-endpoint threshold or alpha repair."""
from copy import deepcopy
import json
import unittest

import numpy as np

from cadence.endpoint_preserving_color import constrain_color_updates


def inputs():
    alpha = np.array([[1., -0., 1., 0., .6, 1., 1., 0., .7]], np.float32)
    incoming = dict(alpha=alpha, premultiplied=alpha[..., None]*np.array([25., 70., 140.], np.float32),
        supported=np.ones(alpha.shape, bool), observation_count=np.full(alpha.shape, 12, np.int64),
        information_ratio=np.full(alpha.shape, .05, np.float64))
    state = np.array([[1, 0, 1, 0, 2, 1, 1, 0, 2]], np.int8)
    proposal = deepcopy(incoming)
    proposal['alpha'][:] = [.998, .002, .4, .4, .3, .998, 1., 0., .7]
    proposal['premultiplied'][:] = proposal['alpha'][..., None]*np.array([35., 80., 150.])
    proposal['premultiplied'][0, -1] = incoming['premultiplied'][0, -1]
    accepted = np.array([[True]*8+[False]])
    diagnostics = dict(state=np.where(accepted, 3, state).astype(np.int8),
        color_segment_accepted=accepted, color_segment_reasons=np.where(accepted, 9, 1).astype(np.uint8),
        color_segment_alpha_interval=np.array([[[.99, 1.], [0., .02], [.35, .45], [.35, .45],
            [.2, .7], [.997, .999], [1., 1.], [0., 0.], [np.nan, np.nan]]]),
        color_segment_source_ceiling=np.full(alpha.shape, 1.),
        color_segment_emitted_source_cost=np.full(alpha.shape, .2),
        color_segment_changed=(proposal['alpha'] != alpha) | np.any(proposal['premultiplied'] != incoming['premultiplied'], axis=-1),
        color_segment_donor_metric_radius=np.arange(alpha.size, dtype=float).reshape(alpha.shape))
    summary = dict(config={'radius': 3}, accepted_pixels=8, changed_pixels=7,
        accepted=[dict(index=i, donors=[(i+1) % 9], bridge=None) for i in range(8)],
        reason_codes=dict(null_compatible=1, accepted=9, zero_noise_bypass=11),
        reason_counts=dict(null_compatible=1, accepted=8, zero_noise_bypass=0),
        donor_uncertainty_geometry='original source-derived test metadata')
    return incoming, state, proposal, diagnostics, summary


class EndpointPreservingColorTests(unittest.TestCase):
    def test_closed_endpoint_intervals_restore_alpha_color_and_state_together(self):
        incoming, state, proposal, diagnostics, summary = inputs()
        arrays, diag, report = constrain_color_updates(incoming, state, proposal, diagnostics, summary)
        preserve = np.array([[True, True, False, False, False, False, True, True, False]])
        np.testing.assert_array_equal(diag['color_segment_endpoint_preserved'], preserve)
        for name in ('alpha', 'premultiplied'):
            self.assertEqual(arrays[name][preserve].tobytes(), incoming[name][preserve].tobytes())
            self.assertEqual(arrays[name][~preserve].tobytes(), proposal[name][~preserve].tobytes())
        self.assertEqual(diag['state'][preserve].tobytes(), state[preserve].tobytes())
        self.assertEqual(diag['state'][~preserve].tobytes(), diagnostics['state'][~preserve].tobytes())
        self.assertEqual(report['endpoint_preservation']['epsilon'], 0)
        self.assertFalse(report['endpoint_preservation']['source_caps_relaxed'])

    def test_fractional_outside_endpoints_and_incoming_continuous_are_not_preserved(self):
        incoming, state, proposal, diagnostics, summary = inputs()
        arrays, diag, _ = constrain_color_updates(incoming, state, proposal, diagnostics, summary)
        for index in (2, 3, 4, 5):
            self.assertTrue(diag['color_segment_accepted'][0, index])
            self.assertEqual(arrays['alpha'][0, index], proposal['alpha'][0, index])
        self.assertEqual(arrays['alpha'][0, 5], np.float32(.998))
        # Incoming .6 is inside [.2,.7], but is not an exact endpoint.
        self.assertEqual(arrays['alpha'][0, 4], np.float32(.3))

    def test_nearest_float_below_one_is_outside_without_epsilon(self):
        values = list(inputs())
        values[3]['color_segment_alpha_interval'][0, 0, 1] = np.nextafter(1., 0.)
        arrays, diagnostics, _ = constrain_color_updates(*values)
        self.assertTrue(diagnostics['color_segment_accepted'][0, 0])
        self.assertEqual(arrays['alpha'][0, 0], np.float32(.998))

    def test_reasons_records_counts_and_prior_donor_maps_remain_coherent(self):
        values = inputs()
        _, diagnostics, summary = constrain_color_updates(*values)
        self.assertEqual(summary['reason_codes']['endpoint_compatible_abstention'], 12)
        self.assertEqual(summary['reason_counts']['endpoint_compatible_abstention'], 4)
        self.assertEqual(summary['accepted_pixels'], 4)
        self.assertEqual([r['index'] for r in summary['accepted']], [2, 3, 4, 5])
        self.assertEqual([r['index'] for r in summary['endpoint_compatible_abstentions']], [0, 1, 6, 7])
        for name in ('color_segment_alpha_interval', 'color_segment_source_ceiling',
                     'color_segment_emitted_source_cost', 'color_segment_donor_metric_radius'):
            self.assertEqual(diagnostics[name].tobytes(), values[3][name].tobytes())
        np.testing.assert_array_equal(diagnostics['color_segment_accepted'], diagnostics['color_segment_reasons'] == 9)
        self.assertTrue(np.all(diagnostics['state'][diagnostics['color_segment_accepted']] == 3))
        self.assertEqual(summary['config'], values[4]['config'])
        self.assertEqual(summary['donor_uncertainty_geometry'], values[4]['donor_uncertainty_geometry'])
        json.dumps(summary, allow_nan=False)

    def test_original_inputs_support_and_other_metadata_are_unchanged(self):
        values = inputs()
        originals = deepcopy(values)
        arrays, diagnostics, summary = constrain_color_updates(*values)
        for actual, before in zip(values[:4], originals[:4]):
            if isinstance(actual, dict):
                for key in actual:
                    self.assertEqual(actual[key].tobytes(), before[key].tobytes())
            else:
                self.assertEqual(actual.tobytes(), before.tobytes())
        self.assertEqual(values[4], originals[4])
        for key in ('supported', 'observation_count', 'information_ratio'):
            self.assertEqual(arrays[key].tobytes(), originals[0][key].tobytes())
        arrays['alpha'][:] = 0
        diagnostics['state'][:] = -1
        summary['config']['radius'] = 999
        self.assertEqual(values[0]['alpha'].tobytes(), originals[0]['alpha'].tobytes())
        self.assertEqual(values[3]['state'].tobytes(), originals[3]['state'].tobytes())
        self.assertEqual(values[4], originals[4])

    def test_malformed_intervals_and_invalid_source_caps_are_rejected(self):
        for pair in ((.8, .7), (-.01, 1.), (0., 1.01), (np.nan, 1.), (np.inf, np.inf), (np.nan, np.nan)):
            with self.subTest(pair=pair):
                values = list(inputs())
                values[3]['color_segment_alpha_interval'][0, 0] = pair
                with self.assertRaises(ValueError):
                    constrain_color_updates(*values)
        values = list(inputs())
        values[3]['color_segment_emitted_source_cost'][0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'source caps'):
            constrain_color_updates(*values)

    def test_acceptance_records_support_and_state_inconsistency_are_rejected(self):
        for mutation in ('record', 'reason', 'state', 'metadata', 'abstention', 'unsupported'):
            with self.subTest(mutation=mutation):
                values = list(inputs())
                if mutation == 'record':
                    values[4]['accepted'].pop()
                elif mutation == 'reason':
                    values[3]['color_segment_reasons'][0, 0] = 1
                elif mutation == 'state':
                    values[3]['state'][0, 0] = 2
                elif mutation == 'metadata':
                    values[2]['observation_count'][0, 0] += 1
                elif mutation == 'unsupported':
                    values[0]['supported'][0, 0] = values[2]['supported'][0, 0] = False
                else:
                    values[2]['alpha'][0, -1] = .9
                with self.assertRaises(ValueError):
                    constrain_color_updates(*values)

    def test_exact_unchanged_no_color_bypass(self):
        incoming, state, _, _, _ = inputs()
        arrays, diagnostics, summary = constrain_color_updates(incoming, state, deepcopy(incoming), {'state': state}, {})
        for key in incoming:
            self.assertEqual(arrays[key].tobytes(), incoming[key].tobytes())
        self.assertEqual(diagnostics['state'].tobytes(), state.tobytes())
        self.assertEqual(summary['endpoint_preservation']['original_accepted_pixels'], 0)
        self.assertEqual(summary['accepted_pixels'], 0)
        self.assertEqual(summary['changed_pixels'], 0)
        self.assertEqual(summary['accepted'], [])
        changed = deepcopy(incoming)
        changed['alpha'][0, 0] = .99
        with self.assertRaises(ValueError):
            constrain_color_updates(incoming, state, changed, {'state': state}, {})


if __name__ == '__main__':
    unittest.main()
