"""Finite-graph oracles and explicit thin-art/ambiguous-null countercontrols."""
from dataclasses import replace
from itertools import product
import json
import unittest

import numpy as np

from cadence.endpoint_complexity_prior import fit_endpoint_complexity_prior
from cadence.inverse_drawing import InverseDrawing
from cadence.null_domain_graph import fit_null_domain_graph
from cadence.occupancy_graph import OccupancyConfig
from eval.test_endpoint_complexity_prior import conditioned


def small_case(alpha=None, *, active_center=True):
    a = np.array([[0., 1., 0.]]) if alpha is None else np.asarray(alpha, float)
    shape = a.shape
    supported = np.ones(shape, bool)
    state = np.where(a == 0, 0, np.where(a == 1, 1, 2)).astype(np.int8)
    incoming = InverseDrawing('a', np.repeat((80*a)[..., None], 3, axis=-1).astype(np.float32),
        a.astype(np.float32), supported, np.full(shape, 8, np.int32), np.ones(shape), True,
        {'solver': {'converged': True}, 'global_observability': {'status': 'full_rank'}})
    endpoint = np.zeros((*shape, 2))
    endpoint[..., 0] = np.where(a == 0, 0., 1.)
    endpoint[..., 1] = np.where(a == 1, 0., 10.)
    if not active_center:
        endpoint[0, 1, 1] = 1.
    caps = np.full((*shape, 2), .25)
    allowed = endpoint <= caps
    active = allowed.any(axis=-1)
    diagnostics = dict(unary=endpoint.copy(), admissible=allowed, active=active,
        endpoint_sse=endpoint, continuous_sse=np.zeros(shape), effective_endpoint_allowance=caps,
        arithmetic_allowance=np.zeros(shape))
    for axis, name in enumerate(('horizontal', 'vertical')):
        s = (shape[0], max(0, shape[1]-1)) if axis == 0 else (max(0, shape[0]-1), shape[1])
        both = active[:, :-1] & active[:, 1:] if axis == 0 else active[:-1] & active[1:]
        diagnostics[name+'_pair_sse'] = np.zeros(s)
        diagnostics[name+'_noise_energy_sum'] = np.full(s, 8.)
        diagnostics[name+'_joint_views'] = np.full(s, 8, np.int32)
        diagnostics[name+'_weight'] = np.where(both, 2., 0.)
    candidate = a > 0
    return dict(incoming_drawing=incoming, incoming_state=state, original_diagnostics=diagnostics,
        empirical_caps=np.full(shape, 2.), available=np.ones(shape, bool), candidate_mask=candidate)


class NullDomainGraphTests(unittest.TestCase):
    def test_new_null_domain_can_change_only_to_zero_with_original_costs_and_caps(self):
        inputs = small_case()
        before = {name: value.copy() for name, value in inputs['original_diagnostics'].items()}
        actual = fit_null_domain_graph(**inputs)
        np.testing.assert_array_equal(actual.state, [[0, 0, 0]])
        np.testing.assert_array_equal(actual.drawing.alpha, 0.)
        np.testing.assert_array_equal(actual.drawing.premultiplied, 0.)
        np.testing.assert_array_equal(actual.diagnostics['control_state'], [[0, 1, 0]])
        self.assertEqual(actual.report['changed_pixels'], 1)
        self.assertEqual(actual.report['newly_admitted_null_pixels'], 1)
        self.assertEqual(actual.report['graph_control_energy'], 4.)
        self.assertEqual(actual.report['graph_expanded_energy'], 1.)
        self.assertEqual(actual.report['changed_null_source_cost'], 1.)
        self.assertEqual(actual.report['archived_changed_source_cost_increase'], 1.)
        for name, expected in before.items():
            np.testing.assert_array_equal(inputs['original_diagnostics'][name], expected)
        for name in ('supported', 'observation_count', 'information_ratio'):
            self.assertIs(getattr(actual.drawing, name), getattr(inputs['incoming_drawing'], name))
        self.assertFalse(actual.drawing.alpha.flags.writeable)
        self.assertFalse(actual.report['opacity_certainty_claimed'])
        self.assertFalse(actual.report['matched_control_validation_checked_here'])
        json.dumps(actual.report, allow_nan=False)

    def test_new_active_continuous_candidate_is_explicitly_null_only_and_bonds_restore(self):
        inputs = small_case([[0., .35, 0.]], active_center=False)
        actual = fit_null_domain_graph(**inputs)
        np.testing.assert_array_equal(actual.diagnostics['control_state'], [[0, 2, 0]])
        np.testing.assert_array_equal(actual.diagnostics['expanded_admissible'][0, 1], [True, False])
        np.testing.assert_array_equal(actual.diagnostics['control_horizontal_weight'], 0.)
        np.testing.assert_array_equal(actual.diagnostics['expanded_horizontal_weight'], 2.)
        self.assertEqual(actual.drawing.alpha[0, 1], 0.)
        self.assertTrue(any('forced null' in text for text in actual.report['limitations']))

    def test_no_expansion_no_data_no_available_controls_and_no_candidates_are_identity(self):
        variants = [dict(empirical_caps=np.full((1, 3), .25)),
            dict(available=np.zeros((1, 3), bool), empirical_caps=np.full((1, 3), np.nan)),
            dict(candidate_mask=np.zeros((1, 3), bool))]
        for changes in variants:
            inputs = small_case()
            inputs.update(changes)
            actual = fit_null_domain_graph(**inputs)
            self.assertIs(actual.drawing, inputs['incoming_drawing'])
            self.assertIs(actual.state, inputs['incoming_state'])
            self.assertEqual(actual.report['graph_cuts_run'], 0)
        inputs = small_case()
        incoming = inputs['incoming_drawing']
        supported, counts = incoming.supported.copy(), incoming.observation_count.copy()
        supported[0, 1], counts[0, 1] = False, 0
        inputs['incoming_drawing'] = replace(incoming, supported=supported, observation_count=counts)
        original = inputs['original_diagnostics']
        original['active'][0, 1], original['admissible'][0, 1] = False, False
        original['horizontal_weight'][:] = 0
        original['horizontal_joint_views'][:] = 0
        actual = fit_null_domain_graph(**inputs)
        self.assertIs(actual.drawing, inputs['incoming_drawing'])
        self.assertEqual(actual.report['changed_pixels'], 0)

    def test_state3_exact_zero_and_noncandidate_art_are_immutable(self):
        for protected in ('state3', 'noncandidate'):
            inputs = small_case([[0., .4, 1., 0., 1.]])
            inputs['candidate_mask'][:] = True
            if protected == 'state3':
                inputs['incoming_state'][0, 1:3] = 3
            else:
                inputs['candidate_mask'][0, 1:3] = False
            actual = fit_null_domain_graph(**inputs)
            np.testing.assert_array_equal(actual.drawing.alpha[0, :4], inputs['incoming_drawing'].alpha[0, :4])
            np.testing.assert_array_equal(actual.drawing.premultiplied[0, :4], inputs['incoming_drawing'].premultiplied[0, :4])
            np.testing.assert_array_equal(actual.state[0, :4], inputs['incoming_state'][0, :4])
            self.assertFalse(actual.diagnostics['expanded_admissible'][0, 1].any())

    def test_boundary_reinterpretation_alone_cannot_change_an_incoming_pixel(self):
        inputs = small_case([[0., 1., 0., 1., 0.]])
        original = inputs['original_diagnostics']
        original['admissible'][0, 1, 0] = True
        original['effective_endpoint_allowance'][0, 1, 0] = 2.
        actual = fit_null_domain_graph(**inputs)
        self.assertEqual(actual.diagnostics['control_state'][0, 1], 0)
        self.assertEqual(actual.diagnostics['expanded_state'][0, 1], 0)
        self.assertEqual(actual.state[0, 1], 1)
        self.assertEqual(actual.drawing.alpha[0, 1], 1.)
        self.assertEqual(actual.state[0, 3], 0)
        self.assertEqual(actual.report['changed_pixels'], 1)
        self.assertEqual(actual.report['control_cut_difference_from_incoming_endpoint_state'], 1)

    def test_expanded_graph_can_keep_opaque_and_never_paint_a_different_color(self):
        inputs = small_case()
        original = inputs['original_diagnostics']
        original['horizontal_noise_energy_sum'][:] = .08
        original['horizontal_weight'][:] = .02
        actual = fit_null_domain_graph(**inputs)
        self.assertEqual(actual.report['newly_admitted_null_pixels'], 1)
        self.assertEqual(actual.report['graph_cuts_run'], 2)
        self.assertEqual(actual.report['changed_pixels'], 0)
        self.assertIs(actual.drawing, inputs['incoming_drawing'])
        self.assertIs(actual.state, inputs['incoming_state'])

    def test_both_graph_energies_match_exhaustive_physical_endpoint_assignments(self):
        inputs = small_case([[0., 1., .35], [0., 1., 0.]])
        actual = fit_null_domain_graph(**inputs)
        unary = inputs['original_diagnostics']['unary']
        for name in ('control', 'expanded'):
            allowed = actual.diagnostics[name+'_admissible']
            nodes = list(zip(*np.nonzero(allowed.any(axis=-1))))
            minimum = np.inf
            for choices in product([0, 1], repeat=len(nodes)):
                labels = np.zeros(allowed.shape[:2], np.int8)
                if not all(allowed[p][choice] for p, choice in zip(nodes, choices)):
                    continue
                for p, choice in zip(nodes, choices):
                    labels[p] = choice
                energy = sum(unary[p][choice] for p, choice in zip(nodes, choices))
                energy += np.sum(actual.diagnostics[name+'_horizontal_weight']*(labels[:, :-1] != labels[:, 1:]))
                energy += np.sum(actual.diagnostics[name+'_vertical_weight']*(labels[:-1] != labels[1:]))
                minimum = min(minimum, energy)
            self.assertAlmostEqual(actual.report[name+'_solver']['total_energy'], minimum, places=12)
        changed = actual.diagnostics['changed']
        self.assertTrue((actual.diagnostics['null_gain'][changed]
            <= actual.diagnostics['effective_null_cap'][changed]
            + inputs['original_diagnostics']['arithmetic_allowance'][changed]).all())

    def test_real_strong_one_pixel_and_fractional_aa_exceed_fixed_empirical_caps(self):
        alpha = np.zeros((3, 5))
        alpha[1, 1], alpha[1, 2] = 1., .35
        old = fit_endpoint_complexity_prior(conditioned(alpha, np.full((3, 5, 3), 20.),
            np.linspace(40, 180, 8), energy=.01))
        actual = fit_null_domain_graph(old.drawing, old.state, old.diagnostics,
            np.full(alpha.shape, 10.), np.ones(alpha.shape, bool), np.ones(alpha.shape, bool))
        self.assertIs(actual.drawing, old.drawing)
        self.assertEqual(actual.drawing.alpha[1, 1], 1.)
        self.assertAlmostEqual(float(actual.drawing.alpha[1, 2]), .35, places=6)
        self.assertTrue((actual.diagnostics['null_gain'][1, 1:3] > 10.).all())

    def test_weak_genuine_fractional_art_can_be_erased_without_a_false_confidence_claim(self):
        alpha = np.zeros((3, 3))
        alpha[1, 1] = .01
        old = fit_endpoint_complexity_prior(conditioned(alpha, np.full((3, 3, 3), 120.),
            np.linspace(40, 180, 8), energy=.01))
        self.assertGreater(old.drawing.alpha[1, 1], 0.)
        self.assertEqual(old.state[1, 1], 2)
        actual = fit_null_domain_graph(old.drawing, old.state, old.diagnostics,
            np.full(alpha.shape, 10.), np.ones(alpha.shape, bool), np.ones(alpha.shape, bool))
        self.assertEqual(actual.drawing.alpha[1, 1], 0.)
        self.assertFalse(actual.report['opacity_certainty_claimed'])
        self.assertTrue(any('genuine artwork may be erased' in text for text in actual.report['limitations']))

    def test_changed_config_weights_invalid_controls_and_physical_arrays_rejected(self):
        for replacement in (dict(empirical_caps=np.full((1, 3), -1.)),
                            dict(available=np.ones((1, 3), int)),
                            dict(incoming_state=np.full((1, 3), 4, int)),
                            dict(incoming_state=np.zeros((1, 3), int))):
            inputs = small_case()
            inputs.update(replacement)
            with self.assertRaises(ValueError):
                fit_null_domain_graph(**inputs)
        inputs = small_case()
        with self.assertRaises(ValueError):
            fit_null_domain_graph(**inputs, config=OccupancyConfig(boundary_energy_factor=.5))
        inputs['original_diagnostics']['horizontal_weight'][0, 0] += .01
        with self.assertRaises(ValueError):
            fit_null_domain_graph(**inputs)

    def test_input_arrays_and_source_cap_fingerprints_are_preserved_and_specific(self):
        inputs = small_case()
        incoming = inputs['incoming_drawing']
        copies = {name: getattr(incoming, name).copy() for name in
            ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio')}
        source_caps = inputs['empirical_caps'].copy()
        source_state = inputs['incoming_state'].copy()
        source_candidates = inputs['candidate_mask'].copy()
        original_report = incoming.report.copy()
        first = fit_null_domain_graph(**inputs)
        for name, expected in copies.items():
            np.testing.assert_array_equal(getattr(incoming, name), expected)
        np.testing.assert_array_equal(inputs['empirical_caps'], source_caps)
        np.testing.assert_array_equal(inputs['incoming_state'], source_state)
        np.testing.assert_array_equal(inputs['candidate_mask'], source_candidates)
        self.assertEqual(incoming.report, original_report)
        inputs['empirical_caps'][0, 1] = 3.
        second = fit_null_domain_graph(**inputs)
        changed_hashes = {name for name, value in first.report['input_sha256'].items()
            if second.report['input_sha256'][name] != value}
        self.assertEqual(changed_hashes, {'empirical_caps'})
        np.testing.assert_array_equal(first.drawing.alpha, second.drawing.alpha)
        self.assertFalse(first.report['mutable_opaque_domains_changed'])
        self.assertIn('mutable candidates only', first.report['opaque_domain_preservation_scope'])

    def test_mismatched_canvas_missing_diagnostics_and_impossible_pair_counts_rejected(self):
        changes = [dict(empirical_caps=np.zeros((3, 1))),
                   dict(candidate_mask=np.ones((1, 2), bool))]
        for replacement in changes:
            inputs = small_case()
            inputs.update(replacement)
            with self.assertRaises(ValueError):
                fit_null_domain_graph(**inputs)
        inputs = small_case()
        inputs['original_diagnostics'].pop('endpoint_sse')
        with self.assertRaises(ValueError):
            fit_null_domain_graph(**inputs)
        inputs = small_case()
        inputs['original_diagnostics']['horizontal_joint_views'][0, 0] = 9
        with self.assertRaises(ValueError):
            fit_null_domain_graph(**inputs)
        inputs = small_case()
        inputs['incoming_drawing'] = replace(inputs['incoming_drawing'], premultiplied=np.full((1, 3, 3), 300.))
        with self.assertRaises(ValueError):
            fit_null_domain_graph(**inputs)


if __name__ == '__main__':
    unittest.main()
