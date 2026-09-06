"""Audit rejection controls use tiny generated arrays, not native truth."""
import unittest

import numpy as np

from cadence.null_domain_graph import fit_null_domain_graph
from eval.test_null_domain_graph import small_case
from probes.audit_v14_graph_preservation import FIELDS, changed_bytes, equal_bytes, graph_audit


class GraphPreservationAuditTests(unittest.TestCase):
    def fixture(self):
        inputs = small_case()
        result = fit_null_domain_graph(**inputs)
        before = {name: getattr(inputs['incoming_drawing'], name) for name in FIELDS}
        after = {name: getattr(result.drawing, name) for name in FIELDS}
        incoming = dict(inputs['original_diagnostics'], state=inputs['incoming_state'])
        current = dict(incoming, **{'null_domain_'+name: value for name, value in result.diagnostics.items()})
        current['state'] = result.state
        return before, after, incoming, current, inputs['original_diagnostics'], result.report

    def test_valid_small_result_passes_full_structural_audit(self):
        report = graph_audit(*self.fixture())
        self.assertEqual(report['changed_pixels'], 1)
        self.assertTrue(report['emissions_null_only_and_domain_induced'])

    def test_signed_zero_changes_are_visible_to_the_byte_scope_check(self):
        a, b = np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32)
        b[0, 1] = -0.
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(equal_bytes(a, b))
        np.testing.assert_array_equal(changed_bytes(a, b, a.shape), [[False, True]])

    def test_changed_protected_art_and_modified_edge_or_unary_are_rejected(self):
        for mutation in ('protected', 'edge', 'unary'):
            with self.subTest(mutation=mutation):
                arguments = list(self.fixture())
                if mutation == 'protected':
                    arguments[1] = dict(arguments[1])
                    arguments[1]['alpha'] = arguments[1]['alpha'].copy()
                    arguments[1]['alpha'][0, 0] = -0.
                else:
                    arguments[3] = dict(arguments[3])
                    key = 'null_domain_expanded_horizontal_weight' if mutation == 'edge' else 'null_domain_original_unary'
                    arguments[3][key] = arguments[3][key].copy()
                    arguments[3][key].flat[0] += .1
                with self.assertRaises(AssertionError):
                    graph_audit(*arguments)


if __name__ == '__main__':
    unittest.main()
