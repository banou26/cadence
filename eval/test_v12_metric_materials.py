"""Hand-written audit controls; no native fixture or target is evaluated."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from probes import audit_v12_metric_materials as audit


def control():
    truth_alpha = np.array([[0., 1.], [.25, 0.]])
    previous_alpha = np.array([[0., 1.], [.2, 0.]])
    alpha = np.array([[.05, .98], [.25, 0.]])
    color = np.array([50., 100., 150.])
    supported = np.array([[True, True], [True, False]])
    def drawing(values):
        return dict(alpha=values, premultiplied=values[..., None]*color, supported=supported.copy(),
            observation_count=np.where(supported, 4, 0), information_ratio=supported.astype(float))
    current, previous = drawing(alpha), drawing(previous_alpha)
    intervals = np.array([[[.01, .05], [.97, 1.]], [[.24, .26], [np.nan, np.nan]]])
    diagnostics = dict(color_segment_accepted=supported.copy(), state=np.where(supported, 3, -1),
        color_segment_alpha_interval=intervals, color_segment_donor=supported.copy(),
        donor_metric_radius=np.where(supported, 1., np.inf),
        donor_box_metric_radius=np.where(supported, 3., np.inf),
        donor_selected_metric_radius=np.where(supported, 1., np.inf))
    summary = dict(accepted_pixels=3, config=dict(maximum_alpha_width=.05), accepted=[
        dict(index=index, donors=[donor, donor], donor_uncertainty_norm=2.,
            alpha_interval=intervals.reshape(-1, 2)[index].tolist())
        for index, donor in ((0, 1), (1, 0), (2, 1))])
    thin = np.array([[False, True], [False, False]])
    return current, previous, diagnostics, summary, truth_alpha, truth_alpha[..., None]*color, thin


class MetricMaterialAuditTests(unittest.TestCase):
    def test_material_changes_leakage_and_prior_conditional_interval_denominators(self):
        values = control()
        before = deepcopy(values)
        report, arrays = audit.audit_drawing(*values)
        self.assertEqual(report['accepted_texels'], 3)
        by_material = report['by_truth_material']
        for material in ('transparent', 'opaque', 'fractional'):
            self.assertEqual(by_material[material]['accepted_texels'], 1)
        self.assertEqual(by_material['all']['truth_alpha_inside_prior_conditional_union'], 2)
        self.assertAlmostEqual(by_material['all']['truth_alpha_inside_prior_conditional_union_fraction'], 2/3)
        self.assertEqual(by_material['fractional']['alpha_error_improved'], 1)
        self.assertEqual(report['risks']['newly_leaking_opaque'], 1)
        self.assertAlmostEqual(report['risks']['newly_leaking_opaque_alpha_deficit']['maximum'], .02)
        self.assertAlmostEqual(report['risks']['newly_leaking_opaque_worst_255_code_background_coefficient']['maximum'], 5.1)
        self.assertEqual(report['risks']['marked_thin_newly_leaking_opaque'], 1)
        self.assertEqual(report['risks']['newly_painted_transparent'], 1)
        self.assertEqual(report['actual_donor_bounds']['endpoint_usages'], 6)
        self.assertEqual(report['actual_donor_bounds']['unique_donor_texels'], 2)
        self.assertEqual(report['actual_donor_bounds']['box_over_selected_nonzero']['mean'], 3)
        np.testing.assert_array_equal(arrays['canonical_indices'], [0, 1, 2])
        for supplied, original in zip(values[:3], before[:3]):
            for key in supplied:
                np.testing.assert_array_equal(supplied[key], original[key])
        json.dumps(report, allow_nan=False)

    def test_wrong_recipient_norm_or_self_donor_is_refused(self):
        values = list(control())
        values[3]['accepted'][0]['donor_uncertainty_norm'] = 3.
        with self.assertRaises(AssertionError):
            audit.audit_drawing(*values)
        values = list(control())
        values[3]['accepted'][0]['donors'] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'donor endpoint'):
            audit.audit_drawing(*values)

    def test_zero_acceptance_requires_exact_reference_arrays(self):
        current, previous, diagnostics, _, truth_alpha, truth_p, thin = control()
        diagnostics['color_segment_accepted'][:] = False
        diagnostics['state'][:] = 2
        report, arrays = audit.audit_drawing(previous, previous, diagnostics, {}, truth_alpha, truth_p, thin)
        self.assertTrue(report['all_five_arrays_exact_to_previous'])
        self.assertEqual(report['accepted_texels'], 0)
        self.assertEqual(arrays, {})
        with self.assertRaisesRegex(ValueError, 'unaccepted'):
            audit.audit_drawing(current, previous, diagnostics, {}, truth_alpha, truth_p, thin)

    def test_missing_or_single_case_freeze_refuses_before_fixture_access(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(audit, 'fixture', side_effect=AssertionError('early truth')) as fixture:
                with self.assertRaises(FileNotFoundError):
                    audit.run(root/'candidate', root/'baseline', root/'output')
                (root/'candidate').mkdir()
                (root/'candidate'/'all-fits-frozen.json').write_text(json.dumps(dict(
                    cases={'clean': {}}, all_candidates_fixed_before_any_oracle_scoring=True)))
                with self.assertRaisesRegex(ValueError, 'both clean and grain'):
                    audit.run(root/'candidate', root/'baseline', root/'output')
                fixture.assert_not_called()
                self.assertFalse((root/'output').exists())


if __name__ == '__main__':
    unittest.main()
