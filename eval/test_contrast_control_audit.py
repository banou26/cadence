"""Tamper controls for the independent standard-library contrast auditor."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from probes.audit_contrast_controls import ROOT, audit_control, audit_report


def _json(value):
    return json.loads(json.dumps(value, default=lambda item: item.tolist() if hasattr(item, 'tolist') else item.item()))


class ContrastControlAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from probes.probe_contrast_bounds import run_controls
        cls.controls = _json(run_controls())
        cls.by_name = {row['name']: row for row in cls.controls}

    def control(self, name='diverse_absolute_sources'):
        return deepcopy(self.by_name[name])

    def test_all_declared_controls_have_independent_conditional_proofs(self):
        results = [audit_control(control) for control in self.controls]
        self.assertEqual(len(results), 18)
        self.assertEqual(sum(row['dual_certificates_verified'] for row in results), 96)
        self.assertEqual(sum(row['witness_verified'] for row in results), 16)
        self.assertFalse(any(row['expected_extrema_proven'] or row['native_audit'] for row in results))
        failed = next(row for row in results if row['kind'] == 'solver_failure')
        self.assertFalse(failed['interval_available'])
        self.assertFalse(failed['infeasibility_proven'])

    def test_invalid_supplied_or_excluded_witness_is_rejected(self):
        control = self.control()
        control['program']['witness'][0] += 1
        with self.assertRaisesRegex(ValueError, 'witness'):
            audit_control(control)
        control = self.control('wrong_supplied_bound_is_not_a_certificate')
        control['excluded_witness'] = control['program']['witness']
        with self.assertRaisesRegex(ValueError, 'excluded'):
            audit_control(control)

    def test_compiled_row_must_really_relax_original_constraints(self):
        for field in ('rhs', 'matrix'):
            control = self.control()
            if field == 'rhs':
                control['program']['rhs'][0] -= 1
            else:
                control['program']['matrix'][0][0] += 1
            with self.assertRaisesRegex(ValueError, 'box-relaxation'):
                audit_control(control)

    def test_negative_duals_bad_residuals_and_missing_certificates_are_rejected(self):
        for field in ('dual_weights', 'exact_stationarity_residual', 'exact_support_upper', 'exact_interval_endpoint'):
            control = self.control()
            certificate = control['bound_result']['certificates'][0]
            if field == 'dual_weights':
                certificate[field][0] = -1.
            elif field == 'exact_stationarity_residual':
                certificate[field][0] = str(Fraction(certificate[field][0])+1)
            else:
                certificate[field] = str(Fraction(certificate[field])+1)
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_control(control)
        control = self.control()
        control['bound_result']['certificates'].pop()
        with self.assertRaises(ValueError):
            audit_control(control)

    def test_compiled_and_final_endpoints_cannot_round_inward(self):
        for field in ('compiled_lower', 'lower', 'compiled_upper', 'upper'):
            control = self.control()
            toward = math.inf if 'lower' in field else -math.inf
            control['bound_result'][field][0] = math.nextafter(control['bound_result'][field][0], toward)
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_control(control)

    def test_objective_roundoff_records_cannot_hide_original_expression_error(self):
        for field in ('exact_offset_residual', 'exact_lower_correction', 'exact_upper_correction',
                      'exact_original_expression_lower', 'exact_original_expression_upper'):
            control = self.control()
            record = control['bound_result']['objective_roundoff_certificates'][0]
            record[field] = str(Fraction(record[field])+1)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'objective correction'):
                audit_control(control)

    def test_nonzero_compilation_and_objective_roundoff_are_replayed(self):
        import numpy as np
        from probes.contrast_physical_model import AffineColor, PhysicalContrastModel
        model = PhysicalContrastModel([('a', 'u')], bound_provenance='supplied analytic bounds')
        rows = tuple(tuple(Fraction(1, 3) if j == i else Fraction() for j in range(4)) for i in range(3))
        expression = AffineColor(model, rows, (Fraction(1, 7),)*3)
        model.constrain(expression, np.zeros(3), error_bound=np.ones(3))
        witness = model.witness({('a', 'u'): [0, 0, 0, 1]})
        result = model.bounds(expression)
        control = _json(dict(name='nonzero_rational_roundoff', kind='physical_bounds',
            lower=result['lower'], upper=result['upper'], expected_lower='1/7', expected_upper='1',
            max_width=float(max(result['upper']-result['lower'])), numerically_feasible=True,
            supplied_witness_verified=True, bound_justification_verified=False,
            program=model.audit_snapshot(expression, witness), bound_result=result))
        self.assertEqual(audit_control(control)['dual_certificates_verified'], 6)
        residual = control['bound_result']['objective_roundoff_certificates'][0]['exact_coefficient_residual']
        self.assertTrue(any(Fraction(value) != 0 for value in residual))
        control['bound_result']['objective_roundoff_certificates'][0]['exact_coefficient_residual'][0] = '0'
        with self.assertRaisesRegex(ValueError, 'coefficient residual'):
            audit_control(control)

    def test_proposal_decisions_and_midpoint_ties_are_checked_independently(self):
        for name in ('diverse_absolute_sources', 'clipping_counterexample'):
            control = self.control(name)
            control['proposal']['accepted'] = not control['proposal']['accepted']
            with self.assertRaisesRegex(ValueError, 'acceptance'):
                audit_control(control)
        control = self.control('clipping_counterexample')
        control['lower'] = control['upper'] = [1.]*3
        control['proposal'].update(source=0., old_difference=2.**-149, proposed_difference=2., accepted=False)
        self.assertFalse(audit_control(control)['proposal']['accepted'])
        control['proposal'].update(old_difference=0., accepted=True)
        control['accepted'] = True
        self.assertTrue(audit_control(control)['proposal']['accepted'])

    def test_unavailable_intervals_cannot_masquerade_as_valid_controls(self):
        control = self.control('inconsistent_observations')
        control['name'] = 'ordinary_unavailable_case'
        with self.assertRaises(ValueError):
            audit_control(control)
        control = self.control()
        control['bound_result']['lower'] = None
        with self.assertRaises(ValueError):
            audit_control(control)

    def fixture(self, directory):
        from probes.probe_contrast_bounds import PRODUCERS
        freeze = dict(schema='v20-analytic-contrast-v1', python='test', numpy='test', scipy='test',
            producers={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in PRODUCERS},
            native_candidate=False, source_inputs=[], supplied_bounds_only=True)
        report = dict(**deepcopy(freeze), controls=deepcopy(self.controls), control_count=len(self.controls),
            native_rendering_changed=False, justified_video_noise_bounds=False, all_analytic_expectations_passed=True)
        (directory/'inputs-frozen.json').write_text(json.dumps(freeze))
        (directory/'report.json').write_text(json.dumps(report))
        return report, freeze

    def test_cli_runs_with_isolated_standard_library_and_binds_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            process = subprocess.run([sys.executable, '-I', str(ROOT/'probes/audit_contrast_controls.py'),
                '--input', str(root/'report.json'), '--output', str(root/'audit')], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads((root/'audit/report.json').read_text())
            self.assertEqual(report['exact_dual_certificates_verified'], 96)
            self.assertFalse(report['numerical_producer_helpers_imported'])
            self.assertFalse(report['optimality_or_expected_extrema_proven'])
            with self.assertRaises(ValueError):
                audit_report(root/'report.json', root/'audit')

    def test_freeze_disagreement_missing_or_changed_producers_are_rejected(self):
        for variant in ('disagree', 'both_changed', 'missing'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                report, freeze = self.fixture(root)
                name = 'probes/contrast_physical_model.py'
                if variant == 'missing':
                    del report['producers'][name]
                    del freeze['producers'][name]
                else:
                    report['producers'][name] = '0'*64
                    if variant == 'both_changed':
                        freeze['producers'][name] = '0'*64
                (root/'report.json').write_text(json.dumps(report))
                (root/'inputs-frozen.json').write_text(json.dumps(freeze))
                with self.assertRaises(ValueError):
                    audit_report(root/'report.json', root/'audit')

    def test_duplicate_json_members_and_nonfinite_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            for malformed in ('{"schema":"a","schema":"b"}', '{"x":NaN}'):
                (root/'report.json').write_text(malformed)
                with self.assertRaises(ValueError):
                    audit_report(root/'report.json', root/'audit')

    def test_deleted_substituted_or_reclassified_controls_cannot_claim_completion(self):
        for variant in ('deleted', 'substituted', 'reclassified'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                report, _ = self.fixture(root)
                if variant == 'deleted':
                    report['controls'].pop()
                    report['control_count'] = len(report['controls'])
                elif variant == 'substituted':
                    report['controls'][0]['name'] = 'replacement_control'
                else:
                    report['controls'][0]['kind'] = 'render_interval_only'
                (root/'report.json').write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, 'eighteen-control registry'):
                    audit_report(root/'report.json', root/'audit')


if __name__ == '__main__':
    unittest.main()
