import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from eval.test_null_component_regression import accepted_fixture, candidate_fixture
from probes import run_singleton_context_regression as runner
from probes.regression_profile_stage import read, sha


KEYS = {scene+'-'+condition for scene in (
    'entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift') for condition in ('clean', 'grain')}


def prior_row(item):
    return (item['path'], item['meta'], item['bucket_path'], item['bucket'], item['base_path'], item['fit'])


def independent_fixture(directory):
    output = directory/'independent'
    output.mkdir()
    accepted, reference = directory/'v23', directory/'v21/review'
    token = directory/'native-input.json'
    token.write_text('{}')
    required = {str(token): sha(token)}
    initial = runner.merge_bindings(required,
        {str(runner.ROOT/name): sha(runner.ROOT/name) for name in runner.INDEPENDENT_PRODUCERS})
    frozen = dict(status='frozen_before_postrender_review', review=str(accepted/'review'),
        reference=str(reference), bindings=initial)
    (output/'inputs-frozen.json').write_text(json.dumps(frozen))
    bindings, cases, native, totals = dict(initial), {}, {}, {}
    for key in sorted(KEYS):
        scene, condition = key.rsplit('-', 1)
        gained = 2 if condition == 'clean' else 0
        maximum = 0. if gained else None
        counts = dict(support_gained=gained, current_unknown=3)
        native[key] = dict(scene_id=scene, condition=condition, prior_added_max_error=maximum,
            prior_added_pixel_occurrences=gained, reference_comparison=counts, baseline_comparison={'current_bad': 0})
        row = dict(scene_id=scene, condition=condition, frames_verified=121,
            canonical_array_bytes_equal=True, errors_outside_added_support_byte_equal=True,
            reported_source_anchor_flags_checked=49, coincident_source_rgb_hashes_matched=25,
            regression_detected=False, regression_reasons=[], added_support_exact=True,
            strict_added_exactness_failed=False, added_nonzero_error=0, added_max_error=maximum,
            reference_counts=counts, baseline_counts_report_aggregation_only={'current_bad': 0},
            grain_maps_and_recorded_rgb_hashes_unchanged=condition == 'grain')
        path = output/(key+'.json')
        path.write_text(json.dumps(row))
        cases[key] = dict(path=path.name, sha256=sha(path))
        bindings[str(path)] = sha(path)
    for condition in ('clean', 'grain'):
        totals[condition] = dict(reference_counts=dict(support_gained=12 if condition == 'clean' else 0,
            current_unknown=18), added_nonzero_error=0, added_max_error=0. if condition == 'clean' else None)
    report = dict(status='complete', review=str(accepted/'review'), reference=str(reference),
        cases=cases, bindings=bindings, totals=totals, cases_with_regressions=[],
        cases_with_nonzero_added_error=[], all_added_support_exact=True, frames_verified=1452,
        canonical_arrays_verified=144, all_bound_files_unchanged=True)
    path = output/'report.json'
    path.write_text(json.dumps(report))
    return path, accepted, reference, native, required


def native_fixture(directory):
    item = accepted_fixture(directory)
    accepted = item['accepted']
    top, audit = item['top'], item['audit']
    top.update(policy=runner.prior_runner.POLICY, cases_with_nonexact_prior_additions=[])
    audit.update(policy=runner.prior_runner.POLICY, video_requested=True)
    case_path, report = item['references']['platform-clean']
    report.update(policy=runner.prior_runner.POLICY, prior_exactness_failed=False,
        prior_added_nonzero_error=0, prior_added_pixel_occurrences=0, prior_added_max_error=None)
    case_path.write_text(json.dumps(report))
    item['bindings'][str(case_path)] = sha(case_path)
    for name in ('prior_exactness_failed', 'prior_added_nonzero_error',
                 'prior_added_pixel_occurrences', 'prior_added_max_error'):
        top['cases']['platform-clean'][name] = report[name]
    output_binding = {str(case_path): sha(case_path)}
    top['verified_output_bindings'] = output_binding
    item['audit_path'].write_text(json.dumps(audit))
    top['audit_inputs_sha256'] = sha(item['audit_path'])
    item['top_path'].write_text(json.dumps(top))
    item['bindings'][str(item['top_path'])] = sha(item['top_path'])
    old_case = item['cases']['platform-clean']
    cases = {'platform-clean': (Path('prior-meta'), {}, *old_case)}
    design = dict(reference=top['reference'], corpus_sha256='corpus')
    return item, cases, design, output_binding


class SingletonContextRunnerTests(unittest.TestCase):
    def test_metadata_reuses_source_artifacts_without_new_coefficients_or_masks(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            item = candidate_fixture(directory)
            with patch.object(runner, 'case_contract', return_value=item['contract']):
                frozen = runner.freeze_case('platform-clean', prior_row(item), directory/'singleton')
            metadata = read(Path(frozen['fit_path']))
            self.assertEqual(set((directory/'singleton').iterdir()), {Path(frozen['fit_path'])})
            self.assertNotIn('files', metadata)
            self.assertTrue(metadata['singleton_enabled'])
            self.assertEqual(metadata['accepted_fit_sha256'], sha(item['path']))
            self.assertEqual(metadata['bucket_fit_sha256'], sha(item['bucket_path']))
            self.assertFalse(metadata['reconstructed_alpha'])
            self.assertFalse(metadata['inferred_transparency'])

    def test_delegated_prior_replay_uses_all_originals_without_query_access(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            item['calls'].clear()
            with patch.object(runner.prior_runner, 'case_contract', return_value=item['contract']):
                masks, report = runner.verify_case_sources(item['path'], item['meta'],
                    item['base_path'], item['fit'], item['case'])
            self.assertEqual(item['calls'], {i: 3 for i in range(49)})
            self.assertTrue(all(mask.all() for mask in masks.values()))
            self.assertFalse(report['query_artwork_access'])

    def test_wrong_clean_or_accepted_source_contract_cannot_freeze_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            with patch.object(runner, 'case_contract', return_value=(False, None)), self.assertRaisesRegex(
                    ValueError, 'accepted original/clean'):
                runner.case_metadata('platform-clean', *prior_row(item))
            item['meta']['accepted_fit_sha256'] = '0'*64
            with patch.object(runner, 'case_contract', return_value=item['contract']), self.assertRaises(ValueError):
                runner.case_metadata('platform-clean', *prior_row(item))

    def test_grain_metadata_retains_explicit_noop_clean_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp), condition='grain')
            with patch.object(runner, 'case_contract', return_value=item['contract']):
                value = runner.case_metadata('platform-grain', *prior_row(item))
            self.assertFalse(value['clean_confirmed'])
            self.assertIsNone(value['clean_provenance'])
            self.assertTrue(value['grain_unchanged'])

    def test_complete_independent_review_and_all_case_outputs_are_bound(self):
        with tempfile.TemporaryDirectory() as temp:
            args = independent_fixture(Path(temp))
            bindings = runner.load_independent_review(*args)
            self.assertIn(str(args[0]), bindings)
            self.assertIn(str(args[0].parent/'inputs-frozen.json'), bindings)
            self.assertEqual(sum(Path(path).name in {key+'.json' for key in KEYS} for path in bindings), 12)

    def test_independent_review_cannot_omit_a_case_or_relax_exactness(self):
        with tempfile.TemporaryDirectory() as temp:
            args = independent_fixture(Path(temp))
            original = read(args[0])
            for name, value in (('status', 'running'), ('cases', {'platform-clean': {}}),
                    ('cases_with_nonzero_added_error', ['platform-clean']),
                    ('all_added_support_exact', False), ('frames_verified', 121),
                    ('reference', str(Path(temp)/'another-reference'))):
                with self.subTest(field=name):
                    args[0].write_text(json.dumps(dict(original, **{name: value})))
                    with self.assertRaises(ValueError):
                        runner.load_independent_review(*args)

    def test_refreshed_independent_case_with_nonzero_error_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = independent_fixture(Path(temp))
            top = read(args[0])
            case_path = args[0].parent/'platform-clean.json'
            case = read(case_path)
            case['added_nonzero_error'] = 1
            case_path.write_text(json.dumps(case))
            top['cases']['platform-clean']['sha256'] = sha(case_path)
            top['bindings'][str(case_path)] = sha(case_path)
            args[0].write_text(json.dumps(top))
            with self.assertRaisesRegex(ValueError, 'case exactness'):
                runner.load_independent_review(*args)

    def test_independent_recount_or_pre_review_binding_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = independent_fixture(Path(temp))
            top = read(args[0])
            top['totals']['clean']['reference_counts']['support_gained'] += 1
            args[0].write_text(json.dumps(top))
            with self.assertRaisesRegex(ValueError, 'totals differ'):
                runner.load_independent_review(*args)
            frozen_path = args[0].parent/'inputs-frozen.json'
            frozen = read(frozen_path)
            frozen['bindings'][next(iter(args[4]))] = '0'*64
            frozen_path.write_text(json.dumps(frozen))
            with self.assertRaisesRegex(ValueError, 'input marker differs'):
                runner.load_independent_review(*args)

    def test_missing_independent_reviewer_producer_binding_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            args = independent_fixture(Path(temp))
            top = read(args[0])
            top['bindings'].pop(str(runner.ROOT/'probes/review_null_component_pack.py'))
            args[0].write_text(json.dumps(top))
            with self.assertRaisesRegex(ValueError, 'independent accepted'):
                runner.load_independent_review(*args)

    def test_native_review_requires_independent_success_after_output_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            item, cases, design, outputs = native_fixture(Path(temp))
            with patch.object(runner, 'verify_reference', side_effect=[
                    (item['references'], item['bindings']), (item['references'], item['base_bindings'])]), patch.object(
                    runner, 'verify_case_outputs', return_value=outputs), patch.object(
                    runner, 'load_independent_review', return_value={}) as independent:
                result = runner.load_accepted_review(item['accepted'], item['marker'], design,
                    cases, item['suite'], Path(temp)/'approval.json')
            self.assertIn(str(item['audit_path']), result)
            independent.assert_called_once()

    def test_native_success_cannot_ignore_nonexact_additions_or_changed_gates(self):
        with tempfile.TemporaryDirectory() as temp:
            item, cases, design, _ = native_fixture(Path(temp))
            for name, value in (('cases_with_nonexact_prior_additions', ['platform-clean']),
                    ('cases_with_regressions', ['platform-clean']), ('regression_policy', {})):
                item['top_path'].write_text(json.dumps(dict(item['top'], **{name: value})))
                with patch.object(runner, 'verify_reference', side_effect=[
                        (item['references'], item['bindings']), (item['references'], item['base_bindings'])]), self.assertRaisesRegex(
                        ValueError, 'exact accepted V23 native'):
                    runner.load_accepted_review(item['accepted'], item['marker'], design,
                        cases, item['suite'], Path(temp)/'approval.json')

    def test_all_twelve_metadata_records_and_two_references_freeze_before_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            directory, output = Path(temp), Path(temp)/'trial'
            cases = dict.fromkeys(KEYS, ('p', {}, 'b', {}, 'v', {}))
            producers = {name: sha(runner.ROOT/name) for name in runner.NEW_PRODUCERS}
            expected = lambda key, *row: dict(key=key, policy=runner.POLICY, clean_confirmed=key.endswith('-clean'))
            def audit(args):
                marker = read(output/'all-fits-frozen.json')
                self.assertEqual(set(marker['cases']), KEYS)
                self.assertEqual(len(list((output/'cases').glob('*/fit-frozen.json'))), 12)
                self.assertTrue(args.video)
                _, design, checked, _ = runner.verify_suite(output)
                self.assertEqual(set(checked), KEYS)
                self.assertTrue(all(len(value) == 8 for value in checked.values()))
                key = 'platform-clean'
                target = Path(marker['cases'][key]['fit_path'])
                meta = read(target)
                meta['clean_confirmed'] = False
                target.write_text(json.dumps(meta))
                marker['cases'][key]['fit_sha256'] = sha(target)
                (output/'all-fits-frozen.json').write_text(json.dumps(marker))
                with self.assertRaisesRegex(ValueError, 'metadata differs'):
                    runner.verify_suite(output)
                design['v21_reference'] = str(directory/'unrelated')
                (output/'suite-design.json').write_text(json.dumps(design))
                marker['suite_design_sha256'] = sha(output/'suite-design.json')
                (output/'all-fits-frozen.json').write_text(json.dumps(marker))
                with self.assertRaisesRegex(ValueError, 'reference or producer closure'):
                    runner.verify_suite(output)
            with patch.object(runner.prior_runner, 'verify_suite', return_value=(
                    {'producers': {}}, {'corpus_sha256': 'corpus', 'reference': str(directory/'v21/review')}, cases, {})), patch.object(
                    runner, 'load_accepted_review', return_value={}), patch.object(runner, 'freeze_producers', return_value=producers), patch.object(
                    runner, 'verify_producers'), patch.object(runner, 'case_metadata', side_effect=expected), patch(
                    'probes.audit_singleton_context_regression.run', side_effect=audit) as invoke:
                runner.run(argparse.Namespace(accepted=directory/'v23', accepted_independent=directory/'approval.json',
                    out=output, workers=1, fit_only=False))
                self.assertEqual(invoke.call_count, 1)
            design = read(output/'suite-design.json')
            self.assertEqual(design['reference'], str(directory/'v23/review'))
            self.assertEqual(design['v21_reference'], str(directory/'unrelated'))

    def test_missing_independent_approval_cannot_create_candidate_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            directory, output = Path(temp), Path(temp)/'trial'
            with patch.object(runner.prior_runner, 'verify_suite', return_value=(
                    {'producers': {}}, {}, dict.fromkeys(KEYS), {})), patch.object(
                    runner, 'load_accepted_review', side_effect=ValueError('independent pending')):
                with self.assertRaisesRegex(ValueError, 'independent pending'):
                    runner.run(argparse.Namespace(accepted=directory/'v23', accepted_independent=directory/'approval.json',
                        out=output, workers=1, fit_only=True))
            self.assertFalse(output.exists())

    def test_direct_cli_help_outside_repo(self):
        result = subprocess.run([sys.executable, str(runner.ROOT/'probes/run_singleton_context_regression.py'), '--help'],
            cwd='/tmp', capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--accepted-independent', result.stdout)


if __name__ == '__main__':
    unittest.main()
