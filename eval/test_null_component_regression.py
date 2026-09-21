import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_null_component_collection import archive_fixture
from probes import run_null_component_regression as runner
from probes.regression_profile_stage import read, sha


def candidate_fixture(directory, *, condition='clean'):
    case, originals, calls, kwargs, bucket_path, bucket, base_path, fit = archive_fixture(
        directory, condition=condition)
    contract = (condition == 'clean', kwargs['clean_provenance'] if condition == 'clean' else None)
    with patch.object(runner.collection, '_source_case', return_value=case), patch.object(
            runner.collection, 'case_contract', return_value=contract):
        _, source_item = runner.collection.collect_case((bucket['key'], bucket_path, bucket,
            base_path, fit, directory/'source'))
    source_path = Path(source_item['report_path'])
    source_report = read(source_path)
    result = runner.freeze_case(bucket['key'], bucket_path, bucket, base_path, fit,
        source_path, source_report, directory/'candidate')
    path = Path(result['fit_path'])
    return dict(case=case, originals=originals, calls=calls, contract=contract,
        bucket_path=bucket_path, bucket=bucket, base_path=base_path, fit=fit,
        source_path=source_path, source_report=source_report, path=path, meta=read(path))


def accepted_fixture(directory):
    archive = directory/'archive'
    archive.mkdir()
    *_, bucket_path, bucket, base_path, fit = archive_fixture(archive)
    accepted, base = directory/'accepted', directory/'base'
    review = accepted/'review'
    review.mkdir(parents=True)
    key = bucket['key']
    canonical = {}
    for identity in ('a', 'b'):
        source = archive/fit['files']['current-'+identity]['path']
        with np.load(source, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        target = review/('canonical-'+identity+'.npz')
        np.savez_compressed(target, **arrays, state=np.zeros(arrays['supported'].shape, np.uint8))
        canonical[identity] = dict(path=target.name, sha256=sha(target))
    counts = {name: 0 for name in runner.REGRESSION_POLICY['failures']}
    counts.update(current_bad=0, current_unknown=2)
    report = dict(policy=runner.BUCKET_POLICY, regression_policy=runner.REGRESSION_POLICY,
        canonical_coefficients_unchanged=True, accepted_supported_output_exact=True,
        grain_pixels_and_support_unchanged=True, all49_original_sources_verified=True,
        all_bucket_fields_reproduced_from_original_sources=True,
        baseline_comparison=counts, reference_comparison=dict(counts),
        **runner.combined_regression_status(counts, counts), canonical_files=canonical)
    for name in ('exports', 'previews'):
        report[name] = {}
        for role in ('original', 'result', 'comparison'):
            target = review/(name+'-'+role+'.mp4')
            target.write_bytes((name+role).encode())
            report[name][role] = dict(path=target.name, file_sha256=sha(target))
    case_path = review/'case.json'
    case_path.write_text(json.dumps(report))
    marker, design, suite = dict(producers={}), dict(base=str(base), corpus_sha256='corpus'), {}
    base_bindings = {}
    audit = dict(files=suite, reference_files=base_bindings, policy=runner.BUCKET_POLICY,
        producers=marker['producers'], regression_policy=runner.REGRESSION_POLICY,
        all_twelve_fits_bound_before_oracle=True, candidate=str(accepted), reference=str(base/'review'))
    audit_path = review/'audit-inputs-frozen.json'
    audit_path.write_text(json.dumps(audit))
    top = dict(status='complete', policy=runner.BUCKET_POLICY,
        regression_policy=runner.REGRESSION_POLICY, cases_with_regressions=[],
        candidate=str(accepted), reference=str(base/'review'), audit_inputs_sha256=sha(audit_path),
        cases={key: {name: report[name] for name in (
            'baseline_comparison', 'reference_comparison', 'regression_detected', 'regression_reasons')}})
    top_path = review/'report.json'
    top_path.write_text(json.dumps(top))
    references = {key: (case_path, report)}
    bindings = {str(case_path): sha(case_path), str(top_path): sha(top_path)}
    bindings.update({str(review/item['path']): item['sha256'] for item in canonical.values()})
    return dict(accepted=accepted, marker=marker, design=design,
        cases={key: (bucket_path, bucket, base_path, fit)}, suite=suite,
        top=top, top_path=top_path, audit=audit, audit_path=audit_path,
        references=references, bindings=bindings, base_bindings=base_bindings)


class NullComponentRegressionTests(unittest.TestCase):
    def test_source_mask_and_all_evidence_replay_without_canonical_change(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            original = {path: path.read_bytes() for path in Path(temp).glob('current-*.npz')}
            item['calls'].clear()
            with patch.object(runner, 'case_contract', return_value=item['contract']):
                proposals, report = runner.verify_case_sources(item['path'], item['meta'],
                    item['base_path'], item['fit'], item['case'])
            self.assertTrue(all(mask.all() for mask in proposals.values()))
            self.assertEqual(item['calls'], {i: 3 for i in range(49)})
            self.assertTrue(report['all_evidence_arrays_and_reports_exact'])
            self.assertFalse(report['query_artwork_access'])
            self.assertTrue(report['prior_not_proven_transparency'])
            self.assertEqual(original, {path: path.read_bytes() for path in original})

    def test_grain_empty_masks_still_replay_complete_originals(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp), condition='grain')
            item['calls'].clear()
            with patch.object(runner, 'case_contract', return_value=item['contract']):
                proposals, _ = runner.verify_case_sources(item['path'], item['meta'],
                    item['base_path'], item['fit'], item['case'])
            self.assertFalse(any(mask.any() for mask in proposals.values()))
            self.assertEqual(item['calls'], {i: 3 for i in range(49)})

    def test_changed_candidate_mask_rejected_even_with_refreshed_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            target = item['path'].parent/item['meta']['files']['a']['path']
            np.savez_compressed(target, proposal=np.zeros((2, 3), bool))
            item['meta']['files']['a']['sha256'] = sha(target)
            with patch.object(runner, 'case_contract', return_value=item['contract']), self.assertRaisesRegex(
                    ValueError, 'mask differs from original-source replay'):
                runner.verify_case_sources(item['path'], item['meta'], item['base_path'],
                    item['fit'], item['case'])

    def test_changed_nonmask_evidence_rejected_even_with_refreshed_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            row = item['source_report']['files']['a']['evidence']
            target = item['source_path'].parent/row['path']
            with np.load(target, allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            arrays['horizontal_joint_count'][0, 0] += 1
            np.savez_compressed(target, **arrays)
            row['sha256'] = sha(target)
            item['source_path'].write_text(json.dumps(item['source_report']))
            item['meta']['collection_case_sha256'] = sha(item['source_path'])
            with patch.object(runner, 'case_contract', return_value=item['contract']), self.assertRaisesRegex(
                    ValueError, 'complete source-derived prior evidence'):
                runner.verify_case_sources(item['path'], item['meta'], item['base_path'],
                    item['fit'], item['case'])

    def test_replay_rejects_missing_source_or_changed_clean_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            with patch.object(runner, 'case_contract', return_value=(False, None)), self.assertRaisesRegex(
                    ValueError, 'independent clean'):
                runner.verify_case_sources(item['path'], item['meta'], item['base_path'],
                    item['fit'], item['case'])
            item['case'].source_ids = item['case'].source_ids[:-1]
            with patch.object(runner, 'case_contract', return_value=item['contract']), self.assertRaisesRegex(
                    ValueError, 'complete archived'):
                runner.verify_case_sources(item['path'], item['meta'], item['base_path'],
                    item['fit'], item['case'])

    def test_freeze_rejects_changed_input_support_or_nonboolean_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            item = candidate_fixture(Path(temp))
            arrays, report = runner._evidence(item['source_path'], item['source_report'], 'a')
            for field, replacement in (
                    ('proposal', arrays['proposal'].astype(np.uint8)),
                    ('existing_supported', np.ones_like(arrays['proposal']))):
                changed = dict(arrays, **{field: replacement})
                with patch.object(runner, '_evidence', return_value=(changed, report)), self.assertRaisesRegex(
                        ValueError, 'preserve its input support'):
                    runner.freeze_case(item['meta']['key'], item['bucket_path'], item['bucket'],
                        item['base_path'], item['fit'], item['source_path'], item['source_report'],
                        Path(temp)/'never-written')
                self.assertFalse((Path(temp)/'never-written').exists())

    def test_conflicting_binding_rejected(self):
        self.assertEqual(runner.merge_bindings({'a': 'b'}, {'a': 'b', 'c': 'd'}), {'a': 'b', 'c': 'd'})
        with self.assertRaisesRegex(ValueError, 'conflicting artifact'):
            runner.merge_bindings({'a': 'b'}, {'a': 'c'})

    def test_accepted_review_binds_policy_provenance_canonical_and_videos(self):
        with tempfile.TemporaryDirectory() as temp:
            item = accepted_fixture(Path(temp))
            with patch.object(runner, 'verify_reference', side_effect=[
                    (item['references'], item['bindings']), ({}, item['base_bindings'])]):
                result = runner.load_accepted_review(item['accepted'], item['marker'], item['design'],
                    item['cases'], item['suite'])
            self.assertIn(str(item['audit_path']), result)
            self.assertEqual(sum(path.endswith('.mp4') for path in result), 6)
            self.assertEqual(result[str(item['top_path'])], sha(item['top_path']))

    def test_accepted_review_cannot_hide_regression_or_change_gate_or_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            item = accepted_fixture(Path(temp))
            for name, value in (('cases_with_regressions', ['platform-clean']),
                    ('regression_policy', {}), ('reference', str(Path(temp)/'other'))):
                top = dict(item['top'], **{name: value})
                item['top_path'].write_text(json.dumps(top))
                with patch.object(runner, 'verify_reference', side_effect=[
                        (item['references'], item['bindings']), ({}, item['base_bindings'])]), self.assertRaisesRegex(
                        ValueError, 'regression-free accepted'):
                    runner.load_accepted_review(item['accepted'], item['marker'], item['design'],
                        item['cases'], item['suite'])

    def test_accepted_review_rejects_rebound_audit_input_or_summary_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            item = accepted_fixture(Path(temp))
            for change in ('input', 'counts'):
                top = copy.deepcopy(item['top'])
                audit = dict(item['audit'])
                if change == 'input':
                    audit['files'] = {'unrelated': '0'*64}
                else:
                    top['cases']['platform-clean']['baseline_comparison']['current_unknown'] += 1
                item['audit_path'].write_text(json.dumps(audit))
                top['audit_inputs_sha256'] = sha(item['audit_path'])
                item['top_path'].write_text(json.dumps(top))
                with patch.object(runner, 'verify_reference', side_effect=[
                        (item['references'], item['bindings']), ({}, item['base_bindings'])]), self.assertRaises(ValueError):
                    runner.load_accepted_review(item['accepted'], item['marker'], item['design'],
                        item['cases'], item['suite'])

    def test_accepted_review_rejects_canonical_change_even_if_hash_refreshed(self):
        with tempfile.TemporaryDirectory() as temp:
            item = accepted_fixture(Path(temp))
            path, report = item['references']['platform-clean']
            target = path.parent/report['canonical_files']['a']['path']
            with np.load(target, allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            arrays['alpha'][0, 0] = .5
            np.savez_compressed(target, **arrays)
            item['bindings'][str(target)] = sha(target)
            with patch.object(runner, 'verify_reference', side_effect=[
                    (item['references'], item['bindings']), ({}, item['base_bindings'])]), self.assertRaisesRegex(
                    ValueError, 'canonical coefficients'):
                runner.load_accepted_review(item['accepted'], item['marker'], item['design'],
                    item['cases'], item['suite'])

    def test_all_twelve_masks_complete_before_auditor_call(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            item = candidate_fixture(directory)
            keys = {scene+'-'+condition for scene in (
                'entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
                for condition in ('clean', 'grain')}
            cases = {key: (item['bucket_path'], item['bucket'], item['base_path'], item['fit']) for key in keys}
            sources = {key: (item['source_path'], item['source_report']) for key in keys}
            output = directory/'trial'
            def audit(args):
                marker = read(output/'all-fits-frozen.json')
                self.assertEqual(set(marker['cases']), keys)
                for value in marker['cases'].values():
                    path = Path(value['fit_path'])
                    self.assertEqual(sha(path), value['fit_sha256'])
                    self.assertEqual(set(read(path)['files']), {'a', 'b'})
                self.assertTrue(args.video)
                _, verified_design, verified_cases, _ = runner.verify_suite(output)
                self.assertEqual(set(verified_cases), keys)
                self.assertEqual(verified_design['accepted_review_files'], {})
                first = output/'cases/coast-clean/fit-frozen.json'
                changed = read(first)
                changed['source_roster']['0'] = 'b'
                first.write_text(json.dumps(changed))
                marker['cases']['coast-clean']['fit_sha256'] = sha(first)
                (output/'all-fits-frozen.json').write_text(json.dumps(marker))
                with self.assertRaisesRegex(ValueError, 'candidate metadata differs'):
                    runner.verify_suite(output)
            with patch.object(runner, 'verify_bucket_suite', return_value=(
                    {'producers': {}}, {'corpus_sha256': 'corpus'}, cases, {})), patch.object(
                    runner, 'load_accepted_review', return_value={}), patch.object(
                    runner, 'load_collection', return_value=({'producers': {}}, sources, {})), patch.object(
                    runner, 'freeze_producers', return_value={name: sha(runner.ROOT/name)
                        for name in runner.NEW_PRODUCERS}), patch.object(
                    runner, 'verify_producers'), patch('probes.audit_null_component_regression.run', side_effect=audit) as invoke:
                runner.run(argparse.Namespace(accepted=directory/'accepted', collection=directory/'source',
                    out=output, workers=1, fit_only=False))
                self.assertEqual(invoke.call_count, 1)
            self.assertEqual(read(output/'suite-design.json')['accepted_review_files'], {})

    def test_incomplete_mask_population_never_creates_completion_or_calls_auditor(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            item = candidate_fixture(directory)
            cases = {'platform-clean': (item['bucket_path'], item['bucket'], item['base_path'], item['fit'])}
            sources = {'platform-clean': (item['source_path'], item['source_report'])}
            output = directory/'trial'
            with patch.object(runner, 'verify_bucket_suite', return_value=(
                    {'producers': {}}, {'corpus_sha256': 'corpus'}, cases, {})), patch.object(
                    runner, 'load_accepted_review', return_value={}), patch.object(
                    runner, 'load_collection', return_value=({'producers': {}}, sources, {})), patch.object(
                    runner, 'freeze_producers', return_value={}), patch('probes.audit_null_component_regression.run') as invoke:
                with self.assertRaises(ValueError):
                    runner.run(argparse.Namespace(accepted=directory/'accepted', collection=directory/'source',
                        out=output, workers=1, fit_only=False))
                invoke.assert_not_called()
            self.assertFalse((output/'all-fits-frozen.json').exists())

    def test_collection_loader_requires_complete_source_only_frozen_population(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            keys = [scene+'-'+condition for scene in (
                'entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
                for condition in ('clean', 'grain')]
            accepted = directory/'accepted'
            design = dict(status='frozen_before_source_collection', cases=dict.fromkeys(keys, {}),
                policy=runner.collection.POLICY, input_run=str(accepted), input_files={},
                corpus_sha256='corpus', all_twelve_inputs_fixed_before_collection=True,
                source_only=True, target_query_access=False, renderer_invoked=False)
            design_path = directory/'suite-design.json'
            design_path.write_text(json.dumps(design))
            report = dict(status='complete', cases=dict.fromkeys(keys, {}), policy=runner.collection.POLICY,
                suite_design_sha256=sha(design_path), all_twelve_inputs_fixed_before_collection=True,
                all_original_rosters_verified=True, source_only=True,
                native_renderer_invoked=False, acceptance_claim=False)
            mutations = (
                ('report', 'source_only', False), ('report', 'native_renderer_invoked', True),
                ('report', 'all_original_rosters_verified', False),
                ('report', 'cases', {'platform-clean': {}}),
                ('design', 'input_run', str(directory/'unrelated')),
                ('design', 'corpus_sha256', 'another-corpus'),
                ('design', 'source_only', False), ('design', 'target_query_access', True),
            )
            for owner, name, value in mutations:
                with self.subTest(owner=owner, field=name):
                    d, r = copy.deepcopy(design), copy.deepcopy(report)
                    (d if owner == 'design' else r)[name] = value
                    design_path.write_text(json.dumps(d))
                    r['suite_design_sha256'] = sha(design_path)
                    (directory/'report.json').write_text(json.dumps(r))
                    with self.assertRaises(ValueError):
                        runner.load_collection(directory, accepted, {'producers': {}},
                            {'corpus_sha256': 'corpus'}, {}, {})

    def test_protocol_and_closure_include_strict_addition_requirement_and_all_new_producers(self):
        self.assertTrue(runner.POLICY['newly_supported_clean_pixels_require_exact_zero_error'])
        self.assertTrue(runner.POLICY['accepted_supported_pixels_unchanged'])
        self.assertTrue(runner.POLICY['grain_unchanged'])
        self.assertFalse(runner.POLICY['scene_or_error_coordinate_tuning'])
        for name in runner.NEW_PRODUCERS:
            self.assertTrue((runner.ROOT/name).is_file(), name)
        self.assertIn('probes/audit_null_component_regression.py', runner.NEW_PRODUCERS)
        self.assertIn('cadence/null_component_overlay.py', runner.NEW_PRODUCERS)

    def test_direct_cli_help_outside_repo(self):
        result = subprocess.run([sys.executable, str(runner.ROOT/'probes/run_null_component_regression.py'),
            '--help'], cwd='/tmp', capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--fit-only', result.stdout)


if __name__ == '__main__':
    unittest.main()
